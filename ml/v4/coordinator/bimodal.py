"""Bimodal page coordinator (~30M): one forward pass over a page image and its strokes.

Vision    ConvNeXt-Nano (Apache-2.0 weights) on the drawn page; every stroke samples the feature maps along its own path.
Strokes   transformer over all strokes with pairwise geometry and writing-order biases.
Heads     class per stroke, same-group score per candidate link, relation per ordered pair of groups.

The image is drawn from the strokes on the GPU, so pages carry no pixels. Vision is dropped on some training pages,
which keeps a stroke-only fast path usable from the same weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import timm
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from v4.coordinator.model import N_PAIR, Block, pair_features
from v4.coordinator.pagegen import RELATIONS
from v4.coordinator.pages import N_GEOM
from v4.coordinator.schema import CLASSES

N_REL = len(RELATIONS) + 1  # index 0 = no relation


@dataclass
class BimodalConfig:
    d: int = 384
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1
    n_classes: int = len(CLASSES)
    backbone: str = "convnext_nano.in12k_ft_in1k"
    vision_dim: int = 128
    vision_points: int = 8
    # (height, width). A fixed set: every new image size costs seconds of GPU setup, and exports want fixed sizes.
    canvases: tuple = ((640, 640), (768, 544), (544, 768), (928, 448), (448, 928))
    px_per_unit: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def draw(ink: Tensor, mask: Tensor, canvases: tuple, px_per_unit: float, sub: int = 8) -> tuple[Tensor, Tensor]:
    """ink (B, S, P, 2) in handwriting units from the page's top-left. Returns images (B, H, W) and pixels per unit (B,)."""
    b, s, p, _ = ink.shape
    size = ink.masked_fill(~mask[:, :, None, None], 0).amax((1, 2)) + 2.0
    wh = size.new_tensor(canvases).flip(-1)
    fits = (wh[None] / size[:, None]).amin(-1).clamp(max=px_per_unit)  # (B, canvases) pixels per unit
    best = int(fits.log().mean(0).argmax())
    (h, w), k = canvases[best], fits[:, best]
    t = torch.arange(sub, device=ink.device, dtype=ink.dtype)[:, None] / sub
    seg = ink[:, :, :-1, None] * (1 - t) + ink[:, :, 1:, None] * t  # fill in between recorded points
    q = ((seg.flatten(2, 3) + 1.0) * k[:, None, None, None]).flatten(1, 2)  # one unit of margin
    keep = mask[:, :, None].expand(b, s, (p - 1) * sub).flatten(1, 2)
    x, y = q[..., 0].clamp(0, w - 1.001), q[..., 1].clamp(0, h - 1.001)
    x0, y0 = x.floor(), y.floor()
    fx, fy = x - x0, y - y0
    base = torch.arange(b, device=ink.device)[:, None] * (h * w)
    img = ink.new_zeros(b * h * w)
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        img.index_add_(0, (base + (y0 + dy).long() * w + (x0 + dx).long())[keep], wt[keep])
    img = img.view(b, 1, h, w).clamp(max=1.0)
    blur = img.new_tensor([0.25, 0.5, 0.25])
    img = F.conv2d(img, (blur[:, None] * blur[None])[None, None] * 1.8, padding=1).clamp(max=1.0)
    return img[:, 0], k


class BimodalCoordinator(nn.Module):
    def __init__(self, cfg: BimodalConfig, pretrained: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        d, v = cfg.d, cfg.vision_dim
        self.backbone = timm.create_model(cfg.backbone, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))
        self.lateral = nn.ModuleList(nn.Conv2d(c, v, 1) for c in self.backbone.feature_info.channels())
        self.point_mlp = nn.Sequential(nn.LayerNorm(3 * v), nn.Linear(3 * v, d), nn.GELU(), nn.Linear(d, d // 2))
        self.vision_out = nn.Linear(d, d)
        self.no_vision = nn.Parameter(torch.zeros(d))
        self.conv = nn.Sequential(nn.Conv1d(4, d // 4, 5, padding=2), nn.GELU(), nn.Conv1d(d // 4, d // 2, 5, 2, 2), nn.GELU(),
                                  nn.Conv1d(d // 2, d // 2, 3, padding=1), nn.GELU())
        self.embed = nn.Sequential(nn.Linear(d + N_GEOM, d), nn.GELU(), nn.Linear(d, d))
        self.pair_bias = nn.Sequential(nn.Linear(N_PAIR, 48), nn.GELU(), nn.Linear(48, cfg.heads))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)

        def head(i, o):
            return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, o))

        self.cls_head = head(d, cfg.n_classes)
        self.link_head = head(2 * d + N_PAIR, 1)
        self.group_proj = nn.Linear(d, d // 2)
        self.rel_head = head(3 * (d // 2) + N_PAIR, N_REL)

    def look(self, ink: Tensor, mask: Tensor) -> Tensor:
        """Visual features along each stroke (B, S, d)."""
        img, k = draw(ink.float(), mask, self.cfg.canvases, self.cfg.px_per_unit)
        h, w = img.shape[-2:]
        maps = self.backbone(((img - 0.1) / 0.25)[:, None].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last))
        at = torch.linspace(0, ink.shape[2] - 1, self.cfg.vision_points, device=ink.device).round().long()
        g = (ink[:, :, at].float() + 1.0) * k[:, None, None, None] / ink.new_tensor([w, h]) * 2 - 1
        feats = [F.grid_sample(lat(m).float(), g, mode="bilinear", padding_mode="border", align_corners=False) for lat, m in zip(self.lateral, maps)]
        x = self.point_mlp(torch.cat(feats, 1).permute(0, 2, 3, 1))  # (B, S, points, d/2)
        return self.vision_out(torch.cat([x.amax(2), x.mean(2)], -1))

    def forward(self, batch: dict[str, Tensor], use_vision: Tensor | bool = True) -> tuple[Tensor, Tensor, Tensor]:
        """`use_vision` may be a per-page mask. Returns class logits, link logits and normalised stroke states."""
        shape, geom, box, mask, links = (batch[k] for k in ("shape", "geom", "box", "mask", "links"))
        b, n = mask.shape
        h = self.conv(shape.flatten(0, 1).transpose(1, 2))
        x = self.embed(torch.cat([h.amax(-1), h.mean(-1), geom.flatten(0, 1)], -1)).view(b, n, -1)
        if isinstance(use_vision, bool):
            use_vision = torch.full((b,), use_vision, device=mask.device)
        x = x + (torch.where(use_vision[:, None, None], self.look(batch["ink"], mask), self.no_vision) if use_vision.any() else self.no_vision)
        order = torch.arange(n, device=box.device, dtype=box.dtype).expand(b, n)
        pf = pair_features(box[:, :, None], box[:, None], order[:, :, None], order[:, None])
        bias = self.pair_bias(pf).permute(0, 3, 1, 2).masked_fill(~mask[:, None, None], -1e4)
        for blk in self.blocks:
            x = blk(x, bias)
        x = self.norm(x)
        p, i, j = links.unbind(1)
        hi, hj = x[p, i], x[p, j]
        lp = pair_features(box[p, i], box[p, j], order[p, i], order[p, j])
        return self.cls_head(x), self.link_head(torch.cat([hi * hj, (hi - hj).abs(), lp], -1)).squeeze(-1), x

    def relate(self, x: Tensor, box: Tensor, groups: Tensor, n_groups: int, pairs: Tensor) -> Tensor:
        """x (N, d) and box (N, 4) for all strokes in the batch, groups (N,) in [0, n_groups), pairs (R, 2) of group ids."""
        ones = x.new_ones(len(x))
        count = x.new_zeros(n_groups).index_add_(0, groups, ones).clamp_min(1)
        g = x.new_zeros(n_groups, x.shape[1]).index_add_(0, groups, x) / count[:, None]
        g = self.group_proj(g)
        idx = groups[:, None].expand(-1, 2)
        lo = box.new_full((n_groups, 2), 1e9).scatter_reduce(0, idx, box[:, :2], "amin")
        hi = box.new_full((n_groups, 2), -1e9).scatter_reduce(0, idx, box[:, 2:], "amax")
        gb, rank = torch.cat([lo, hi], 1), torch.arange(n_groups, device=box.device, dtype=box.dtype)
        a, b = pairs.unbind(1)
        pf = pair_features(gb[a], gb[b], rank[a], rank[b])
        return self.rel_head(torch.cat([g[a], g[b], g[a] * g[b], pf.to(g.dtype)], -1))
