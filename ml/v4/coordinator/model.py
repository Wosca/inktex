"""Stroke-only page coordinator: one forward pass gives a class per stroke and a same-group score per candidate link."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from v4.coordinator.pages import N_GEOM
from v4.coordinator.schema import CLASSES


@dataclass
class CoordinatorConfig:
    d: int = 256
    layers: int = 6
    heads: int = 8
    dropout: float = 0.1
    n_classes: int = len(CLASSES)

    def to_dict(self) -> dict:
        return asdict(self)


def pair_features(bi: Tensor, bj: Tensor, oi: Tensor, oj: Tensor) -> Tensor:
    """Relative geometry of two boxes (in handwriting units) and their distance in writing order."""
    ci, cj = (bi[..., :2] + bi[..., 2:]) / 2, (bj[..., :2] + bj[..., 2:]) / 2
    d = cj - ci
    gap = torch.maximum(bi[..., :2] - bj[..., 2:], bj[..., :2] - bi[..., 2:])  # negative = overlap
    si, sj = bi[..., 2:] - bi[..., :2], bj[..., 2:] - bj[..., :2]
    o = (oj - oi).unsqueeze(-1)
    slog = lambda x: torch.sign(x) * torch.log1p(x.abs())  # noqa: E731
    return torch.cat([slog(d), slog(gap), torch.log1p(d.norm(dim=-1, keepdim=True)),
                      torch.log1p(sj) - torch.log1p(si), slog(o), (o.abs() <= 1).to(d.dtype)], -1)


N_PAIR = 9


class Block(nn.Module):
    def __init__(self, c: CoordinatorConfig) -> None:
        super().__init__()
        self.h, self.p = c.heads, c.dropout
        self.n1, self.n2 = nn.LayerNorm(c.d), nn.LayerNorm(c.d)
        self.qkv, self.out = nn.Linear(c.d, 3 * c.d), nn.Linear(c.d, c.d)
        self.ff = nn.Sequential(nn.Linear(c.d, 4 * c.d), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(4 * c.d, c.d))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: Tensor, bias: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.n2(x)))


class PageCoordinator(nn.Module):
    def __init__(self, cfg: CoordinatorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.conv = nn.Sequential(nn.Conv1d(4, d // 4, 5, padding=2), nn.GELU(), nn.Conv1d(d // 4, d // 2, 5, 2, 2), nn.GELU(),
                                  nn.Conv1d(d // 2, d // 2, 3, padding=1), nn.GELU())
        self.embed = nn.Sequential(nn.Linear(d + N_GEOM, d), nn.GELU(), nn.Linear(d, d))
        self.pair_bias = nn.Sequential(nn.Linear(N_PAIR, 48), nn.GELU(), nn.Linear(48, cfg.heads))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.cls_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, cfg.n_classes))
        self.link_head = nn.Sequential(nn.Linear(2 * d + N_PAIR, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 1))

    def forward(self, shape: Tensor, geom: Tensor, box: Tensor, mask: Tensor, links: Tensor) -> tuple[Tensor, Tensor]:
        b, n = mask.shape
        h = self.conv(shape.flatten(0, 1).transpose(1, 2))
        h = torch.cat([h.amax(-1), h.mean(-1)], -1).view(b, n, -1)
        x = self.embed(torch.cat([h, geom], -1))
        order = torch.arange(n, device=box.device, dtype=box.dtype).expand(b, n)
        pf = pair_features(box[:, :, None], box[:, None], order[:, :, None], order[:, None])
        bias = self.pair_bias(pf).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None], -1e4)
        for blk in self.blocks:
            x = blk(x, bias)
        x = self.norm(x)
        p, i, j = links.unbind(1)
        hi, hj = x[p, i], x[p, j]
        lp = pair_features(box[p, i], box[p, j], order[p, i], order[p, j])
        link = self.link_head(torch.cat([hi * hj, (hi - hj).abs(), lp], -1)).squeeze(-1)
        return self.cls_head(x), link
