r"""Phase 2 Model: `InkForgeCriticV4` — Local Offline Vision + Token-Localized Defect Critic.

Distills Meta Muse Ember 1.1's full-res (`effort=high`) visual quality judge + `defect_critic_40k`
per-token defect localizations + `handwriting_dna_60k` human calibration into a fast local ~42M
`ConvNeXt-V2-Tiny` + bidirectional LaTeX cross-attention verifier (~200-250 eq/sec on RTX 4070 Ti).

Directly breaks the 20.8% V3<->InkForge echo chamber for:
  1. InkForge v4 multi-objective STaR + DPO (catching `\kappa/k`, `\chi/x`, `\nu/v`, `script_misplaced`, `baseline_drift`).
  2. Gating 200k-300k fresh InkForge v4 synthetic equations for InkTeX v4 clean-corpus training.

Valid domain: InkForge synthetic ink only (`valid_domain = "inkforge_synthetic"` in every checkpoint). Human
samples were only ever labelled clean/borderline (never `true_defect`), so the critic has not learnt what a human
misread looks like: do NOT use it in the HMER reranker or on human ink as a misread detector.

Calibration: training up-weights `true_defect` x2 in the verdict cross-entropy, which multiplies the defect odds
by 2. Raw `p_defect` is therefore inflated: true p = p / (p + w(1 - p)), so a 0.30 gate acts like ~0.18 and a 0.12
gate like ~0.06 in true probability. `prior_correct_probs` undoes it from the class weights stored in the checkpoint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from v3.model_v3 import InkTeXV3Config, VisionFPNEncoderV3
from v3.vision_raster_v3 import select_width_bucket_v3
from v4.prepare_critic_v4_data import DEFECT_CATEGORIES


# Bumped when the padding-mask / input-scale fix landed: older checkpoints were trained on padding tokens.
CRITIC_FORMAT = "inkforge-critic-v4.1"
VALID_DOMAIN = "inkforge_synthetic"


def strips_to_unit_range(images: Tensor) -> Tensor:
    """The single place critic strips are scaled. uint8 (as `strip_to_array` gives) -> /255; float must already be 0-1.

    A float strip outside [0, 1] means scaling was skipped or happens twice somewhere, so it raises instead of guessing.
    """
    if images.dtype == torch.uint8:
        return images.float().div(255.0)
    if not images.is_floating_point():
        raise TypeError(f"critic strips must be uint8 0-255 or float 0-1, got {images.dtype}")
    lo, hi = (float(v) for v in torch.aminmax(images.detach()))
    if lo < 0.0 or hi > 1.0 + 1e-3:
        raise ValueError(f"float critic strips must be in [0, 1], got [{lo:.4g}, {hi:.4g}]: pass the uint8 strip, not a rescaled one")
    return images.float()


def pack_critic_strips(items: Sequence[tuple[Tensor, int]], *, bucket_w: int | None = None) -> tuple[Tensor, Tensor]:
    """Pad `(uint8 strip (2, 192, W), image_width)` items into one `(B, 2, 192, bucket)` uint8 batch.

    Training, validation and `score_rollouts_with_critic_v4` all pack through here, so a strip sees the same
    zero padding (its own width bucket) wherever it is scored.
    """
    bk = int(bucket_w) if bucket_w is not None else max(select_width_bucket_v3(int(w)) for _, w in items)
    images = torch.zeros((len(items), 2, 192, bk), dtype=torch.uint8)
    widths = torch.zeros(len(items), dtype=torch.long)
    for i, (img, w) in enumerate(items):
        if img.dtype != torch.uint8:
            raise TypeError(f"pack_critic_strips expects uint8 strips from strip_to_array, got {img.dtype}")
        ww = min(int(img.shape[-1]), bk)
        images[i, :, :, :ww] = img[:, :, :ww]
        widths[i] = min(int(w), bk)
    return images, widths


def prior_correct_probs(probs: Any, class_weights: Sequence[float]) -> Any:
    """Undo class-weighted cross-entropy: its optimum is p'_k ~ w_k p_k, so p_k = (p'_k / w_k) / sum_j (p'_j / w_j).

    Works on `(..., C)` numpy arrays or tensors. With weights (1, 1, w) this gives p_defect = p / (p + w(1 - p)).
    """
    if isinstance(probs, Tensor):
        q = probs / torch.as_tensor(list(class_weights), dtype=probs.dtype, device=probs.device)
        return q / q.sum(dim=-1, keepdim=True)
    q = np.asarray(probs, dtype=np.float64) / np.asarray(class_weights, dtype=np.float64)
    return q / q.sum(axis=-1, keepdims=True)


@dataclass
class InkForgeCriticV4Config:
    vocab_size: int = 443
    pad_id: int = 0
    cls_id: int = 1  # reuse BOS_L2R slot as CLS query token
    max_text_len: int = 256
    d_model: int = 512
    critic_layers: int = 2
    critic_heads: int = 8
    critic_ffn_dim: int = 1024
    dropout: float = 0.10
    num_verdicts: int = 3
    num_defect_cats: int = len(DEFECT_CATEGORIES)
    vision_cfg: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InkForgeCriticV4Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class InkForgeCriticV4(nn.Module):
    def __init__(self, cfg: InkForgeCriticV4Config, *, vision_pretrained: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        v_cfg = InkTeXV3Config.from_dict(cfg.vision_cfg) if cfg.vision_cfg else InkTeXV3Config(vision_pretrained=vision_pretrained)
        if not vision_pretrained:
            v_cfg.vision_pretrained = False
        self.vision_encoder = VisionFPNEncoderV3(v_cfg)
        self.cfg.vision_cfg = v_cfg.to_dict()

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos_emb = nn.Embedding(cfg.max_text_len + 1, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.critic_heads,
            dim_feedforward=cfg.critic_ffn_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.critic_layers)
        self.out_norm = nn.LayerNorm(cfg.d_model)

        # Token-level offending-token defect localization head
        self.tok_defect_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )

        # Global pooled head: [h_cls, mean_h_tok, mean_vis] -> 3*D
        pool_dim = 3 * cfg.d_model
        self.global_trunk = nn.Sequential(
            nn.Linear(pool_dim, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.d_model),
        )
        self.verdict_head = nn.Linear(cfg.d_model, cfg.num_verdicts)
        self.defect_cat_head = nn.Linear(cfg.d_model, cfg.num_defect_cats)
        # Predicts [legibility_01, naturalness_01, overlap_logit, drift_logit]
        self.quality_head = nn.Linear(cfg.d_model, 4)

    def init_vision_from_v3_ckpt(self, ckpt_path: Path) -> int:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict") or ckpt
        vis_sd = {k[len("vision_encoder.") :]: v for k, v in sd.items() if k.startswith("vision_encoder.")}
        missing, unexpected = self.vision_encoder.load_state_dict(vis_sd, strict=False)
        if missing or unexpected:
            print(f"[critic] init_vision_from_v3: loaded={len(vis_sd)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        return len(vis_sd)

    def forward(
        self,
        images: Tensor,
        image_widths: Tensor,
        tok_ids: Tensor,
    ) -> dict[str, Tensor]:
        """
        Args:
            images: `(B, 2, 192, W)` InkTeX v3 raster strips, uint8 0-255 (preferred) or float 0-1
            image_widths: `(B,)` valid widths in pixels
            tok_ids: `(B, 1 + L)` where col 0 is `cls_id` and cols `1..` are target LaTeX body tokens padded with `pad_id`
        """
        # The v3 encoder was trained on 0-1 strips and returns True where a token is PADDING.
        vis_mem, mem_pad_mask = self.vision_encoder(strips_to_unit_range(images), image_widths)
        vis_valid = ~mem_pad_mask

        B, T = tok_ids.shape
        pos = torch.arange(T, device=tok_ids.device).unsqueeze(0).expand(B, T)
        q = self.emb_drop(self.tok_emb(tok_ids) + self.pos_emb(pos))
        tgt_pad_mask = tok_ids == self.cfg.pad_id

        # Non-causal bidirectional self-attention over target LaTeX + cross-attention over 2D visual strip
        h = self.cross_decoder(
            tgt=q,
            memory=vis_mem,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=mem_pad_mask,
        )
        h = self.out_norm(h)

        h_cls = h[:, 0]
        body_valid = (~tgt_pad_mask[:, 1:]).float().unsqueeze(-1)
        h_tok_mean = (h[:, 1:] * body_valid).sum(dim=1) / body_valid.sum(dim=1).clamp_min(1.0)
        vis_w = vis_valid.float().unsqueeze(-1)
        h_vis_mean = (vis_mem * vis_w).sum(dim=1) / vis_w.sum(dim=1).clamp_min(1.0)

        g = self.global_trunk(torch.cat([h_cls, h_tok_mean, h_vis_mean], dim=-1))
        tok_defect_logits = self.tok_defect_head(h[:, 1:]).squeeze(-1)  # (B, L)

        return {
            "verdict_logits": self.verdict_head(g),
            "defect_cat_logits": self.defect_cat_head(g),
            "quality_out": self.quality_head(g),
            "tok_defect_logits": tok_defect_logits,
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_critic_v4(ckpt_path: Path, device: torch.device) -> tuple[InkForgeCriticV4, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    check_critic_format(ckpt, ckpt_path)
    cfg = InkForgeCriticV4Config.from_dict(ckpt["config"])
    model = InkForgeCriticV4(cfg, vision_pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    # Plain attribute, not a buffer: keeps state_dict (and strict loading) unchanged.
    model.train_class_weights = tuple(float(w) for w in ckpt["class_weights"]) if ckpt.get("class_weights") else None
    return model.to(device).eval(), ckpt


def check_critic_format(ckpt: Any, ckpt_path: Path | str = "<checkpoint>") -> None:
    """Refuse critic checkpoints written before the padding-mask / pixel-scale fix: their scores are meaningless."""
    fmt = ckpt.get("format") if isinstance(ckpt, dict) else None
    if fmt != CRITIC_FORMAT:
        raise ValueError(
            f"{ckpt_path} has critic format {fmt!r}, expected {CRITIC_FORMAT!r}. Older critics attended only to vision "
            "PADDING tokens and saw unscaled 0-255 pixels, so their scores do not depend on the ink: retrain the critic "
            "with v4/train_critic_v4.py."
        )


@torch.inference_mode()
def score_rollouts_with_critic_v4(
    critic: InkForgeCriticV4,
    v3_tok: Any,
    rollout_rows: list[dict[str, Any]],
    indices: list[int],
    device: torch.device,
    *,
    batch_size: int = 24,
    calibrated: bool = False,
    class_weights: Sequence[float] | None = None,
) -> dict[int, tuple[float, float]]:
    """Score selected finished rollouts -> returns `{idx: (p_clean, p_true_defect)}`.

    Rollouts that cannot be scored (no strokes, render error) are logged and left out of the dict; it raises if
    none of `indices` could be scored. By default the probabilities are the raw class-weighted softmax that the
    STaR gates were tuned on (defect weight 2: raw 0.30 ~ true 0.18, raw 0.12 ~ true 0.06). `calibrated=True`
    returns prior-corrected probabilities using `class_weights` or the weights stored in the checkpoint.
    """
    from inkforge.composer import smooth_strokes_catmull_rom
    from v3.tokenizer_v3 import MAX_BODY_TOKENS_V3, safe_standardize_v3
    from v3.vision_raster_v3 import render_strokes_to_strip_v3, select_width_bucket_v3, strip_to_array

    if not indices:
        return {}
    cal_w: Sequence[float] | None = None
    if calibrated:
        cal_w = class_weights if class_weights is not None else getattr(critic, "train_class_weights", None)
        if not cal_w:
            raise ValueError("calibrated=True needs class_weights (none passed and none stored in the critic checkpoint)")
    critic.eval()
    by_bucket: dict[int, list[tuple[int, Tensor, int, list[int]]]] = {}
    failures: list[tuple[int, str]] = []
    for idx in indices:
        r = rollout_rows[idx]
        strokes = r.get("strokes") or []
        if not strokes:
            failures.append((idx, "no strokes"))
            continue
        std = safe_standardize_v3(str(r.get("latex", "")))
        body = v3_tok.encode_body(std)[:MAX_BODY_TOKENS_V3] if std else [v3_tok.unk_id]
        if not body:
            body = [v3_tok.unk_id]
        try:
            # The critic trained on smoothed InkForge ink, and rollouts arrive unsmoothed.
            strip = render_strokes_to_strip_v3(smooth_strokes_catmull_rom(strokes, subdivisions=2))
            img = torch.from_numpy(strip_to_array(strip))
            w = int(strip.image_width)
            bk = select_width_bucket_v3(w)
            by_bucket.setdefault(bk, []).append((idx, img, w, body))
        except Exception as exc:  # one bad rollout must not sink the round, but it must be visible
            failures.append((idx, f"{type(exc).__name__}: {exc}"))
    if failures:
        for idx, msg in failures[:10]:
            print(f"[critic] could not score rollout idx={idx}: {msg}", flush=True)
        print(f"[critic] {len(failures)}/{len(indices)} selected rollouts unscored (absent from the result)", flush=True)
        if len(failures) == len(indices):
            raise RuntimeError(f"critic could not score any of {len(indices)} rollouts; first error: idx={failures[0][0]} {failures[0][1]}")

    scores: dict[int, tuple[float, float]] = {}
    use_amp = device.type == "cuda"
    for bk in sorted(by_bucket):
        items = by_bucket[bk]
        for s in range(0, len(items), batch_size):
            sub = items[s : s + batch_size]
            B = len(sub)
            imgs, widths = pack_critic_strips([(img, w) for _, img, w, _ in sub], bucket_w=bk)
            max_l = max(len(x[3]) for x in sub)
            toks = torch.full((B, 1 + max_l), critic.cfg.pad_id, dtype=torch.long)
            toks[:, 0] = critic.cfg.cls_id
            for bi, (_, _, _, body) in enumerate(sub):
                toks[bi, 1 : len(body) + 1] = torch.tensor(body, dtype=torch.long)
            imgs = imgs.to(device, non_blocking=True)
            widths = widths.to(device, non_blocking=True)
            toks = toks.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = critic(imgs, widths, toks)
            probs = F.softmax(out["verdict_logits"].float(), dim=-1).cpu().numpy()
            if cal_w is not None:
                probs = prior_correct_probs(probs, cal_w)
            for bi, (idx, _, _, _) in enumerate(sub):
                scores[idx] = (float(probs[bi, 0]), float(probs[bi, 2]))
    return scores
