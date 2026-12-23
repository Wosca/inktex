"""InkTeX v3: ~125M high-res bimodal math recognizer.

Architecture (``inktex_v3_125m``):
  - StrokeChunkEncoderV3:  14L x d=576 (9 heads, SwiGLU FFN 1536) over overlapping 8-pt sub-stroke chunks,
                           2D Fourier + temporal PE, zero-init bias-free FiLM writer conditioning on blocks
                           (6, 9, 13), built-in LoRA r=8 on blocks (10, 11, 12, 13), grad checkpointing.
  - VisionFPNEncoderV3:    ConvNeXt-V2-Tiny (FCMAE in22k->in1k@384, 2-ch stem: RGB-sum ch0 + zero ch1)
                           + s8/s16/s32 FPN + (1, 2) anisotropic horizontal reduction -> 24 rows x W/16 cols
                           (W <= 1536 -> <= 2304 tokens) + 2 global pre-norm SwiGLU Transformer layers with
                           factorized 2D RoPE on (row, col) at d=512 / 8 heads.
  - BimodalCrossFusionV3:  2 symmetric layers of gated bidirectional cross-attention
                           (stroke->vision AND vision->stroke, zero-init tanh gates) at d=512 / 8 heads.
                           Degrades exactly to pure stroke or pure vision memory.
  - SharedBidiDecoderV3:   6L x d=512 (8 heads, SwiGLU 1536), shared L2R/R2L via <BOS_L2R>/<BOS_R2L>,
                           ALiBi, tied embeddings, fused SDPA, KV-cached greedy and beam (+R2L rescoring).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from v2.ink_preprocess import CHUNK_META_DIM, CHUNK_SIZE, POINT_FEATURE_DIM, STYLE_POINT_DIM
from v2.model import (
    DropPath,
    LoRALinear,
    StrokeChunkEncoder,
    VisionFPNEncoder,
    WriterStyleEncoder,
    alibi_slopes,
    sinusoidal_2d_grid,
)

MODALITY_MODES_V3 = ("auto", "vision", "stroke", "bimodal")
CHECKPOINT_FORMAT_V3 = "inktex-v3-checkpoint-v1"
_TUPLE_FIELDS = ("film_layers", "lora_layers")


@dataclass(slots=True)
class InkTeXV3Config:
    preset: str = "inktex_v3_125m"
    vocab_size: int = 448
    pad_id: int = 0
    bos_l2r_id: int = 1
    bos_r2l_id: int = 2
    eos_id: int = 3
    unk_id: int = 4

    # Stroke encoder
    point_dim: int = POINT_FEATURE_DIM
    chunk_meta_dim: int = CHUNK_META_DIM
    chunk_size: int = CHUNK_SIZE
    stroke_stem_dim: int = 256
    stroke_dim: int = 576
    stroke_layers: int = 14
    stroke_heads: int = 9
    stroke_ffn_dim: int = 1536
    stroke_dropout: float = 0.10
    stroke_drop_path: float = 0.10
    structure_symbol_classes: int = 0

    # Personalization (built in from Day 1, 0-indexed blocks)
    style_point_dim: int = STYLE_POINT_DIM
    style_dim: int = 64
    film_layers: tuple[int, ...] = (6, 9, 13)
    lora_layers: tuple[int, ...] = (10, 11, 12, 13)
    lora_rank: int = 8
    lora_alpha: float = 16.0

    # Vision encoder
    vision_backbone: str = "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
    vision_pretrained: bool = True
    vision_in_chans: int = 2
    vision_fpn_dim: int = 256
    vision_height: int = 192
    vision_max_width: int = 1536
    vision_global_layers: int = 2
    vision_global_heads: int = 8
    vision_global_ffn_dim: int = 1536
    vision_rope_base: float = 100.0
    vision_dropout: float = 0.05
    vision_drop_path: float = 0.05

    # Fusion & decoder
    d_model: int = 512
    fusion_layers: int = 2
    fusion_heads: int = 8
    fusion_ffn_dim: int = 1024
    fusion_dropout: float = 0.10
    decoder_layers: int = 6
    decoder_heads: int = 8
    decoder_ffn_dim: int = 1536
    decoder_dropout: float = 0.10
    max_tokens: int = 256

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in _TUPLE_FIELDS:
            d[k] = list(getattr(self, k))
        return d

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "InkTeXV3Config":
        fields = cls.__dataclass_fields__
        unknown = sorted(set(value) - set(fields))
        if unknown:
            raise ValueError(f"Unknown InkTeXV3Config keys: {unknown}")
        return cls(**{k: (tuple(v) if k in _TUPLE_FIELDS else v) for k, v in value.items()})


def get_v3_config(preset: str = "inktex_v3_125m", vocab_size: int = 448, **overrides: Any) -> InkTeXV3Config:
    if preset == "inktex_v3_125m":
        cfg = InkTeXV3Config(preset=preset, vocab_size=vocab_size)
    elif preset == "inktex_v3_base_170m":
        cfg = InkTeXV3Config(
            preset=preset,
            vocab_size=vocab_size,
            vision_backbone="convnextv2_base.fcmae_ft_in22k_in1k_384",
            vision_fpn_dim=320,
        )
    elif preset == "v4_mini":
        # 84.4M (~169 MB FP16) KD student (v4/distill_mini.py). Same widths, token grid and vocab as both teachers, so depth and
        # the ConvNeXt size are the only things cut and teacher layers can be copied in. The encoder runs once per expression, so
        # it keeps the depth; the decoder runs once per token. Apache-2.0 swap: vision_backbone="convnext_nano.in12k_ft_in1k".
        cfg = InkTeXV3Config(
            preset=preset,
            vocab_size=vocab_size,
            stroke_layers=8,
            stroke_dropout=0.05,
            stroke_drop_path=0.0,
            film_layers=(4, 7),
            lora_layers=(4, 5, 6, 7),
            vision_backbone="convnextv2_nano.fcmae_ft_in22k_in1k_384",
            vision_global_layers=2,
            vision_drop_path=0.0,
            fusion_layers=2,
            fusion_dropout=0.05,
            decoder_layers=4,
            decoder_dropout=0.05,
        )
    elif preset == "inktex_v3_tiny":
        # Fast CPU unit-test preset (random-init convnext_atto, no network access).
        cfg = InkTeXV3Config(
            preset=preset,
            vocab_size=vocab_size,
            stroke_stem_dim=32,
            stroke_dim=64,
            stroke_layers=4,
            stroke_heads=4,
            stroke_ffn_dim=128,
            style_dim=16,
            film_layers=(1, 3),
            lora_layers=(2, 3),
            lora_rank=4,
            lora_alpha=8.0,
            vision_backbone="convnext_atto",
            vision_pretrained=False,
            vision_fpn_dim=32,
            vision_global_layers=1,
            vision_global_heads=4,
            vision_global_ffn_dim=128,
            d_model=64,
            fusion_layers=1,
            fusion_heads=4,
            fusion_ffn_dim=128,
            decoder_layers=2,
            decoder_heads=4,
            decoder_ffn_dim=128,
        )
    else:
        raise ValueError(f"Unknown InkTeX v3 preset: {preset}")
    cfg = replace(cfg, **{k: (tuple(v) if k in _TUPLE_FIELDS else v) for k, v in overrides.items()})
    if cfg.d_model % cfg.decoder_heads or cfg.d_model % cfg.fusion_heads or cfg.d_model % cfg.vision_global_heads:
        raise ValueError("d_model must be divisible by decoder/fusion/vision_global heads")
    if (cfg.d_model // cfg.vision_global_heads) % 4:
        raise ValueError("2D RoPE needs vision head_dim divisible by 4")
    if cfg.stroke_dim % cfg.stroke_heads:
        raise ValueError("stroke_dim must be divisible by stroke_heads")
    bad = [i for i in (*cfg.film_layers, *cfg.lora_layers) if not 0 <= i < cfg.stroke_layers]
    if bad:
        raise ValueError(f"film/lora layer indices out of range for {cfg.stroke_layers} stroke layers: {bad}")
    return cfg


# --------------------------------------------------------------------------- Primitives


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def _safe_key_mask(mask: torch.Tensor) -> torch.Tensor:
    """Never leave a row fully masked (unmask key 0 on all-pad rows) so softmax stays finite."""
    all_pad = mask.all(dim=1, keepdim=True)
    first = torch.arange(mask.shape[1], device=mask.device).eq(0).unsqueeze(0)
    return mask & ~(all_pad & first)


def _key_bias(mask: torch.Tensor | None, bsz: int, length: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    bias = torch.zeros((bsz, 1, 1, length), dtype=dtype, device=device)
    if mask is None:
        return bias
    return bias.masked_fill(_safe_key_mask(mask)[:, None, None, :], float("-inf"))


def rope_2d_tables(
    height: int,
    width: int,
    head_dim: int,
    device: torch.device,
    *,
    base: float = 100.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Factorized 2D RoPE tables ``[N, head_dim]`` for *column-major* tokens (index = col * H + row).

    The first half of each head rotates with the row index, the second half with the column index.
    """
    quarter = head_dim // 4
    inv = 1.0 / (base ** (torch.arange(quarter, device=device, dtype=torch.float32) / max(quarter, 1)))
    rows = torch.arange(height, device=device, dtype=torch.float32).repeat(width)
    cols = torch.arange(width, device=device, dtype=torch.float32).repeat_interleave(height)
    r_ang = rows[:, None] * inv
    c_ang = cols[:, None] * inv
    ang = torch.cat([r_ang, r_ang, c_ang, c_ang], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: ``[B, heads, N, head_dim]``; cos/sin: ``[N, head_dim]``."""
    x1, x2, x3, x4 = x.chunk(4, dim=-1)
    rot = torch.cat([-x2, x1, -x4, x3], dim=-1)
    return x * cos.to(x.dtype) + rot * sin.to(x.dtype)


# --------------------------------------------------------------------------- Stroke Chunk Encoder


class StrokeBlockV3(nn.Module):
    """Pre-norm global self-attention block with SwiGLU FFN, FiLM writer conditioning and LoRA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        drop_path: float,
        *,
        style_dim: int = 0,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = LoRALinear(dim, dim, lora_rank=lora_rank, lora_alpha=lora_alpha)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = LoRALinear(dim, dim, lora_rank=lora_rank, lora_alpha=lora_alpha)
        self.out_proj = LoRALinear(dim, dim, lora_rank=lora_rank, lora_alpha=lora_alpha)
        self.attn_drop = dropout
        self.proj_drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim, dropout)
        self.ffn_drop = nn.Dropout(dropout)
        self.dp2 = DropPath(drop_path)
        self.has_film = style_dim > 0
        if self.has_film:
            # bias=False -> exact zero change when writer_style == 0, even after training.
            self.film = nn.Linear(style_dim, dim * 2, bias=False)
            nn.init.zeros_(self.film.weight)
            self.film_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        writer_style: torch.Tensor | None = None,
        external_lora: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        use_explicit_attn: bool = False,
    ) -> torch.Tensor:
        bsz, seq, _ = x.shape
        h = self.norm1(x)
        if self.has_film and writer_style is not None:
            gamma, beta = self.film(writer_style).chunk(2, dim=-1)
            strength = self.film_scale.tanh()
            h = h * (1.0 + strength * gamma.tanh().unsqueeze(1)) + strength * beta.tanh().unsqueeze(1)
        q = self.q_proj(h, external_lora.get("q") if external_lora else None)
        k = self.k_proj(h)
        v = self.v_proj(h, external_lora.get("v") if external_lora else None)
        q = q.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        safe = _safe_key_mask(padding_mask)
        if use_explicit_attn:
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            attn = scores.masked_fill(safe[:, None, None, :], -1e4).softmax(dim=-1) @ v
        else:
            bias = torch.zeros((bsz, 1, 1, seq), dtype=q.dtype, device=x.device)
            bias = bias.masked_fill(safe[:, None, None, :], float("-inf"))
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.attn_drop if self.training else 0.0,
            )
        attn = attn.transpose(1, 2).reshape(bsz, seq, self.dim)
        x = x + self.dp1(self.proj_drop(self.out_proj(attn, external_lora.get("o") if external_lora else None)))
        x = x + self.dp2(self.ffn_drop(self.ffn(self.norm2(x))))
        return x


class StrokeChunkEncoderV3(StrokeChunkEncoder):
    """v2's proven point stem / attention pool / Fourier+temporal PE, with SwiGLU v3 blocks."""

    def __init__(self, cfg: InkTeXV3Config):
        # Build the v2 stem with zero v2 blocks, then attach the v3 blocks (forward() is inherited and
        # already handles grad checkpointing, external LoRA and masking).
        super().__init__(replace(cfg, stroke_layers=0))  # type: ignore[arg-type]
        self.cfg = cfg
        dpr = torch.linspace(0.0, cfg.stroke_drop_path, cfg.stroke_layers).tolist()
        film_set, lora_set = set(cfg.film_layers), set(cfg.lora_layers)
        self.blocks = nn.ModuleList([
            StrokeBlockV3(
                cfg.stroke_dim,
                cfg.stroke_heads,
                cfg.stroke_ffn_dim,
                cfg.stroke_dropout,
                dpr[i],
                style_dim=cfg.style_dim if i in film_set else 0,
                lora_rank=cfg.lora_rank if i in lora_set else 0,
                lora_alpha=cfg.lora_alpha,
            )
            for i in range(cfg.stroke_layers)
        ])


# --------------------------------------------------------------------------- Vision FPN Encoder


class VisionGlobalBlockV3(nn.Module):
    """Pre-norm global self-attention over the 24 x W/16 grid with factorized 2D RoPE + SwiGLU."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float, drop_path: float):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = dropout
        self.drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, dropout)
        self.dp2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor, key_bias: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, n, _ = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(bsz, n, 3, self.num_heads, self.head_dim)
        q = apply_rope_2d(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope_2d(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_bias.to(q.dtype), dropout_p=self.attn_drop if self.training else 0.0,
        )
        x = x + self.dp1(self.drop(self.out(attn.transpose(1, 2).reshape(bsz, n, self.d_model))))
        x = x + self.dp2(self.drop(self.ffn(self.norm2(x))))
        return x


class VisionFPNEncoderV3(VisionFPNEncoder):
    """v2 ConvNeXt-V2 FPN (FCMAE 2-ch stem surgery inherited) + global 2D-RoPE Transformer layers."""

    def __init__(self, cfg: InkTeXV3Config):
        super().__init__(cfg)  # type: ignore[arg-type]
        self.cfg = cfg
        dpr = torch.linspace(0.0, cfg.vision_drop_path, max(cfg.vision_global_layers, 1)).tolist()
        self.global_blocks = nn.ModuleList([
            VisionGlobalBlockV3(cfg.d_model, cfg.vision_global_heads, cfg.vision_global_ffn_dim,
                                cfg.vision_dropout, dpr[i])
            for i in range(cfg.vision_global_layers)
        ])
        self.global_norm = nn.LayerNorm(cfg.d_model) if cfg.vision_global_layers > 0 else nn.Identity()
        self.grad_checkpointing = False

    def set_grad_checkpointing(self, enabled: bool) -> None:
        self.grad_checkpointing = bool(enabled)
        # timm's features_only wrapper checkpoints each whole stage as ONE segment (stages_2 = 27 blocks), so the
        # recompute holds every activation of that stage at once. Checkpoint per block instead: same maths.
        stages = [m for n, m in self.backbone.named_children() if n.startswith("stages_") and hasattr(m, "grad_checkpointing")]
        for m in stages:
            m.grad_checkpointing = bool(enabled)
        if not stages and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(bool(enabled))

    def valid_column_mask(self, image_widths: torch.Tensor | None, bsz: int, h_f: int, w_f: int, device: torch.device) -> torch.Tensor:
        if image_widths is None:
            return torch.zeros((bsz, w_f * h_f), dtype=torch.bool, device=device)
        iw = image_widths.to(device=device, dtype=torch.long)
        # image_width <= 0 -> image absent in a mixed batch -> mask ALL vision tokens
        valid_cols = torch.where(
            iw > 0,
            torch.div(iw + self.col_stride - 1, self.col_stride, rounding_mode="floor").clamp(1, w_f),
            torch.zeros_like(iw),
        )
        return (torch.arange(w_f, device=device)[None] >= valid_cols[:, None]).repeat_interleave(h_f, dim=1)

    def forward(self, images: torch.Tensor, image_widths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        p3, p4, p5 = self.backbone(images)
        f5 = self.lat5(p5)
        f4 = self.lat4(p4) + F.interpolate(f5, size=p4.shape[-2:], mode="nearest")
        f3 = self.lat3(p3) + F.interpolate(f4, size=p3.shape[-2:], mode="nearest")
        feat = self.aniso_pw(F.gelu(self.aniso_dw(f3)))  # [B, D, 24, W/16]
        bsz, _, h_f, w_f = feat.shape
        values = self.norm(feat.permute(0, 2, 3, 1))
        values = values + sinusoidal_2d_grid(h_f, w_f, self.cfg.d_model, values.device, values.dtype)
        tokens = values.transpose(1, 2).flatten(1, 2)  # column-major: [B, W_f * H_f, D]
        mask = self.valid_column_mask(image_widths, bsz, h_f, w_f, tokens.device)

        if len(self.global_blocks):
            cos, sin = rope_2d_tables(h_f, w_f, self.cfg.d_model // self.cfg.vision_global_heads,
                                      tokens.device, base=self.cfg.vision_rope_base)
            key_bias = _key_bias(mask, bsz, tokens.shape[1], torch.float32, tokens.device)
            for blk in self.global_blocks:
                if self.grad_checkpointing and self.training:
                    tokens = checkpoint(blk, tokens, key_bias, cos, sin, use_reentrant=False)
                else:
                    tokens = blk(tokens, key_bias, cos, sin)
            tokens = self.global_norm(tokens)
        return tokens, mask


# --------------------------------------------------------------------------- Bimodal Cross Fusion


class GatedCrossBlockV3(nn.Module):
    """One direction of gated cross-attention: ``x`` queries ``ctx``. Zero-init tanh gates, and the
    residual is multiplied by ``ctx_avail`` so a missing/dropped modality is an exact no-op."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, d_model * 2)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout
        self.drop = nn.Dropout(dropout)
        self.gate_attn = nn.Parameter(torch.zeros(()))
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, dropout)
        self.gate_ffn = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        x: torch.Tensor,             # [B, N_q, D]
        ctx: torch.Tensor,           # [B, N_k, D]
        ctx_bias: torch.Tensor,      # [B, 1, 1, N_k] additive key bias
        ctx_avail: torch.Tensor,     # [B, 1, 1] 1.0 if ctx modality present
    ) -> torch.Tensor:
        bsz, n_q, _ = x.shape
        n_k = ctx.shape[1]
        q = self.q_proj(self.norm_q(x)).reshape(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(ctx)).reshape(bsz, n_k, 2, self.num_heads, self.head_dim)
        k, v = kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=ctx_bias.to(q.dtype), dropout_p=self.attn_drop if self.training else 0.0,
        )
        attn = self.drop(self.out_proj(attn.transpose(1, 2).reshape(bsz, n_q, self.d_model)))
        avail = ctx_avail.to(x.dtype)
        x = x + (self.gate_attn.tanh() * avail) * attn
        x = x + (self.gate_ffn.tanh() * avail) * self.ffn(self.norm_ffn(x))
        return x


class FusionLayerV3(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.s2v = GatedCrossBlockV3(d_model, num_heads, ffn_dim, dropout)  # stroke queries vision
        self.v2s = GatedCrossBlockV3(d_model, num_heads, ffn_dim, dropout)  # vision queries stroke

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        s_bias: torch.Tensor,
        v_bias: torch.Tensor,
        s_avail: torch.Tensor,
        v_avail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Symmetric: both directions read the previous layer's states.
        return self.s2v(s, v, v_bias, v_avail), self.v2s(v, s, s_bias, s_avail)


class BimodalCrossFusionV3(nn.Module):
    def __init__(self, cfg: InkTeXV3Config):
        super().__init__()
        self.stroke_to_dec = nn.Linear(cfg.stroke_dim, cfg.d_model)
        self.stroke_norm = nn.LayerNorm(cfg.d_model)
        self.vision_norm = nn.LayerNorm(cfg.d_model)
        self.stroke_mod_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.vision_mod_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        nn.init.normal_(self.stroke_mod_emb, std=0.02)
        nn.init.normal_(self.vision_mod_emb, std=0.02)
        self.blocks = nn.ModuleList([
            FusionLayerV3(cfg.d_model, cfg.fusion_heads, cfg.fusion_ffn_dim, cfg.fusion_dropout)
            for _ in range(cfg.fusion_layers)
        ])
        self.grad_checkpointing = False

    def project_stroke(self, stroke_raw: torch.Tensor) -> torch.Tensor:
        return self.stroke_norm(self.stroke_to_dec(stroke_raw)) + self.stroke_mod_emb

    def project_vision(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        return self.vision_norm(vision_tokens) + self.vision_mod_emb

    def fuse(
        self,
        s: torch.Tensor,
        s_mask: torch.Tensor,
        v: torch.Tensor,
        v_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = s.shape[0]
        s_avail = (~s_mask).any(dim=1).to(s.dtype)[:, None, None]
        v_avail = (~v_mask).any(dim=1).to(v.dtype)[:, None, None]
        s_bias = _key_bias(s_mask, bsz, s.shape[1], torch.float32, s.device)
        v_bias = _key_bias(v_mask, bsz, v.shape[1], torch.float32, v.device)
        for layer in self.blocks:
            if self.grad_checkpointing and self.training:
                s, v = checkpoint(layer, s, v, s_bias, v_bias, s_avail, v_avail, use_reentrant=False)
            else:
                s, v = layer(s, v, s_bias, v_bias, s_avail, v_avail)
        s = s.masked_fill(s_mask.unsqueeze(-1), 0.0)
        v = v.masked_fill(v_mask.unsqueeze(-1), 0.0)
        return torch.cat([s, v], dim=1), torch.cat([s_mask, v_mask], dim=1)


# --------------------------------------------------------------------------- Shared Bidirectional Decoder


class DecoderBlockV3(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, d_model * 3)
        self.self_out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, d_model * 2)
        self.cross_out = nn.Linear(d_model, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, dropout)
        self.attn_drop = dropout
        self.drop = nn.Dropout(dropout)

    def project_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, mem_len, _ = memory.shape
        kv = self.cross_kv(memory).reshape(bsz, mem_len, 2, self.num_heads, self.head_dim)
        return kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, self_bias: torch.Tensor, mem_bias: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        qkv = self.self_qkv(self.norm1(x)).reshape(bsz, seq, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        p = self.attn_drop if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=self_bias.to(q.dtype), dropout_p=p)
        x = x + self.drop(self.self_out(attn.transpose(1, 2).reshape(bsz, seq, self.d_model)))
        cq = self.cross_q(self.norm2(x)).reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        mk, mv = self.project_memory(memory)
        c_attn = F.scaled_dot_product_attention(cq, mk, mv, attn_mask=mem_bias.to(cq.dtype), dropout_p=p)
        x = x + self.drop(self.cross_out(c_attn.transpose(1, 2).reshape(bsz, seq, self.d_model)))
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x

    def forward_cached(
        self,
        x: torch.Tensor,
        self_bias: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        mem_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Full-sequence teacher-forcing block reusing pre-projected ``(mem_k, mem_v)``."""
        bsz, seq, _ = x.shape
        qkv = self.self_qkv(self.norm1(x)).reshape(bsz, seq, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=self_bias.to(q.dtype), dropout_p=0.0)
        x = x + self.self_out(attn.transpose(1, 2).reshape(bsz, seq, self.d_model))
        cq = self.cross_q(self.norm2(x)).reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        c_attn = F.scaled_dot_product_attention(cq, mem_k, mem_v, attn_mask=mem_bias.to(cq.dtype), dropout_p=0.0)
        x = x + self.cross_out(c_attn.transpose(1, 2).reshape(bsz, seq, self.d_model))
        x = x + self.ffn(self.norm3(x))
        return x

    def step_cached(
        self,
        x: torch.Tensor,                  # [N, 1, D]
        past_k: torch.Tensor | None,      # [N, H, t, Dh]
        past_v: torch.Tensor | None,
        self_bias: torch.Tensor,          # [1, H, 1, t+1]
        mem_k: torch.Tensor,              # [B, H, M, Dh]; N = B * beams, beams of one memory row contiguous
        mem_v: torch.Tensor,
        mem_bias: torch.Tensor,           # [B, 1, 1, M]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, b = x.shape[0], mem_k.shape[0]
        qkv = self.self_qkv(self.norm1(x)).reshape(n, 1, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        full_k = k if past_k is None else torch.cat([past_k, k], dim=2)
        full_v = v if past_v is None else torch.cat([past_v, v], dim=2)
        s_attn = F.scaled_dot_product_attention(q, full_k, full_v, attn_mask=self_bias.to(q.dtype))
        x = x + self.self_out(s_attn.transpose(1, 2).reshape(n, 1, self.d_model))
        # Beams are the query sequence of one attention call, so the memory K/V is never copied per beam.
        cq = self.cross_q(self.norm2(x)).reshape(b, n // b, self.num_heads, self.head_dim).transpose(1, 2)
        c_attn = F.scaled_dot_product_attention(cq, mem_k, mem_v, attn_mask=mem_bias.to(cq.dtype))
        x = x + self.cross_out(c_attn.transpose(1, 2).reshape(n, 1, self.d_model))
        x = x + self.ffn(self.norm3(x))
        return x, full_k, full_v


class SharedBidiDecoderV3(nn.Module):
    """6L shared decoder for BOTH L2R (<BOS_L2R>) and R2L (<BOS_R2L>) with ALiBi + tied embeddings."""

    def __init__(self, cfg: InkTeXV3Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        self.drop = nn.Dropout(cfg.decoder_dropout)
        self.layers = nn.ModuleList([
            DecoderBlockV3(cfg.d_model, cfg.decoder_heads, cfg.decoder_ffn_dim, cfg.decoder_dropout)
            for _ in range(cfg.decoder_layers)
        ])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.output = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        self.register_buffer("alibi_slopes", alibi_slopes(cfg.decoder_heads), persistent=False)
        self.grad_checkpointing = False

    def _self_bias(self, seq: int, token_padding_mask: torch.Tensor | None, bsz: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(seq, device=device)
        dist = (pos[:, None] - pos[None, :]).clamp_min(0).float()
        bias = -self.alibi_slopes.float()[None, :, None, None] * dist[None, None]
        bias = bias.masked_fill((pos[None, :] > pos[:, None])[None, None], float("-inf"))
        if token_padding_mask is not None:
            safe_tok = token_padding_mask.clone()
            safe_tok[:, 0] = False
            key_pad = torch.zeros((bsz, 1, 1, seq), dtype=torch.float32, device=device)
            bias = bias + key_pad.masked_fill(safe_tok[:, None, None, :], float("-inf"))
        return bias

    def forward(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor | None = None,
        token_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq = tokens.shape
        x = self.drop(self.token_embedding(tokens))
        self_bias = self._self_bias(seq, token_padding_mask, bsz, tokens.device)
        mem_bias = _key_bias(memory_padding_mask, bsz, memory.shape[1], torch.float32, memory.device)
        for layer in self.layers:
            if self.grad_checkpointing and self.training:
                x = checkpoint(layer, x, memory, self_bias, mem_bias, use_reentrant=False)
            else:
                x = layer(x, memory, self_bias, mem_bias)
        return self.output(self.norm(x))

    # ------------------------------------------------------------------ incremental decoding

    def _prepare_memory(
        self, memory: torch.Tensor, memory_padding_mask: torch.Tensor | None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        mem_kv = [layer.project_memory(memory) for layer in self.layers]
        mem_bias = _key_bias(memory_padding_mask, memory.shape[0], memory.shape[1], memory.dtype, memory.device)
        return mem_kv, mem_bias

    def _step(
        self,
        cur_ids: torch.Tensor,
        step_idx: int,
        past_k: list[torch.Tensor | None],
        past_v: list[torch.Tensor | None],
        mem_kv: list[tuple[torch.Tensor, torch.Tensor]],
        mem_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        x = self.token_embedding(cur_ids)
        dtype = mem_kv[0][0].dtype if mem_kv else x.dtype
        dist = torch.arange(step_idx, -1, -1, device=x.device, dtype=torch.float32)[None, None, None, :]
        self_bias = (-self.alibi_slopes.float()[None, :, None, None] * dist).to(dtype)
        new_k: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            x, fk, fv = layer.step_cached(x, past_k[li], past_v[li], self_bias, mem_kv[li][0], mem_kv[li][1], mem_bias)
            new_k.append(fk)
            new_v.append(fv)
        return self.output(self.norm(x))[:, 0], new_k, new_v

    @torch.inference_mode()
    def decode_greedy_cached(
        self,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor | None,
        *,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        max_tokens: int = 256,
    ) -> torch.Tensor:
        """KV-cached greedy decoding. Returns ``[B, T]`` generated ids (after BOS, EOS included)."""
        bsz = memory.shape[0]
        device = memory.device
        mem_kv, mem_bias = self._prepare_memory(memory, memory_padding_mask)
        past_k: list[torch.Tensor | None] = [None] * len(self.layers)
        past_v: list[torch.Tensor | None] = [None] * len(self.layers)
        cur = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        out_tokens: list[torch.Tensor] = []
        for step in range(max_tokens - 1):
            logits, past_k, past_v = self._step(cur, step, past_k, past_v, mem_kv, mem_bias)  # type: ignore[assignment]
            nxt = logits.argmax(dim=-1).masked_fill(finished, pad_id)
            out_tokens.append(nxt)
            finished |= nxt.eq(eos_id)
            if bool(finished.all()):
                break
            cur = nxt[:, None]
        return torch.stack(out_tokens, dim=1) if out_tokens else torch.empty((bsz, 0), dtype=torch.long, device=device)

    @torch.inference_mode()
    def score_r2l(
        self,
        hyps: list[list[int]],
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor | None,
        *,
        length_penalty: float = 0.6,
    ) -> torch.Tensor:
        """Length-normalized R2L log-prob of each L2R body ``hyps[i]`` (memory row i)."""
        cfg = self.cfg
        n = len(hyps)
        device = memory.device
        max_len = max((len(h) for h in hyps), default=0) + 1
        r2l_in = torch.full((n, max_len), cfg.pad_id, dtype=torch.long, device=device)
        r2l_tgt = torch.full((n, max_len), cfg.pad_id, dtype=torch.long, device=device)
        pad_mask = torch.ones((n, max_len), dtype=torch.bool, device=device)
        lens = torch.ones(n, dtype=torch.float32, device=device)
        for i, body in enumerate(hyps):
            rev = list(reversed(body))
            seq_in = [cfg.bos_r2l_id, *rev]
            seq_tg = [*rev, cfg.eos_id]
            r2l_in[i, : len(seq_in)] = torch.tensor(seq_in, dtype=torch.long, device=device)
            r2l_tgt[i, : len(seq_tg)] = torch.tensor(seq_tg, dtype=torch.long, device=device)
            pad_mask[i, : len(seq_in)] = False
            lens[i] = float(len(seq_in))
        logp = F.log_softmax(self(r2l_in, memory, memory_padding_mask, pad_mask).float(), dim=-1)
        tok_lp = torch.gather(logp, 2, r2l_tgt.unsqueeze(-1)).squeeze(-1)
        total = (tok_lp * (~pad_mask).float()).sum(dim=1)
        return total / lens.pow(length_penalty)

    @torch.inference_mode()
    def score_sequences_cached(
        self,
        hyps: list[list[int]],
        batch_indices: Sequence[int],
        mem_kv: list[tuple[torch.Tensor, torch.Tensor]],
        mem_bias: torch.Tensor,
        *,
        direction: str = "l2r",
        max_chunk: int = 96,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Teacher-force arbitrary L2R body sequences reusing pre-projected ``mem_kv``.

        Returns ``(tok_logps, tok_entropies)`` per hypothesis, each of length ``len(body) + 1``
        aligned in **L2R token order** ``[y_1, ..., y_L, EOS]`` (even when ``direction == 'r2l'``).
        """
        if direction not in ("l2r", "r2l"):
            raise ValueError(f"Unknown direction: {direction!r}")
        n = len(hyps)
        if n == 0:
            return [], []
        cfg = self.cfg
        bos = cfg.bos_l2r_id if direction == "l2r" else cfg.bos_r2l_id
        device = mem_bias.device
        out_lp: list[list[float]] = []
        out_ent: list[list[float]] = []
        for s in range(0, n, max_chunk):
            e = min(s + max_chunk, n)
            sub_h = hyps[s:e]
            m = len(sub_h)
            b_idx = torch.tensor(batch_indices[s:e], dtype=torch.long, device=device)
            max_len = max((len(h) for h in sub_h), default=0) + 1
            seq_in = torch.full((m, max_len), cfg.pad_id, dtype=torch.long, device=device)
            seq_tg = torch.full((m, max_len), cfg.pad_id, dtype=torch.long, device=device)
            pad_mask = torch.ones((m, max_len), dtype=torch.bool, device=device)
            lens: list[int] = []
            for i, body in enumerate(sub_h):
                ord_body = body if direction == "l2r" else list(reversed(body))
                L = len(ord_body)
                lens.append(L)
                seq_in[i, 0] = bos
                if L > 0:
                    t_body = torch.tensor(ord_body, dtype=torch.long, device=device)
                    seq_in[i, 1 : L + 1] = t_body
                    seq_tg[i, :L] = t_body
                seq_tg[i, L] = cfg.eos_id
                pad_mask[i, : L + 1] = False
            x = self.token_embedding(seq_in)
            self_bias = self._self_bias(max_len, pad_mask, m, device)
            sub_mb = mem_bias.index_select(0, b_idx)
            for li, layer in enumerate(self.layers):
                mk = mem_kv[li][0].index_select(0, b_idx)
                mv = mem_kv[li][1].index_select(0, b_idx)
                x = layer.forward_cached(x, self_bias, mk, mv, sub_mb)
            logits = self.output(self.norm(x)).float()
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            ent = -(probs * logp).sum(dim=-1)
            tok_lp = torch.gather(logp, 2, seq_tg.unsqueeze(-1)).squeeze(-1)
            tok_lp_cpu = tok_lp.cpu().tolist()
            ent_cpu = ent.cpu().tolist()
            for i, L in enumerate(lens):
                lps = tok_lp_cpu[i][: L + 1]
                ents = ent_cpu[i][: L + 1]
                if direction == "r2l" and L > 1:
                    lps = list(reversed(lps[:L])) + [lps[L]]
                    ents = list(reversed(ents[:L])) + [ents[L]]
                out_lp.append(lps)
                out_ent.append(ents)
        return out_lp, out_ent

    @torch.inference_mode()
    def decode_beam_cached(
        self,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor | None = None,
        *,
        beam_size: int = 5,
        max_tokens: int = 256,
        length_penalty: float = 0.6,
        r2l_alpha: float = 0.0,
        direction: str = "l2r",
        mem_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        mem_bias: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Batched KV-cached L2R (or R2L) beam search with optional shared-decoder R2L rescoring.

        Returns ``best_tokens``, ``beam_tokens`` (B x K, sorted by final score), ``beam_scores``,
        ``l2r_top1_tokens`` and ``best_terminated``. When ``direction == 'r2l'``, decodes from
        ``<BOS_R2L>`` and returns token lists reversed back to L2R order (with ``r2l_alpha`` ignored).
        """
        if beam_size < 1:
            raise ValueError("beam_size must be >= 1")
        if direction not in ("l2r", "r2l"):
            raise ValueError(f"Unknown direction: {direction!r}")
        cfg = self.cfg
        bos_l2r, bos_r2l, eos, pad = cfg.bos_l2r_id, cfg.bos_r2l_id, cfg.eos_id, cfg.pad_id
        start_bos = bos_l2r if direction == "l2r" else bos_r2l
        bsz = memory.shape[0]
        k_beam = beam_size
        if max_tokens <= 1:
            empty: list[list[int]] = [[] for _ in range(bsz)]
            return {"best_tokens": empty, "beam_tokens": [[[] for _ in range(k_beam)] for _ in range(bsz)],
                    "beam_scores": [[0.0] * k_beam for _ in range(bsz)], "l2r_top1_tokens": empty,
                    "best_terminated": [False] * bsz}
        device = memory.device
        vocab = cfg.vocab_size
        banned = tuple({pad, bos_l2r, bos_r2l, cfg.unk_id})
        n_layers = len(self.layers)

        if mem_kv is None or mem_bias is None:
            mem_kv, mem_bias = self._prepare_memory(memory, memory_padding_mask)
        logits0, pk0, pv0 = self._step(
            torch.full((bsz, 1), start_bos, dtype=torch.long, device=device), 0,
            [None] * n_layers, [None] * n_layers, mem_kv, mem_bias,
        )
        logp0 = F.log_softmax(logits0.float(), dim=-1)
        if k_beam > 1:
            logp0[:, list(banned)] = -1e9
        top_lp, top_tok = torch.topk(logp0, k=min(k_beam, vocab), dim=-1)
        if k_beam > vocab:
            extra = k_beam - vocab
            top_lp = torch.cat([top_lp, torch.full((bsz, extra), -1e9, device=device)], dim=1)
            top_tok = torch.cat([top_tok, torch.full((bsz, extra), pad, dtype=torch.long, device=device)], dim=1)

        beam_scores = top_lp
        beam_tokens = top_tok.unsqueeze(-1)
        beam_lens = torch.ones((bsz, k_beam), dtype=torch.long, device=device)
        finished = top_tok.eq(eos)
        past_k: list[torch.Tensor | None] = [t.repeat_interleave(k_beam, 0) for t in pk0]
        past_v: list[torch.Tensor | None] = [t.repeat_interleave(k_beam, 0) for t in pv0]
        offsets = (torch.arange(bsz, device=device) * k_beam)[:, None]

        for step in range(1, max_tokens - 1):
            if bool(finished.all()):
                break
            cur = beam_tokens[:, :, -1].reshape(bsz * k_beam, 1).masked_fill(finished.reshape(-1, 1), pad)
            logits, full_k, full_v = self._step(cur, step, past_k, past_v, mem_kv, mem_bias)
            logp = F.log_softmax(logits.float(), dim=-1).reshape(bsz, k_beam, vocab)
            if k_beam > 1:
                logp[:, :, list(banned)] = -1e9
            if bool(finished.any()):
                fin_lp = torch.full_like(logp, -1e9)
                fin_lp[:, :, pad] = 0.0
                logp = torch.where(finished[:, :, None], fin_lp, logp)
            cand_raw = beam_scores[:, :, None] + logp
            cand_lens = beam_lens + (~finished).long()
            cand_rank = cand_raw / cand_lens.float().pow(length_penalty)[:, :, None]
            _, top_idx = torch.topk(cand_rank.reshape(bsz, -1), k=k_beam, dim=-1)
            parent = top_idx // vocab
            next_tok = top_idx % vocab
            beam_scores = torch.gather(cand_raw.reshape(bsz, -1), 1, top_idx)
            beam_lens = torch.gather(cand_lens, 1, parent)
            parent_fin = torch.gather(finished, 1, parent)
            next_tok = next_tok.masked_fill(parent_fin, pad)
            finished = parent_fin | next_tok.eq(eos)
            gather_tok = parent.unsqueeze(-1).expand(-1, -1, beam_tokens.shape[2])
            beam_tokens = torch.cat([torch.gather(beam_tokens, 1, gather_tok), next_tok.unsqueeze(-1)], dim=-1)
            flat = (offsets + parent).reshape(-1)
            past_k = [fk.index_select(0, flat) for fk in full_k]
            past_v = [fv.index_select(0, flat) for fv in full_v]

        l2r_norm = beam_scores / beam_lens.float().pow(length_penalty)
        l2r_order = torch.argsort(l2r_norm, dim=-1, descending=True)
        l2r_top1 = torch.gather(beam_tokens, 1, l2r_order[:, :1, None].expand(-1, 1, beam_tokens.shape[2]))[:, 0]
        final = l2r_norm
        if direction == "l2r" and r2l_alpha > 0.0 and k_beam > 1:
            bodies: list[list[int]] = []
            for row in beam_tokens.reshape(bsz * k_beam, -1).cpu().tolist():
                body: list[int] = []
                for tid in row:
                    if tid == eos:
                        break
                    if tid not in banned:
                        body.append(tid)
                bodies.append(body)
            mem_rep = memory.repeat_interleave(k_beam, 0)
            mm_rep = memory_padding_mask.repeat_interleave(k_beam, 0) if memory_padding_mask is not None else None
            r2l_norm = self.score_r2l(bodies, mem_rep, mm_rep, length_penalty=length_penalty).reshape(bsz, k_beam)
            final = (1.0 - r2l_alpha) * l2r_norm + r2l_alpha * r2l_norm

        order = torch.argsort(final, dim=-1, descending=True)
        sorted_tokens = torch.gather(beam_tokens, 1, order.unsqueeze(-1).expand(-1, -1, beam_tokens.shape[2])).cpu().tolist()
        sorted_fin = torch.gather(finished, 1, order).cpu().tolist()
        if direction == "r2l":
            def _rev_row(row: list[int]) -> list[int]:
                body: list[int] = []
                hit_eos = False
                for tid in row:
                    if tid == eos:
                        hit_eos = True
                        break
                    if tid not in banned:
                        body.append(tid)
                body.reverse()
                return [*body, eos] if hit_eos else body

            sorted_tokens = [[_rev_row(row) for row in b_rows] for b_rows in sorted_tokens]
        return {
            "best_tokens": [row[0] for row in sorted_tokens],
            "beam_tokens": sorted_tokens,
            "beam_scores": torch.gather(final, 1, order).cpu().tolist(),
            "l2r_top1_tokens": l2r_top1.cpu().tolist() if direction == "l2r" else [row[0] for row in sorted_tokens],
            "best_terminated": [bool(row[0]) for row in sorted_fin],
        }


# --------------------------------------------------------------------------- Full InkTeX v3 Model


class InkTeXV3Model(nn.Module):
    def __init__(self, cfg: InkTeXV3Config):
        super().__init__()
        self.config = cfg
        self.style_encoder = WriterStyleEncoder(cfg.style_point_dim, cfg.style_dim)
        self.stroke_encoder = StrokeChunkEncoderV3(cfg)
        self.vision_encoder = VisionFPNEncoderV3(cfg)
        self.fusion = BimodalCrossFusionV3(cfg)
        self.decoder = SharedBidiDecoderV3(cfg)

    # ------------------------------------------------------------------ utilities

    def set_grad_checkpointing(self, enabled: bool = True) -> None:
        self.stroke_encoder.grad_checkpointing = bool(enabled)
        self.vision_encoder.set_grad_checkpointing(enabled)
        self.fusion.grad_checkpointing = bool(enabled)
        self.decoder.grad_checkpointing = bool(enabled)

    def set_lora_enabled(self, enabled: bool) -> None:
        for module in self.modules():
            if isinstance(module, LoRALinear) and module.lora_rank > 0:
                module.lora_enabled = enabled

    def lora_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for module in self.modules():
            if isinstance(module, LoRALinear) and module.lora_rank > 0:
                params.extend([module.lora_a, module.lora_b])
        return params

    @torch.no_grad()
    def merge_lora_(self) -> None:
        for module in self.modules():
            if isinstance(module, LoRALinear) and module.lora_rank > 0:
                module.merge_lora_()

    def parameter_summary(self) -> dict[str, int]:
        def count(module: nn.Module) -> int:
            return sum(p.numel() for p in {id(p): p for p in module.parameters()}.values())

        return {
            "stroke": count(self.stroke_encoder),
            "vision": count(self.vision_encoder),
            "vision_backbone": count(self.vision_encoder.backbone),
            "fusion": count(self.fusion),
            "decoder": count(self.decoder),
            "style": count(self.style_encoder),
            "lora_subset": sum(p.numel() for p in self.lora_parameters()),
            "total": count(self),
        }

    # ------------------------------------------------------------------ forward

    @staticmethod
    def _encode_kept(
        drop: torch.Tensor | None,
        encode_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
        *inputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        """``encode_fn(*inputs)`` on the rows not in ``drop``, scattered back to the full batch (float outputs 0,
        bool masks True on skipped rows). Inputs keep their padded length/width, so kept rows see the same maths."""
        if drop is None or not bool(drop.any()):
            return encode_fn(*inputs)
        bsz = drop.shape[0]
        idx = (~drop).nonzero().squeeze(1)
        if idx.numel() == 0:
            # Keep one (masked) row: the encoder then gets zero grads, not None, which AdamW would skip entirely.
            idx = idx.new_zeros(1)
        # A [1, ...] input (shared writer style) broadcasts over rows and is passed through.
        outs = encode_fn(*(t if t is None or t.shape[0] != bsz else t.index_select(0, idx) for t in inputs))
        return tuple(
            torch.full((bsz, *o.shape[1:]), o.dtype == torch.bool, dtype=o.dtype, device=o.device).index_copy(0, idx, o)
            for o in outs
        )

    def encode(
        self,
        *,
        images: torch.Tensor | None = None,
        image_widths: torch.Tensor | None = None,
        chunk_points: torch.Tensor | None = None,
        chunk_point_mask: torch.Tensor | None = None,
        chunk_meta: torch.Tensor | None = None,
        chunk_mask: torch.Tensor | None = None,
        writer_style: torch.Tensor | None = None,
        modality_mode: str = "auto",
        vision_drop_prob: float = 0.0,
        stroke_drop_prob: float = 0.0,
        return_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return ``(memory, memory_mask, aux)``.

        ``modality_mode``: ``stroke`` (ignore images), ``vision`` (ignore ink), ``bimodal`` (both required),
        ``auto`` (whatever is supplied). Modality dropout only ever drops one side of rows that have both; the
        dropped side is not encoded and is fully masked in ``memory`` and ``aux``.

        ``return_features`` adds ``aux["features"]`` for feature distillation: ``vision_mem`` (raw ``vision_encoder`` tokens, before
        the fusion projection) and ``fused_mem`` (the returned memory), with their padding masks.
        """
        if modality_mode not in MODALITY_MODES_V3:
            raise ValueError(f"Unknown modality_mode: {modality_mode}")
        if modality_mode == "vision":
            chunk_points = None
        elif modality_mode == "stroke":
            images = None
        elif modality_mode == "bimodal" and (images is None or chunk_points is None):
            raise ValueError("modality_mode='bimodal' requires both images and ink chunks")

        aux: dict[str, Any] = {
            "stroke_raw": None, "stroke_mem": None, "stroke_mask": None,
            "vision_mem": None, "vision_mask": None, "undropped_both": None,
        }
        if chunk_points is not None and (chunk_meta is None or chunk_mask is None):
            raise ValueError("chunk_meta and chunk_mask are required with chunk_points")
        if images is None and chunk_points is None:
            raise ValueError("Must supply images, ink chunks, or both")

        # Draw modality dropout before encoding so that a dropped side is never encoded.
        undropped_both = drop_v = drop_s = None
        if images is not None and chunk_points is not None:
            undropped_both = (~chunk_mask).any(dim=1)
            if image_widths is not None:  # same rule as valid_column_mask: a row has an image iff its width > 0
                undropped_both = undropped_both & image_widths.to(device=chunk_mask.device, dtype=torch.long).gt(0)
            if self.training and (vision_drop_prob > 0.0 or stroke_drop_prob > 0.0):
                draw = torch.rand(undropped_both.shape, device=chunk_points.device)
                drop_v = undropped_both & draw.lt(vision_drop_prob)
                drop_s = undropped_both & draw.ge(vision_drop_prob) & draw.lt(vision_drop_prob + stroke_drop_prob)
                undropped_both = undropped_both & ~drop_v & ~drop_s

        s_mem = s_mask = v_mem = v_mask = None
        if chunk_points is not None:
            def encode_stroke(points, meta, mask, style, point_mask):
                raw = self.stroke_encoder(points, meta, mask, writer_style=style, chunk_point_mask=point_mask)
                return raw, self.fusion.project_stroke(raw)

            # The symbol head reads stroke_raw of every row, dropped or not, so it needs them all encoded.
            stroke_raw, s_mem = self._encode_kept(
                drop_s if self.stroke_encoder.symbol_head is None else None,
                encode_stroke, chunk_points, chunk_meta, chunk_mask, writer_style, chunk_point_mask,
            )
            s_mask = chunk_mask if drop_s is None else chunk_mask | drop_s[:, None]
            aux.update(stroke_raw=stroke_raw, stroke_mem=s_mem, stroke_mask=s_mask)
        if images is not None:
            def encode_vision(imgs, widths):
                tok, mask = self.vision_encoder(imgs, widths)
                return (self.fusion.project_vision(tok), mask, *((tok,) if return_features else ()))

            v_mem, v_mask, *v_tok = self._encode_kept(drop_v, encode_vision, images, image_widths)
            if drop_v is not None:
                v_mask = v_mask | drop_v[:, None]
            aux.update(vision_mem=v_mem, vision_mask=v_mask)

        if v_mem is None:
            mem, mask = s_mem, s_mask
        elif s_mem is None:
            mem, mask = v_mem, v_mask
        else:
            aux["undropped_both"] = undropped_both
            mem, mask = self.fusion.fuse(s_mem, s_mask, v_mem, v_mask)
        if return_features:
            aux["features"] = {"vision_mem": v_tok[0] if v_mem is not None else None, "vision_mask": v_mask,
                               "fused_mem": mem, "fused_mask": mask}
        return mem, mask, aux

    def forward(
        self,
        decoder_input: torch.Tensor,
        token_padding_mask: torch.Tensor | None = None,
        r2l_decoder_input: torch.Tensor | None = None,
        r2l_token_padding_mask: torch.Tensor | None = None,
        **encode_kwargs: Any,
    ) -> dict[str, Any]:
        memory, memory_mask, aux = self.encode(**encode_kwargs)
        logits = self.decoder(decoder_input, memory, memory_mask, token_padding_mask)
        r2l_logits = None
        if r2l_decoder_input is not None:
            r2l_logits = self.decoder(r2l_decoder_input, memory, memory_mask, r2l_token_padding_mask)
        sym_logits = None
        if aux["stroke_raw"] is not None and self.stroke_encoder.symbol_head is not None:
            sym_logits = self.stroke_encoder.symbol_head(aux["stroke_raw"])
        return {"logits": logits, "r2l_logits": r2l_logits, "symbol_logits": sym_logits, "aux": aux}


# --------------------------------------------------------------------------- Checkpoint loading


def load_v3_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[InkTeXV3Model, Any, dict[str, Any]]:
    """Load an ``inktex-v3-checkpoint-v1`` file -> ``(model.eval(), LatexTokenizerV3, payload)``.

    ``use_ema=True`` loads ``model_state_dict`` (EMA weights for train checkpoints, souped weights for
    soups); ``use_ema=False`` loads ``live_state_dict`` from a ``recovery.pt``.
    """
    from .tokenizer_v3 import LatexTokenizerV3

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"InkTeX v3 checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT_V3:
        raise ValueError(f"Expected {CHECKPOINT_FORMAT_V3}, got {payload.get('format')!r} in {path}")
    cfg = InkTeXV3Config.from_dict({**payload["model_config"], "vision_pretrained": False})
    model = InkTeXV3Model(cfg)
    key = "model_state_dict" if use_ema else "live_state_dict"
    if key not in payload:
        raise KeyError(f"{path} has no {key} (use_ema={use_ema}); live weights need a recovery.pt")
    model.load_state_dict(payload[key], strict=True)
    if payload.get("lora_enabled"):
        model.set_lora_enabled(True)
    tok = LatexTokenizerV3.from_dict(payload["tokenizer"])
    if len(tok) != cfg.vocab_size:
        raise ValueError(f"Tokenizer size {len(tok)} != model vocab_size {cfg.vocab_size}")
    model.to(device).eval()
    return model, tok, payload


__all__ = [
    "CHECKPOINT_FORMAT_V3",
    "MODALITY_MODES_V3",
    "BimodalCrossFusionV3",
    "InkTeXV3Config",
    "InkTeXV3Model",
    "SharedBidiDecoderV3",
    "StrokeChunkEncoderV3",
    "VisionFPNEncoderV3",
    "apply_rope_2d",
    "get_v3_config",
    "load_v3_checkpoint",
    "rope_2d_tables",
]
