"""Phase 1 Model: Bidirectional L2R+R2L LaTeX Math Prior + Permutation-Equivariant Listwise Beam Reranker.

Uses InkTeX v3/v4's exact 443-token vocabulary (`0=PAD, 1=BOS_L2R, 2=BOS_R2L, 3=EOS, 4=UNK`).
Dual-purpose:
  1. Pure generative bidirectional LaTeX math LM (`lm_l2r_sum`, `lm_r2l_sum`, `lm_min_tok`) for
     zero-shift B5c_union reranking AND InkTeX v4 decoder pre-initialization.
  2. Permutation-equivariant cross-candidate listwise reranker head trained on hygiene-filtered
     Top-5 HMER beam bundles (`perpetual_beam_reranker_v2` + `confusion_reranker_v2`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class LatexPriorV4Config:
    vocab_size: int = 443
    max_seq_len: int = 256
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.05
    rerank_layers: int = 2
    rerank_heads: int = 8
    pad_id: int = 0
    bos_l2r_id: int = 1
    bos_r2l_id: int = 2
    eos_id: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LatexPriorV4Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


LATEX_PRIOR_PRESETS: dict[str, dict[str, int]] = {
    "base": {},  # 32.5M parameters
    # 8.1M of LM parameters (17 MB as an FP16 lm.onnx), plus 1.0M in the reranker head, which lm.onnx does not contain
    "mini": {"d_model": 320, "n_layers": 7, "n_heads": 8, "d_ff": 768, "rerank_layers": 1},
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    T = x.shape[2]
    c = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop_p = dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin).contiguous()
        k = _apply_rope(k.transpose(1, 2), cos, sin).contiguous()
        v = v.transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop_p if self.training else 0.0, is_causal=True
        )
        x = x + F.dropout(self.proj(attn.transpose(1, 2).contiguous().view(B, T, C)), p=self.drop_p, training=self.training)
        h2 = self.norm2(x)
        a, b = self.w12(h2).chunk(2, dim=-1)
        x = x + F.dropout(self.w3(F.silu(a) * b), p=self.drop_p, training=self.training)
        return x


class CrossCandidateRerankerHead(nn.Module):
    """Permutation-equivariant set Transformer over K candidate embeddings + bidirectional LM summary stats."""

    def __init__(self, d_model: int, n_layers: int = 2, n_heads: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        # Input per candidate: [h_eos_l2r (D), h_eos_r2l (D), 7 scalar LM stats]
        self.in_proj = nn.Sequential(
            nn.Linear(2 * d_model + 7, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.score_proj = nn.Linear(d_model, 1)

    def forward(self, cand_feats: Tensor, cand_pad_mask: Tensor) -> Tensor:
        # cand_feats: (G, K, 2*D + 7), cand_pad_mask: (G, K) True where padded
        h = self.in_proj(cand_feats)
        h = self.set_encoder(h, src_key_padding_mask=cand_pad_mask)
        logits = self.score_proj(self.out_norm(h)).squeeze(-1)
        return logits.masked_fill(cand_pad_mask, -1e4)


class LatexPriorV4(nn.Module):
    def __init__(self, cfg: LatexPriorV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.rerank_head = CrossCandidateRerankerHead(
            d_model=cfg.d_model,
            n_layers=cfg.rerank_layers,
            n_heads=cfg.rerank_heads,
            dropout=cfg.dropout,
        )
        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.cfg.pad_id is not None:
            self.tok_emb.weight.data[self.cfg.pad_id].zero_()
        for mod in self.modules():
            if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if self._rope_cos.numel() == 0 or self._rope_cos.shape[0] < seq_len or self._rope_cos.device != device:
            cos, sin = _build_rope_cache(max(seq_len, self.cfg.max_seq_len), self.cfg.d_model // self.cfg.n_heads, device)
            self._rope_cos = cos
            self._rope_sin = sin
        return self._rope_cos, self._rope_sin

    def forward_backbone(self, input_ids: Tensor) -> tuple[Tensor, Tensor]:
        # input_ids: (B, T) -> returns hidden (B, T, D) and logits (B, T, V)
        B, T = input_ids.shape
        cos, sin = self._get_rope(T, input_ids.device)
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.norm_f(x)
        logits = self.lm_head(h)
        return h, logits

    def compute_lm_loss(self, seq_ids: Tensor, sample_weights: Tensor | None = None) -> Tensor:
        # seq_ids: (B, T) including BOS and EOS, padded with pad_id
        x = seq_ids[:, :-1]
        y = seq_ids[:, 1:]
        _, logits = self.forward_backbone(x)
        tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=self.cfg.pad_id, reduction="none")
        tok_loss = tok_loss.view_as(y)
        valid = (y != self.cfg.pad_id).float()
        if sample_weights is None:
            return tok_loss.sum() / valid.sum().clamp_min(1.0)
        seq_loss = tok_loss.sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        w = sample_weights.to(seq_loss.dtype)
        return (seq_loss * w).sum() / w.sum().clamp_min(1e-6)

    def encode_and_score_sequences(self, seq_ids: Tensor) -> dict[str, Tensor]:
        """Score a batch of `[BOS, *body, EOS, PAD...]` sequences, returning EOS hidden state + log-prob stats."""
        x = seq_ids[:, :-1]
        y = seq_ids[:, 1:]
        h, logits = self.forward_backbone(x)
        logp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
        valid = y != self.cfg.pad_id
        tok_lp_masked = tok_lp.masked_fill(~valid, 0.0)
        lengths = valid.sum(dim=1).clamp_min(1)  # includes EOS
        sum_lp = tok_lp_masked.sum(dim=1)
        mean_lp = sum_lp / lengths.float()
        min_lp = tok_lp.masked_fill(~valid, 0.0).min(dim=1).values
        # Hidden state right at the position that predicted EOS (index = lengths - 1)
        eos_pos = (lengths - 1).clamp(min=0, max=h.shape[1] - 1)
        h_eos = h[torch.arange(h.shape[0], device=h.device), eos_pos]
        return {
            "h_eos": h_eos,
            "sum_lp": sum_lp,
            "mean_lp": mean_lp,
            "min_lp": min_lp,
            "lengths": lengths.float(),
        }

    def score_candidate_groups(
        self,
        l2r_ids: Tensor,
        r2l_ids: Tensor,
        group_sizes: Sequence[int],
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Score flattened candidates grouped by `group_sizes` -> returns `(logits [G, Kmax], pad_mask [G, Kmax], flat_stats)`."""
        s_l2r = self.encode_and_score_sequences(l2r_ids)
        s_r2l = self.encode_and_score_sequences(r2l_ids)

        # Build per-candidate feature vector: [h_eos_l2r, h_eos_r2l, 7 normalized scalar LM stats]
        scalars = torch.stack(
            [
                s_l2r["sum_lp"] / 50.0,
                s_l2r["mean_lp"],
                s_l2r["min_lp"] / 5.0,
                s_r2l["sum_lp"] / 50.0,
                s_r2l["mean_lp"],
                s_r2l["min_lp"] / 5.0,
                torch.log1p(s_l2r["lengths"]) / 5.0,
            ],
            dim=-1,
        ).to(s_l2r["h_eos"].dtype)
        flat_feat = torch.cat([s_l2r["h_eos"], s_r2l["h_eos"], scalars], dim=-1)  # (N, 2*D + 7)

        G = len(group_sizes)
        Kmax = max(group_sizes)
        Fdim = flat_feat.shape[-1]
        grouped = flat_feat.new_zeros((G, Kmax, Fdim))
        pad_mask = torch.ones((G, Kmax), dtype=torch.bool, device=flat_feat.device)
        pos = 0
        for g_idx, k in enumerate(group_sizes):
            grouped[g_idx, :k] = flat_feat[pos : pos + k]
            pad_mask[g_idx, :k] = False
            pos += k

        logits = self.rerank_head(grouped, pad_mask)
        flat_stats = {
            "lm_l2r_sum": s_l2r["sum_lp"],
            "lm_l2r_mean": s_l2r["mean_lp"],
            "lm_l2r_min": s_l2r["min_lp"],
            "lm_r2l_sum": s_r2l["sum_lp"],
            "lm_r2l_mean": s_r2l["mean_lp"],
            "lm_r2l_min": s_r2l["min_lp"],
            "lengths": s_l2r["lengths"],
        }
        return logits, pad_mask, flat_stats

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def pack_l2r_r2l_batch(
    body_list: Sequence[Any],
    *,
    pad_id: int = 0,
    bos_l2r_id: int = 1,
    bos_r2l_id: int = 2,
    eos_id: int = 3,
    max_seq_len: int = 256,
) -> tuple[Tensor, Tensor]:
    """Fast vectorized packing of body token sequences (numpy arrays or lists) into `(l2r_ids, r2l_ids)`."""
    import numpy as np

    max_body = max_seq_len - 2
    n_rows = len(body_list)
    lens = [min(len(b), max_body) for b in body_list]
    T = max(lens, default=1) + 2
    l2r = np.full((n_rows, T), pad_id, dtype=np.int64)
    r2l = np.full((n_rows, T), pad_id, dtype=np.int64)
    l2r[:, 0] = bos_l2r_id
    r2l[:, 0] = bos_r2l_id
    for i, (b, n) in enumerate(zip(body_list, lens)):
        if n > 0:
            arr = b[:n]
            l2r[i, 1 : n + 1] = arr
            r2l[i, 1 : n + 1] = arr[::-1]
        l2r[i, n + 1] = eos_id
        r2l[i, n + 1] = eos_id
    return torch.from_numpy(l2r), torch.from_numpy(r2l)


def lm_input_body(cand: dict[str, Any], tok: Any = None, *, spelling: str = "canonical", max_seq_len: int = 256) -> list[int]:
    """Token ids the LM should score for one beam candidate (the single place that decides this for val fitting and test).

    The LM was trained on `encode_body(safe_standardize_v3(label))` only, so ``"canonical"`` scores the candidate's `std_v3` spelling.
    It falls back to the raw beam ids when `std_v3` is empty, contains OOV tokens or would be truncated by `pack_l2r_r2l_batch`.
    """
    raw = list(cand["body_ids"])
    if spelling == "raw":
        return raw
    if spelling != "canonical":
        raise ValueError(f"Unknown LM spelling {spelling!r} (expected 'canonical' or 'raw')")
    if tok is None:
        raise ValueError("spelling='canonical' needs a tokenizer")
    std = cand.get("std_v3")
    ids = tok.encode_body(std) if std else []
    return ids if ids and tok.unk_id not in ids and len(ids) <= max_seq_len - 2 else raw


def load_latex_prior_v4(ckpt_path: str | Any, device: torch.device) -> tuple[LatexPriorV4, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LatexPriorV4Config.from_dict(ckpt["config"])
    model = LatexPriorV4(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval(), ckpt
