"""InkTeX v3 Diff-Focused Discriminative Beam Verifier (`DiffBeamVerifierV3`).

Operates exclusively on cached `InkTeXV3Model.encode(..., modality_mode="auto")` memories
(`mem_bi`, `aux["stroke_mem"]`, `aux["vision_mem"]`) with ZERO encoder re-execution and ZERO
generative logprobs inside the Transformer (preventing autoregressive LM-prior shortcuts).

Design highlights (from locked-val post-B5c forensics):
  - Explicit 5-class diff-role tagging (`SHARED_CTX`, `DIFF_SUB`, `DIFF_INS`, `DIFF_DEL_NEIGHBOR`,
    `REPEATED_DIFF`) via exact Levenshtein backtrace across competing candidates.
  - Pre-fusion gated residual skips from raw `stroke_mem` and `vision_mem` into fused `mem_bi`.
  - Bidirectional intra-candidate self-attention (1D RoPE) for whole-equation x-height &
    repeated-symbol consistency, multimodal memory cross-attention, and cross-candidate
    diff-comparison attention (layers 2 & 4).
  - Dual-granularity diff-focused + global attention pooling with anchor-contrastive head and
    training-only per-diff-token auxiliary BCE supervision.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v3 import SwiGLU, _key_bias
from .tokenizer_v3 import LatexTokenizerV3, safe_standardize_v3


# Diff-role vocabulary (5 classes)
ROLE_SHARED = 0
ROLE_DIFF_SUB = 1
ROLE_DIFF_INS = 2
ROLE_DIFF_DEL_NEIGHBOR = 3
ROLE_REPEATED_DIFF = 4
NUM_DIFF_ROLES = 5


@dataclass(slots=True)
class DiffVerifierConfig:
    vocab_size: int = 443
    d_in: int = 512
    d_model: int = 384
    num_heads: int = 6
    ffn_dim: int = 1024
    num_layers: int = 4
    dropout: float = 0.15
    drop_path: float = 0.10
    max_seq_len: int = 256
    cross_cand_layers: tuple[int, ...] = (1, 3)
    modality_drop_prob: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cross_cand_layers"] = list(self.cross_cand_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffVerifierConfig":
        d = dict(data)
        if "cross_cand_layers" in d:
            d["cross_cand_layers"] = tuple(int(x) for x in d["cross_cand_layers"])
        return cls(**d)


# --------------------------------------------------------------------------- Alignment & Diff-Role Tagging


def levenshtein_distance(a: Sequence[int], b: Sequence[int]) -> int:
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = a[i - 1]
        curr = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _align_ops(src: Sequence[int], ref: Sequence[int]) -> list[tuple[str, int, int]]:
    """Exact minimum-edit alignment between `src` and `ref`.

    Returns ops `(op, i_src, j_ref)` in forward order where `op` in `{'eq', 'sub', 'ins', 'del'}`:
      - `'eq'` / `'sub'`: `src[i_src]` aligns to `ref[j_ref]`
      - `'ins'`: `src[i_src]` is extra (not in `ref`), `j_ref = -1`
      - `'del'`: `ref[j_ref]` is missing from `src`, `i_src = position in src where deletion occurs`
    """
    n, m = len(src), len(ref)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        si = src[i - 1]
        row = dp[i]
        prow = dp[i - 1]
        for j in range(1, m + 1):
            sub = prow[j - 1] + (0 if si == ref[j - 1] else 1)
            ins = prow[j] + 1
            dele = row[j - 1] + 1
            row[j] = sub if (sub <= ins and sub <= dele) else (ins if ins <= dele else dele)

    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if src[i - 1] == ref[j - 1] else 1):
            op = "eq" if src[i - 1] == ref[j - 1] else "sub"
            ops.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("ins", i - 1, -1))
            i -= 1
        else:
            ops.append(("del", i, j - 1))
            j -= 1
    ops.reverse()
    return ops


def compute_group_diff_roles(
    cand_token_ids: Sequence[Sequence[int]],
    anchor_idx: int = 0,
) -> list[list[int]]:
    """Assign 5-class diff roles symmetrically across all pairs in a `K`-candidate group.

    Fully permutation-equivariant: every pair `(a, b)` with `a < b` is aligned via exact
    Levenshtein backtrace so no candidate slot (such as `anchor_idx`) has asymmetric role
    statistics. (`anchor_idx` is kept in the signature for backwards API compatibility.)
    """
    _ = anchor_idx
    k_num = len(cand_token_ids)
    roles: list[list[int]] = [[ROLE_SHARED] * len(seq) for seq in cand_token_ids]
    if k_num <= 1:
        return roles

    prio = {ROLE_SHARED: 0, ROLE_DIFF_DEL_NEIGHBOR: 1, ROLE_DIFF_INS: 2, ROLE_DIFF_SUB: 3, ROLE_REPEATED_DIFF: 4}

    def _merge(arr: list[int], pos: int, new_role: int) -> None:
        if 0 <= pos < len(arr) and prio[new_role] > prio[arr[pos]]:
            arr[pos] = new_role

    for a in range(k_num):
        seq_a = cand_token_ids[a]
        n_a = len(seq_a)
        for b in range(a + 1, k_num):
            seq_b = cand_token_ids[b]
            n_b = len(seq_b)
            ops = _align_ops(seq_a, seq_b)
            sub_a: Counter[int] = Counter()
            sub_b: Counter[int] = Counter()
            sub_pos_a: list[int] = []
            sub_pos_b: list[int] = []
            for op, i_a, j_b in ops:
                if op == "sub":
                    _merge(roles[a], i_a, ROLE_DIFF_SUB)
                    _merge(roles[b], j_b, ROLE_DIFF_SUB)
                    sub_a[seq_a[i_a]] += 1
                    sub_b[seq_b[j_b]] += 1
                    sub_pos_a.append(i_a)
                    sub_pos_b.append(j_b)
                elif op == "ins":
                    _merge(roles[a], i_a, ROLE_DIFF_INS)
                    if n_b > 0:
                        # Neighbor in b flanking the insertion in a
                        pos_b = min(max(0, j_b if j_b >= 0 else 0), n_b - 1)
                        _merge(roles[b], pos_b, ROLE_DIFF_DEL_NEIGHBOR)
                elif op == "del":
                    _merge(roles[b], j_b, ROLE_DIFF_INS)
                    if n_a > 0:
                        if i_a < n_a:
                            _merge(roles[a], i_a, ROLE_DIFF_DEL_NEIGHBOR)
                        if i_a - 1 >= 0:
                            _merge(roles[a], i_a - 1, ROLE_DIFF_DEL_NEIGHBOR)
            for pos in sub_pos_a:
                if sub_a[seq_a[pos]] >= 2:
                    _merge(roles[a], pos, ROLE_REPEATED_DIFF)
            for pos in sub_pos_b:
                if sub_b[seq_b[pos]] >= 2:
                    _merge(roles[b], pos, ROLE_REPEATED_DIFF)

    return roles


def compute_token_match_targets(
    cand_token_ids: Sequence[int],
    gold_token_ids: Sequence[int],
) -> list[float]:
    """Return per-position binary target (`1.0` if aligned exact match to gold, else `0.0`)."""
    if not cand_token_ids:
        return []
    ops = _align_ops(cand_token_ids, gold_token_ids)
    out = [0.0] * len(cand_token_ids)
    for op, i_src, _ in ops:
        if op == "eq" and 0 <= i_src < len(cand_token_ids):
            out[i_src] = 1.0
    return out


# --------------------------------------------------------------------------- Targeted Hard-Negative Generator

_CASE_PAIRS: tuple[tuple[str, str], ...] = (
    ("c", "C"), ("x", "X"), ("p", "P"), ("s", "S"), ("v", "V"),
    ("w", "W"), ("k", "K"), ("r", "R"), ("z", "Z"), ("o", "O"), ("u", "U"),
)

_VISUAL_CONFUSIONS: dict[str, tuple[str, ...]] = {
    # Case
    **{a: (b,) for a, b in _CASE_PAIRS},
    **{b: (a,) for a, b in _CASE_PAIRS},
    # Latin <-> Greek
    "a": (r"\alpha", "d", "u"),
    r"\alpha": ("a", "d"),
    "v": ("V", r"\nu", "u", "r"),
    r"\nu": ("v", "u"),
    "p": ("P", r"\rho"),
    r"\rho": ("p", "P"),
    "x": ("X", r"\times", r"\chi"),
    r"\chi": ("x", "X"),
    r"\times": ("x", "X"),
    "r": ("R", r"\gamma", "v"),
    r"\gamma": ("r", "y"),
    "w": ("W", r"\omega"),
    r"\omega": ("w", "W"),
    "u": ("U", r"\mu", "v", "n"),
    r"\mu": ("u", "M"),
    "n": ("m", r"\eta", "h", "u"),
    "m": ("n",),
    "b": ("h", "6", r"\sigma"),
    "h": ("b", "n"),
    "i": ("j", "1", "l"),
    "j": ("i",),
    "l": ("1", "|", "i"),
    "|": ("1", "l"),
    # Digit <-> letter/symbol
    "2": ("z", "Z"),
    "z": ("Z", "2", "t"),
    "Z": ("z", "2"),
    "9": ("q", "g"),
    "q": ("9", "g"),
    "g": ("9", "q"),
    "0": ("o", "O"),
    "o": ("O", "0"),
    "O": ("o", "0"),
    "1": ("i", "l", "|", "'"),
    "5": ("s", "S"),
    "6": (r"\sigma", "b"),
    r"\sigma": ("6", r"\theta", "b"),
    r"\theta": (r"\sigma", "0"),
    "k": ("K", r"\kappa"),
    r"\kappa": ("k", "K"),
    r"\cdot": (".",),
    ".": (r"\cdot", ","),
    ",": (".",),
    r"\bar": (r"\tilde", r"\hat"),
    r"\overline": (r"\tilde", r"\widehat"),
}

_NAMED_OP_SPELLING: dict[str, list[str]] = {
    r"\log": ["l", "o", "g"],
    r"\sin": ["s", "i", "n"],
    r"\cos": ["c", "o", "s"],
    r"\tan": ["t", "a", "n"],
    r"\ln": ["l", "n"],
    r"\lim": ["l", "i", "m"],
    r"\exp": ["e", "x", "p"],
    r"\max": ["m", "a", "x"],
    r"\min": ["m", "i", "n"],
    r"\det": ["d", "e", "t"],
}


def generate_targeted_negatives(
    gold_ids: Sequence[int],
    tokenizer: LatexTokenizerV3,
    rng: random.Random,
    *,
    num_negatives: int = 2,
    exclude_canonical: set[str] | None = None,
) -> list[list[int]]:
    """Synthesize plausible visual/structural hard negatives targeting residual post-B5c errors."""
    toks = [tokenizer.tokens[i] for i in gold_ids if 0 <= i < len(tokenizer.tokens)]
    if not toks:
        return []
    seen: set[str] = set(exclude_canonical or ())
    gold_canon = safe_standardize_v3(tokenizer.decode(gold_ids))
    seen.add(gold_canon)
    token_to_id = tokenizer.token_to_id

    proposals: list[list[str]] = []

    # 1. Named operator -> spelled letters (targets CROHME 10.8% named-op errors)
    op_positions = [i for i, t in enumerate(toks) if t in _NAMED_OP_SPELLING]
    if op_positions:
        pos = rng.choice(op_positions)
        spelled = _NAMED_OP_SPELLING[toks[pos]]
        if all(c in token_to_id for c in spelled):
            proposals.append(toks[:pos] + spelled + toks[pos + 1 :])

    # 2. All-occurrence consistent case/visual swap (targets 13-21% repeated_same_sub)
    tok_counts = Counter(toks)
    rep_cands = [t for t, c in tok_counts.items() if c >= 2 and t in _VISUAL_CONFUSIONS]
    if rep_cands:
        src_t = rng.choice(rep_cands)
        dst_opts = [d for d in _VISUAL_CONFUSIONS[src_t] if d in token_to_id]
        if dst_opts:
            dst_t = rng.choice(dst_opts)
            proposals.append([dst_t if t == src_t else t for t in toks])

    # 3. Single-position visual / case / Latin-Greek / digit swap
    sub_positions = [i for i, t in enumerate(toks) if t in _VISUAL_CONFUSIONS]
    rng.shuffle(sub_positions)
    for pos in sub_positions[:4]:
        dst_opts = [d for d in _VISUAL_CONFUSIONS[toks[pos]] if d in token_to_id]
        if dst_opts:
            dst_t = rng.choice(dst_opts)
            mut = list(toks)
            mut[pos] = dst_t
            proposals.append(mut)

    # 4. Brace / sub-sup / radical scope shift (e.g., `^{a+b}` -> `^{a}+b`, `_{ab}` -> `_{a}b`)
    scope_indices = [i for i, t in enumerate(toks) if t in ("^", "_", r"\sqrt") and i + 1 < len(toks) and toks[i + 1] == "{"]
    if scope_indices:
        idx = rng.choice(scope_indices)
        depth = 0
        end = -1
        for j in range(idx + 1, len(toks)):
            if toks[j] == "{":
                depth += 1
            elif toks[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end > idx + 3:
            # Move closing brace 1 token earlier (shorten scope)
            inner = toks[idx + 2 : end]
            if "{" not in inner and "}" not in inner:
                proposals.append(toks[: idx + 2] + inner[:-1] + ["}"] + [inner[-1]] + toks[end + 1 :])
        elif end != -1 and end + 1 < len(toks) and toks[end + 1] not in ("{", "}", "^", "_", "=", ",", ")"):
            # Move closing brace 1 token later (extend scope)
            proposals.append(toks[:end] + [toks[end + 1], "}"] + toks[end + 2 :])

    rng.shuffle(proposals)
    results: list[list[int]] = []
    for prop in proposals:
        if len(prop) > 250:
            continue
        ids = [token_to_id[t] for t in prop if t in token_to_id]
        if len(ids) != len(prop) or not ids:
            continue
        canon = safe_standardize_v3(tokenizer.decode(ids))
        if canon in seen:
            continue
        seen.add(canon)
        results.append(ids)
        if len(results) >= num_negatives:
            break
    return results


# --------------------------------------------------------------------------- Neural Modules (RoPE + Blocks)


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D rotary positional embeddings to `[N, H, L, Dh]` queries and keys."""
    _, _, seq_len, head_dim = q.shape
    half = head_dim // 2
    device = q.device
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, Dh/2]
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * (mask / keep)


class DiffVerifierBlock(nn.Module):
    """Bidirectional self-attn (RoPE) + cached multimodal cross-attn + optional cross-candidate diff-attn + SwiGLU."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float, drop_path: float, cross_cand: bool):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_drop = dropout
        self.cross_cand = cross_cand

        # Sub-layer A: Bidirectional intra-candidate self-attention (1D RoPE)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, d_model * 3)
        self.self_out = nn.Linear(d_model, d_model)

        # Sub-layer B: Multimodal memory cross-attention (pre-projected KV)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, d_model * 2)
        self.cross_out = nn.Linear(d_model, d_model)

        # Sub-layer C (layers 2 & 4): Cross-candidate diff-comparison attention across K axis
        if cross_cand:
            self.cc_norm = nn.LayerNorm(d_model)
            self.cc_qkv = nn.Linear(d_model, d_model * 3)
            self.cc_out = nn.Linear(d_model, d_model)
            self.cc_gate = nn.Parameter(torch.zeros(1))  # zero-init residual for stable training

        # Sub-layer D: SwiGLU FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim, dropout)

        self.drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def project_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, mem_len, _ = memory.shape
        kv = self.cross_kv(memory).reshape(bsz, mem_len, 2, self.num_heads, self.head_dim)
        return kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,               # [B*K, L, D]
        self_bias: torch.Tensor,       # [B*K, 1, 1, L]
        mem_k: torch.Tensor,           # [B*K, H, M, Dh]
        mem_v: torch.Tensor,           # [B*K, H, M, Dh]
        mem_bias: torch.Tensor,        # [B*K, 1, 1, M]
        *,
        bsz: int,
        k_num: int,
        diff_pool_mask: torch.Tensor,  # [B*K, L] bool (True = diff token, fallback to valid tokens)
        cand_mask: torch.Tensor,       # [B, K] bool (True = padded candidate)
    ) -> torch.Tensor:
        bk, seq, d = x.shape
        p = self.attn_drop if self.training else 0.0

        # A. Bidirectional self-attention with 1D RoPE
        qkv = self.self_qkv(self.norm1(x)).reshape(bk, seq, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        q, k = _apply_rope_1d(q, k)
        sa = F.scaled_dot_product_attention(q, k, v, attn_mask=self_bias.to(q.dtype), dropout_p=p)
        x = x + self.drop_path(self.drop(self.self_out(sa.transpose(1, 2).reshape(bk, seq, d))))

        # B. Multimodal memory cross-attention
        cq = self.cross_q(self.norm2(x)).reshape(bk, seq, self.num_heads, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(cq, mem_k, mem_v, attn_mask=mem_bias.to(cq.dtype), dropout_p=p)
        x = x + self.drop_path(self.drop(self.cross_out(ca.transpose(1, 2).reshape(bk, seq, d))))

        # C. Cross-candidate diff-comparison attention across the K candidates
        if self.cross_cand and k_num > 1:
            w = diff_pool_mask.to(x.dtype).unsqueeze(-1)  # [B*K, L, 1]
            denom = w.sum(dim=1).clamp_min(1.0)
            cand_vec = (x * w).sum(dim=1) / denom         # [B*K, D]
            cand_vec = cand_vec.reshape(bsz, k_num, d)
            cc_qkv = self.cc_qkv(self.cc_norm(cand_vec)).reshape(bsz, k_num, 3, self.num_heads, self.head_dim)
            cc_q, cc_k, cc_v = (cc_qkv[:, :, i].transpose(1, 2) for i in range(3))
            cc_bias = _key_bias(cand_mask, bsz, k_num, cc_q.dtype, x.device)
            cc_attn = F.scaled_dot_product_attention(cc_q, cc_k, cc_v, attn_mask=cc_bias, dropout_p=p)
            cc_delta = self.drop(self.cc_out(cc_attn.transpose(1, 2).reshape(bsz * k_num, 1, d)))
            # Inject cross-candidate signal with full strength on diff tokens and 0.25x on shared context
            tok_scale = torch.where(diff_pool_mask, torch.ones_like(w.squeeze(-1)), torch.full_like(w.squeeze(-1), 0.25))
            x = x + self.drop_path(torch.tanh(self.cc_gate) * cc_delta * tok_scale.unsqueeze(-1))

        # D. SwiGLU FFN
        x = x + self.drop_path(self.drop(self.ffn(self.norm3(x))))
        return x


class AttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Pool `x` `[N, L, D]` over positions where `valid_mask` `[N, L]` is True."""
        scores = self.proj(x).squeeze(-1).float()
        has_any = valid_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_any, valid_mask, torch.ones_like(valid_mask))
        scores = scores.masked_fill(~safe_mask, -1e9)
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        pooled = torch.bmm(attn.unsqueeze(1), x).squeeze(1)
        return pooled * has_any.to(x.dtype)


class DiffBeamVerifierV3(nn.Module):
    """~11.9M-parameter diff-focused discriminative verifier over frozen InkTeX v3 encoder memories."""

    def __init__(self, cfg: DiffVerifierConfig, frozen_decoder_emb: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        d_in, d = cfg.d_in, cfg.d_model

        # 1. Pre-fusion + fused memory adapter (computed ONCE per equation)
        self.bi_proj = nn.Linear(d_in, d)
        self.bi_norm = nn.LayerNorm(d)
        self.st_proj = nn.Linear(d_in, d)
        self.st_norm = nn.LayerNorm(d)
        self.vi_proj = nn.Linear(d_in, d)
        self.vi_norm = nn.LayerNorm(d)
        self.g_stroke = nn.Parameter(torch.zeros(1))
        self.g_vision = nn.Parameter(torch.zeros(1))
        self.mod_stroke_emb = nn.Parameter(torch.zeros(1, 1, d))
        self.mod_vision_emb = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.mod_stroke_emb, std=0.02)
        nn.init.normal_(self.mod_vision_emb, std=0.02)

        # 2. Candidate token + diff-role input encoder (zero generative logprobs!)
        self.register_buffer(
            "base_token_emb",
            frozen_decoder_emb.detach().clone().float() if frozen_decoder_emb is not None
            else torch.zeros(cfg.vocab_size, d_in, dtype=torch.float32),
            persistent=True,
        )
        self.emb_proj = nn.Linear(d_in, d)
        self.delta_token_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.zeros_(self.delta_token_emb.weight)
        self.diff_role_emb = nn.Embedding(NUM_DIFF_ROLES, d)
        nn.init.normal_(self.diff_role_emb.weight, std=0.02)
        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)

        # 3. 4x DiffVerifierBlock
        dp_rates = [cfg.drop_path * i / max(1, cfg.num_layers - 1) for i in range(cfg.num_layers)]
        self.blocks = nn.ModuleList([
            DiffVerifierBlock(
                d_model=d,
                num_heads=cfg.num_heads,
                ffn_dim=cfg.ffn_dim,
                dropout=cfg.dropout,
                drop_path=dp_rates[i],
                cross_cand=(i in cfg.cross_cand_layers),
            )
            for i in range(cfg.num_layers)
        ])
        self.final_norm = nn.LayerNorm(d)

        # 4. Dual-granularity diff-focused + global scoring head + auxiliary per-diff-token head
        self.diff_pool = AttentionPool(d)
        self.glob_pool = AttentionPool(d)
        self.score_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        self.aux_tok_head = nn.Linear(d, 1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def adapt_memory(
        self,
        mem_bi: torch.Tensor,            # [B, N_s + N_v, 512]
        mask_bi: torch.Tensor,           # [B, N_s + N_v] bool (True = padded)
        stroke_mem: torch.Tensor | None, # [B, N_s, 512]
        vision_mem: torch.Tensor | None, # [B, N_v, 512]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project fused + pre-fusion skip memories once per equation into `[B, M, d_model]`."""
        bsz, total_m, _ = mem_bi.shape
        device = mem_bi.device
        n_s = stroke_mem.shape[1] if stroke_mem is not None else 0
        n_v = vision_mem.shape[1] if vision_mem is not None else 0
        eff_mask = mask_bi.clone()

        parts: list[torch.Tensor] = []
        if n_s > 0:
            s_fused = mem_bi[:, :n_s, :]
            s_out = self.bi_norm(self.bi_proj(s_fused)) + torch.tanh(self.g_stroke) * self.st_norm(self.st_proj(stroke_mem))
            s_out = s_out + self.mod_stroke_emb.to(s_out.dtype)
            parts.append(s_out)
        if n_v > 0:
            v_fused = mem_bi[:, n_s : n_s + n_v, :]
            v_out = self.bi_norm(self.bi_proj(v_fused)) + torch.tanh(self.g_vision) * self.vi_norm(self.vi_proj(vision_mem))
            v_out = v_out + self.mod_vision_emb.to(v_out.dtype)
            parts.append(v_out)
        if not parts:
            mem = self.bi_norm(self.bi_proj(mem_bi))
        else:
            mem = torch.cat(parts, dim=1)

        # Training-only candidate-modality dropout (never drops both sides!)
        if self.training and self.cfg.modality_drop_prob > 0.0 and n_s > 0 and n_v > 0:
            has_s = (~eff_mask[:, :n_s]).any(dim=1)
            has_v = (~eff_mask[:, n_s : n_s + n_v]).any(dim=1)
            both = has_s & has_v
            if bool(both.any()):
                drop_draw = torch.rand(bsz, device=device) < self.cfg.modality_drop_prob
                drop_which = torch.rand(bsz, device=device) < 0.5  # True -> drop stroke, False -> drop vision
                drop_s = both & drop_draw & drop_which
                drop_v = both & drop_draw & (~drop_which)
                if bool(drop_s.any()):
                    eff_mask[drop_s, :n_s] = True
                if bool(drop_v.any()):
                    eff_mask[drop_v, n_s : n_s + n_v] = True

        mem = mem.masked_fill(eff_mask.unsqueeze(-1), 0.0)
        return mem, eff_mask

    def forward(
        self,
        *,
        mem_bi: torch.Tensor,              # [B, M, 512]
        mask_bi: torch.Tensor,             # [B, M] bool (True = padded)
        stroke_mem: torch.Tensor | None,   # [B, N_s, 512]
        vision_mem: torch.Tensor | None,   # [B, N_v, 512]
        cand_ids: torch.Tensor,            # [B, K, L] long (0 = PAD)
        cand_pad_mask: torch.Tensor,       # [B, K, L] bool (True = padded token)
        diff_roles: torch.Tensor,          # [B, K, L] long in [0..4]
        cand_mask: torch.Tensor,           # [B, K] bool (True = padded candidate slot)
        anchor_idx: torch.Tensor,          # [B] long
    ) -> dict[str, torch.Tensor]:
        bsz, k_num, seq_len = cand_ids.shape
        device = cand_ids.device

        # 1. Adapt and pre-project memory ONCE per equation, then broadcast across K
        mem, eff_mask = self.adapt_memory(mem_bi, mask_bi, stroke_mem, vision_mem)
        mem_len = mem.shape[1]
        mem_bias_b = _key_bias(eff_mask, bsz, mem_len, mem.dtype, device)
        mem_bias_bk = mem_bias_b.repeat_interleave(k_num, dim=0)

        # 2. Embed candidate token IDs + explicit diff roles
        flat_ids = cand_ids.reshape(bsz * k_num, seq_len)
        flat_roles = diff_roles.reshape(bsz * k_num, seq_len)
        flat_pad = cand_pad_mask.reshape(bsz * k_num, seq_len)
        # Ensure padded candidate slots have at least one unmasked token to avoid NaN softmax
        all_pad_row = flat_pad.all(dim=1)
        safe_pad = flat_pad.clone()
        if bool(all_pad_row.any()):
            safe_pad[all_pad_row, 0] = False

        base_e = F.embedding(flat_ids, self.base_token_emb.to(mem.dtype))
        x = self.emb_proj(base_e) + self.delta_token_emb(flat_ids) + self.diff_role_emb(flat_roles)
        x = self.in_drop(self.in_norm(x))

        self_bias = _key_bias(safe_pad, bsz * k_num, seq_len, x.dtype, device)

        # Diff mask for cross-candidate comparison & diff pooling (fallback to all valid tokens if no diffs)
        valid_tok = ~flat_pad
        is_diff = valid_tok & (flat_roles != ROLE_SHARED)
        has_diff = is_diff.any(dim=1, keepdim=True)
        diff_pool_mask = torch.where(has_diff, is_diff, valid_tok)

        # 3. 4x DiffVerifierBlock
        for block in self.blocks:
            mk_b, mv_b = block.project_memory(mem)
            mk_bk = mk_b.repeat_interleave(k_num, dim=0)
            mv_bk = mv_b.repeat_interleave(k_num, dim=0)
            x = block(
                x,
                self_bias,
                mk_bk,
                mv_bk,
                mem_bias_bk,
                bsz=bsz,
                k_num=k_num,
                diff_pool_mask=diff_pool_mask,
                cand_mask=cand_mask,
            )

        x = self.final_norm(x)

        # 4. Dual-granularity pooling & permutation-equivariant group-mean contrast
        h_diff = self.diff_pool(x, diff_pool_mask).reshape(bsz, k_num, -1)
        h_glob = self.glob_pool(x, valid_tok).reshape(bsz, k_num, -1)

        valid_c = (~cand_mask).to(h_diff.dtype).unsqueeze(-1)  # [B, K, 1]
        c_denom = valid_c.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_diff_mean = (h_diff * valid_c).sum(dim=1, keepdim=True) / c_denom
        feat = torch.cat([h_diff, h_diff - h_diff_mean, h_glob], dim=-1)
        scores = self.score_head(feat).squeeze(-1)  # [B, K]
        scores = scores.masked_fill(cand_mask, -1e9)

        aux_tok_logits = self.aux_tok_head(x).squeeze(-1).reshape(bsz, k_num, seq_len)
        return {
            "scores": scores,
            "aux_tok_logits": aux_tok_logits,
        }


def compute_verifier_loss(
    scores: torch.Tensor,              # [B, K]
    aux_tok_logits: torch.Tensor,      # [B, K, L]
    *,
    gold_idx: torch.Tensor,            # [B] long
    cand_mask: torch.Tensor,           # [B, K] bool (True = padded)
    cand_eds: torch.Tensor,            # [B, K] float (edit distance to gold; 0 for gold)
    diff_roles: torch.Tensor,          # [B, K, L] long
    cand_pad_mask: torch.Tensor,       # [B, K, L] bool (True = padded)
    tok_match_targets: torch.Tensor,   # [B, K, L] float in {0, 1}
    margin_scale: float = 0.25,
    focal_gamma: float = 1.5,
    bt_weight: float = 0.5,
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Listwise margin-InfoNCE + Focal Bradley-Terry + Auxiliary Diff-Token BCE."""
    bsz, k_num = scores.shape
    scores_f = scores.float()

    # 1. Listwise InfoNCE with edit-distance-aware soft margin on negatives
    # Margin pushes negative logits UP during training so gold must beat them by m_k
    margin = margin_scale * cand_eds.float().clamp(max=3.0)
    is_gold = F.one_hot(gold_idx, num_classes=k_num).bool()
    logits_m = scores_f + torch.where(is_gold | cand_mask, torch.zeros_like(margin), margin)
    logits_m = logits_m.masked_fill(cand_mask, -1e9)
    loss_ce = F.cross_entropy(logits_m, gold_idx)

    # 2. Focal Pairwise Bradley-Terry between gold and each valid negative
    s_gold = scores_f.gather(1, gold_idx.unsqueeze(1))  # [B, 1]
    neg_valid = (~cand_mask) & (~is_gold)
    diff = s_gold - scores_f  # [B, K]
    p_win = torch.sigmoid(diff)
    bt_per = ((1.0 - p_win).clamp_min(1e-6) ** focal_gamma) * F.softplus(-diff)
    neg_cnt = neg_valid.float().sum().clamp_min(1.0)
    loss_bt = (bt_per * neg_valid.float()).sum() / neg_cnt

    # 3. Auxiliary Diff-Token BCE strictly on non-shared, non-padded tokens of valid candidates
    valid_cand_tok = (~cand_mask.unsqueeze(-1)) & (~cand_pad_mask) & (diff_roles != ROLE_SHARED)
    if bool(valid_cand_tok.any()):
        loss_aux = F.binary_cross_entropy_with_logits(
            aux_tok_logits.float()[valid_cand_tok],
            tok_match_targets.float()[valid_cand_tok],
        )
    else:
        loss_aux = scores_f.new_tensor(0.0)

    total = loss_ce + bt_weight * loss_bt + aux_weight * loss_aux

    with torch.no_grad():
        pred = scores_f.masked_fill(cand_mask, -1e9).argmax(dim=-1)
        acc = (pred == gold_idx).float().mean().item()

    metrics = {
        "loss": float(total.item()),
        "loss_ce": float(loss_ce.item()),
        "loss_bt": float(loss_bt.item()),
        "loss_aux": float(loss_aux.item()),
        "group_acc": float(acc),
    }
    return total, metrics
