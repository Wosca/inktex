"""Resumable overnight synthetic human-like math handwriting generator for RTX 4070 Ti.

Combines stratified real UniMER labels with procedurally composed STEM formulas. Each
equation shares a writer style across its cells and keeps geometry- and recognition-verified
cells while retrying failures. Writes resumable stroke-latex-v1 JSONL shards and contact sheets.
"""
from __future__ import annotations

import argparse
from collections import Counter
import inspect
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.composer import (  # noqa: E402
    DEFAULT_UNIMER_JSONL,
    StructuredPrompt,
    assemble_structured_strokes,
    load_stratified_unimer_pools,
    passes_geometry_gate,
    sample_programmatic_structured_prompt,
    smooth_strokes_catmull_rom,
    synthesize_realistic_times,
)
from inkforge.model import InkForgeConfig, InkForgeModel  # noqa: E402
from inkforge.render import render_contact_sheet  # noqa: E402
from inkforge.star_dpo import (  # noqa: E402
    DEFAULT_INKTEX_V2_CKPT,
    _canonicalize_judge_latex,
    normalize_cell_for_inkforge,
)
from inkforge.tokenizer import InkForgeTokenizer, tokenize_inkforge  # noqa: E402
from inkforge.verify_openrouter import _normalize_otherwise  # noqa: E402
from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v2.eval_v2 import (  # noqa: E402
    _featurize_eval_batch,
    _prepare_row_vision,
    _safe_std_v2,
    decode_beam_cached,
    load_v2_checkpoint,
)
from v2.vision_raster import WIDTH_BUCKETS_V2, select_width_bucket  # noqa: E402


_TIER2_ORACLE_TOKENS = frozenset({
    r"\kappa", r"\chi", r"\nu", r"\vartheta", r"\gamma", r"\omega", r"\rho",
    r"\Psi", r"\xi", r"\zeta", r"\eta", r"\varphi", r"\Phi", r"\Omega",
})
_TIER1_FORBIDDEN_TOKENS = frozenset({
    r"\sqrt", r"\frac", r"\binom", r"\sum", r"\prod", r"\int", r"\lim",
    "^", "_", r"\text", r"\vec", r"\hat", r"\tilde",
    r"\sin", r"\cos", r"\tan", r"\sinh", r"\cosh", r"\Pr",
    r"\alpha", r"\beta", r"\theta", r"\lambda", r"\mu", r"\phi", r"\tau",
    r"\Lambda", r"\Gamma", r"\Delta", r"\Sigma", r"\Pi", r"\pi", r"\infty",
    r"\partial", r"\nabla", r"\forall", r"\exists", r"\mathbb",
}) | _TIER2_ORACLE_TOKENS
_TIER1_AMBIGUOUS_SINGLE = frozenset({"z", "q", "u", "s", "l", "o", "O", "2", "9", "Z", "S", "I"})
_TIER1_SIMPLE_RE = re.compile(r"^[A-Za-z0-9=+\-.,() ]+$")


_TIER1_ULTRA_EASY = frozenset({
    "0", "1", "3", "4", "5", "6", "7", "8",
    "+", "-", "=", "x", "y", "a", "b", "c", "n", "k", "m",
    "A", "B", "C", "F", "G", "H", "M", "P", "R",
})
_TIER1_CLEAN_INT_RE = re.compile(r"^-?[0-9]{1,3}$")


def classify_cell_tier(latex: str) -> str:
    """Classify an atomic cell into `tier1` (ultra-easy spot-check), `tier2` (stroke judge), or `tier2_oracle` (beam-5 rescue)."""
    s = latex.strip()
    if not s:
        return "tier2"
    toks = tokenize_inkforge(s)
    if any(t in _TIER2_ORACLE_TOKENS for t in toks):
        return "tier2_oracle"
    if s in _TIER1_ULTRA_EASY or (bool(_TIER1_CLEAN_INT_RE.match(s)) and s not in ("2", "9")):
        return "tier1"
    return "tier2"


_SINGLE_CHAR_AMBIG_MAP = {
    "C": "c", "K": "k", "O": "o", "P": "p", "S": "s",
    "V": "v", "W": "w", "X": "x", "Y": "y", "Z": "z",
    r"\Pi": r"\pi",
}


def _is_dangling_prefix_cell(latex: str) -> bool:
    """Short operator-bounded chunk cells like `f(x) =`, `1 +`, `-b \\pm`, `= f(x)`, or `+ 2xy`."""
    s = latex.strip()
    return len(tokenize_inkforge(s)) <= 12 and (
        s.endswith(("=", "+", "-", r"\pm", r"\mp")) or s.startswith(("=", "+", "-", r"\pm", r"\mp"))
    )


def _prefix_tokens_match(target_latex: str, pred_latex: str) -> bool:
    """Verify operator-bounded split chunks (catches `0 =` vs `r =`, allows leading/trailing op quirks)."""
    t_toks = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(target_latex)))
    p_toks = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(pred_latex)))
    if not t_toks or not p_toks:
        return False
    if p_toks == t_toks:
        return True
    ops = ("=", "+", "-", r"\pm", r"\mp")
    t_core = list(t_toks)
    p_core = list(p_toks)
    if t_core and t_core[-1] in ops:
        t_core = t_core[:-1]
    if p_core and p_core[-1] in ops:
        p_core = p_core[:-1]
    if t_core and t_core[0] in ops:
        t_core = t_core[1:]
    if p_core and p_core[0] in ops:
        p_core = p_core[1:]
    return bool(t_core) and p_core == t_core


def _single_token_case_match(target_latex: str, pred_latex: str) -> bool:
    """Isolated 1-glyph cells (`c`, `x`, `\\pi`) lack x-height context vs `C`, `X`, `\\Pi`."""
    t_toks = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(target_latex)))
    p_toks = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(pred_latex)))
    if len(t_toks) != 1 or len(p_toks) != 1:
        return False
    return _SINGLE_CHAR_AMBIG_MAP.get(t_toks[0], t_toks[0]) == _SINGLE_CHAR_AMBIG_MAP.get(p_toks[0], p_toks[0])


def _otherwise_match(target_latex: str, pred_latex: str) -> bool:
    word = r"\text{otherwise}"
    return _normalize_otherwise(target_latex.strip()) == word == _normalize_otherwise(pred_latex.strip())


def _decode_with_token_confidence(
    decoder: torch.nn.Module, memory: torch.Tensor, mask: torch.Tensor | None, tokenizer: Any,
) -> tuple[list[list[int]], list[float]]:
    # Capture the cached decoder's actual greedy distributions without a second decode.
    chosen_probabilities: list[torch.Tensor] = []

    def capture_probability(_module: Any, _args: Any, output: torch.Tensor) -> None:
        logits = output[:, -1].float()
        max_logit = logits.amax(dim=-1)
        chosen_probabilities.append((max_logit - logits.logsumexp(dim=-1)).exp())

    hook = decoder.output.register_forward_hook(capture_probability)
    try:
        ids = decoder.decode_greedy_cached(
            memory, mask, bos_id=tokenizer.bos_l2r_id, eos_id=tokenizer.eos_id,
            pad_id=tokenizer.pad_id, max_tokens=96,
        )
    finally:
        hook.remove()
    if not chosen_probabilities:
        return ids.cpu().tolist(), [0.0] * ids.shape[0]
    probs = torch.stack(chosen_probabilities, dim=1)
    content = torch.ones_like(ids, dtype=torch.bool)
    for special in (tokenizer.pad_id, tokenizer.bos_l2r_id, tokenizer.bos_r2l_id,
                    tokenizer.eos_id, tokenizer.unk_id):
        content &= ids.ne(special)
    minimums = probs.masked_fill(~content, 1.0).amin(dim=1)
    minimums = minimums.masked_fill(~content.any(dim=1), 0.0)
    return ids.cpu().tolist(), minimums.cpu().tolist()


@torch.inference_mode()
def judge_rollouts_with_confidence(
    judge_model: torch.nn.Module,
    judge_tok: Any,
    rollout_rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 32,
    stroke_only: bool = False,
    oracle_indices: set[int] | None = None,
    oracle_beam_size: int = 5,
) -> list[tuple[bool, str, str, float]]:
    """Run local InkTeX v2 judge (bimodal or ~8.7x faster stroke-only) with optional beam-5 Oracle@5 rescue."""
    judge_model.eval()
    verdicts = [(False, "", "raster_fail", 0.0)] * len(rollout_rows)
    buckets: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    rng = np.random.default_rng(12345)
    for idx, row in enumerate(rollout_rows):
        if not row["finished"]:
            verdicts[idx] = (False, "", "hit_cap", 0.0)
            continue
        if not passes_geometry_gate(row["latex"], row["strokes"], is_atomic_cell=True):
            verdicts[idx] = (False, "", "geom_fail", 0.0)
            continue
        strokes = smooth_strokes_catmull_rom(row["strokes"], subdivisions=2)
        features: dict[str, Any] = {
            "id": f"r{idx}",
            "strokes": strokes,
            "times": synthesize_realistic_times(strokes, rng),
            "target": row["latex"],
        }
        if stroke_only:
            # Bucket coarsely by stroke count so GPU padding stays tiny with zero CPU PIL rasterization
            bucket = min(6, len(strokes) // 8)
            buckets.setdefault(bucket, []).append((idx, features))
        else:
            try:
                img, width = _prepare_row_vision(features)
            except (ValueError, RuntimeError, OSError):
                continue
            features["_cached_image"], features["_cached_width"] = img, width
            bucket = select_width_bucket(width, WIDTH_BUCKETS_V2)
            buckets.setdefault(bucket, []).append((idx, features))

    eff_batch = max(batch_size, 128) if stroke_only else batch_size
    oracle_retry: list[tuple[int, dict[str, Any]]] = []
    for bucket in sorted(buckets):
        rows = buckets[bucket]
        for start in range(0, len(rows), eff_batch):
            batch_rows = rows[start : start + eff_batch]
            batch = _featurize_eval_batch(
                [row for _, row in batch_rows],
                use_vision=not stroke_only,
                use_strokes=True,
                pad_id=judge_tok.pad_id,
            )
            keys = ("chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
            if not stroke_only:
                keys = ("images", "image_widths", *keys)
            inputs = {key: batch[key].to(device, non_blocking=True) for key in keys}
            mode = "stroke" if stroke_only else "auto"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mem, mem_mask, _ = judge_model.encode(**inputs, modality_mode=mode)
                predictions, confidences = _decode_with_token_confidence(judge_model.decoder, mem, mem_mask, judge_tok)
            for (idx, row), ids, min_prob in zip(batch_rows, predictions, confidences):
                pred = judge_tok.decode(ids)
                if judge_tok.eos_id not in ids:
                    verdicts[idx] = (False, pred, "decode_cap", min_prob)
                    continue
                target_tokens = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(row["target"])))
                pred_tokens = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(pred)))
                matches = bool(target_tokens) and pred_tokens == target_tokens
                verdicts[idx] = (matches, pred, "ok" if matches else "wrong_latex", min_prob)
                if not matches and oracle_indices and idx in oracle_indices and oracle_beam_size > 1:
                    oracle_retry.append((idx, row))

    # Beam-5 Oracle@5 rescue ONLY on failed rare-Greek / confusion-pair cells
    if oracle_retry and oracle_beam_size > 1:
        beam_bs = 32
        for start in range(0, len(oracle_retry), beam_bs):
            sub = oracle_retry[start : start + beam_bs]
            batch = _featurize_eval_batch(
                [row for _, row in sub],
                use_vision=not stroke_only,
                use_strokes=True,
                pad_id=judge_tok.pad_id,
            )
            keys = ("chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
            if not stroke_only:
                keys = ("images", "image_widths", *keys)
            inputs = {key: batch[key].to(device, non_blocking=True) for key in keys}
            mode = "stroke" if stroke_only else "auto"
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mem, mem_mask, _ = judge_model.encode(**inputs, modality_mode=mode)
                beam_out = decode_beam_cached(
                    judge_model.decoder,
                    mem,
                    mem_mask,
                    beam_size=oracle_beam_size,
                    max_tokens=64,
                    bos_l2r_id=judge_tok.bos_l2r_id,
                    bos_r2l_id=judge_tok.bos_r2l_id,
                    eos_id=judge_tok.eos_id,
                    pad_id=judge_tok.pad_id,
                )
            for (idx, row), hyps in zip(sub, beam_out["beam_tokens"]):
                target_tokens = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(row["target"])))
                if not target_tokens:
                    continue
                for hyp_ids in hyps:
                    hyp_tex = judge_tok.decode(hyp_ids)
                    hyp_tokens = tokenize_latex(_safe_std_v2(_canonicalize_judge_latex(hyp_tex)))
                    if hyp_tokens == target_tokens:
                        verdicts[idx] = (True, hyp_tex, "oracle_ok", 1.0)
                        break
    return verdicts


@torch.inference_mode()
def generate_verified_cells(
    model: InkForgeModel,
    tokenizer: InkForgeTokenizer,
    flat_cells: list[str],
    cell_zs_np: np.ndarray,
    cell_temps_np: np.ndarray,
    device: torch.device,
    *,
    cfg_scale: float = 1.5,
    max_chunk_seqs: int = 64,
    judge_model: torch.nn.Module | None = None,
    judge_tok: Any | None = None,
    judge_batch_size: int = 32,
    max_retries: int = 3,
    cell_owner: Sequence[int] | None = None,
    min_judge_prob: float = 0.60,
    tiered_judge: bool = False,
    tier1_spot_check: float = 0.08,
    stroke_only_judge: bool = False,
    oracle_beam_size: int = 5,
    stats_out: dict[str, int] | None = None,
    rng: np.random.Generator | None = None,
    step_cap: int | None = None,
    raw_traces_out: dict[int, dict[str, Any]] | None = None,
) -> tuple[list[list[np.ndarray]], list[bool]]:
    """Generate flattened cells in length-bucketed OOM-safe chunks with InkTeX v2 verification + selective retry!

    Length-sorting pending cells before chunking cuts KV-cache padding waste 3-5x on RTX 4070 Ti.
    When `tiered_judge=True`, proven Tier-1 easy cells pass 100% free geometry/EOS gates with
    hit-and-miss InkTeX spot-checking (`tier1_spot_check`), while Tier-2/Oracle cells are verified
    with fast stroke-only InkTeX + Beam-5 Oracle@5 rescue on rare-Greek / confusion-pair cells.
    `raw_traces_out` receives `{cell index: {"token_ids", **raw_trace}}` for every accepted cell (DPO training actions).
    """
    n = len(flat_cells)
    out_strokes: list[list[np.ndarray]] = [[] for _ in range(n)]
    cell_ok: list[bool] = [False] * n
    pending = list(range(n))
    is_v3 = type(model).__name__ == "InkForgeV3Model"
    all_enc = [
        tokenizer.encode(c if is_v3 else normalize_cell_for_inkforge(c), max_len=model.cfg.max_text_len)
        for c in flat_cells
    ]
    cell_tiers = [classify_cell_tier(c) for c in flat_cells] if tiered_judge else ["tier2"] * n
    spot_rng = rng if rng is not None else np.random.default_rng(2026)

    if cell_owner is not None and len(cell_owner) != n:
        raise ValueError("cell_owner must contain one equation index per cell")
    owner_counts = Counter(cell_owner) if cell_owner is not None else Counter()
    sampler_options: dict[str, Any] = {"pen_temperature": 1.0}
    gen_params = inspect.signature(model.generate_batch).parameters
    if "jump_temp_scale" in gen_params:
        sampler_options = {"pen_temperature": 1.0, "jump_temp_scale": 0.55}
    if tiered_judge and "early_stop_frac" in gen_params:
        sampler_options["early_stop_frac"] = 0.96
    if raw_traces_out is not None:
        sampler_options["return_actions"] = True

    total_passes = max_retries + 2
    for attempt in range(total_passes):
        if attempt > max_retries:
            if cell_owner is None:
                break
            failed_by_owner = Counter(cell_owner[idx] for idx in pending)
            pending = [idx for idx in pending
                       if owner_counts[cell_owner[idx]] >= 3 and failed_by_owner[cell_owner[idx]] == 1]
        if not pending:
            break
        # Sort pending cells by token length so short matrix numbers finish in ~25 steps instead of 450!
        pending.sort(key=lambda idx: len(all_enc[idx]))
        temp_scale = 1.0 if attempt == 0 else max(0.75, 1.0 - 0.10 * attempt)
        cand_strokes: list[list[np.ndarray]] = []
        cand_meta: list[dict[str, Any]] = []

        # In tiered mode, dynamically cap chunk size by KV-cache budget (65,536 total seq*step tokens)
        # so 12 GiB Windows GPUs NEVER cross into WDDM PCIe shared-RAM swapping on long 512-step buckets!
        pos_s = 0
        while pos_s < len(pending):
            if tiered_judge:
                first_l = len(all_enc[pending[pos_s]])
                est_cap = min(512, max(80, 20 * first_l + 44))
                kv_budget = 45056 if cfg_scale > 1.0 else 90112
                dyn_limit = max(32, min(max_chunk_seqs, kv_budget // max(64, est_cap)))
                # Avoid tiny tail chunks by evenly dividing when <= 1.15x limit remains
                rem = len(pending) - pos_s
                chunk_sz = rem if rem <= int(dyn_limit * 1.15) else dyn_limit
            else:
                chunk_sz = max_chunk_seqs
            while True:
                sub_ids = pending[pos_s : pos_s + chunk_sz]
                enc = [all_enc[i] for i in sub_ids]
                max_l = max(len(e) for e in enc)
                tok_t = torch.full((len(sub_ids), max_l), tokenizer.pad_id, dtype=torch.long, device=device)
                for j, e in enumerate(enc):
                    tok_t[j, : len(e)] = torch.tensor(e, dtype=torch.long, device=device)
                z_t = torch.from_numpy(cell_zs_np[sub_ids]).to(device)
                t_t = torch.from_numpy((cell_temps_np[sub_ids] * temp_scale).astype(np.float32)).to(device)
                chunk_cap = step_cap or (
                    min(512, max(80, 20 * max_l + 44))
                    if tiered_judge
                    else min(512, max(96, 18 * max_l + 48))
                )
                try:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        st_c, meta_c = model.generate_batch(
                            tok_t,
                            style_z=z_t,
                            temperature=t_t,
                            cfg_scale=cfg_scale,
                            max_steps=chunk_cap,
                            return_meta=True,
                            **sampler_options,
                        )
                    cand_strokes.extend(st_c)
                    cand_meta.extend(meta_c)
                    pos_s += len(sub_ids)
                    break
                except torch.cuda.OutOfMemoryError:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if chunk_sz <= 8:
                        raise
                    chunk_sz = max(8, chunk_sz // 2)

        # Geometry gate on every atomic cell first (100% free gate across all tiers!)
        geom_pass_pos: list[int] = []
        spot_checked_pos: set[int] = set()
        oracle_pos_in_judge: set[int] = set()
        for pos, idx in enumerate(pending):
            ok_geom = bool(cand_meta[pos]["finished"]) and passes_geometry_gate(
                flat_cells[idx], cand_strokes[pos], is_atomic_cell=True
            )
            if not ok_geom:
                continue
            if judge_model is None:
                out_strokes[idx] = cand_strokes[pos]
                cell_ok[idx] = True
                continue
            tier = cell_tiers[idx]
            if tiered_judge and tier == "tier1":
                if stats_out is not None:
                    stats_out["t1_geom_pass"] = stats_out.get("t1_geom_pass", 0) + 1
                if tier1_spot_check > 0.0 and float(spot_rng.random()) < tier1_spot_check:
                    spot_checked_pos.add(pos)
                    geom_pass_pos.append(pos)
                else:
                    out_strokes[idx] = cand_strokes[pos]
                    cell_ok[idx] = True
            else:
                if tiered_judge and tier == "tier2_oracle":
                    oracle_pos_in_judge.add(len(geom_pass_pos))
                geom_pass_pos.append(pos)

        # Run InkTeX v2 verification on Tier-2/Oracle cells + hit-and-miss Tier-1 spot-checks
        if judge_model is not None and judge_tok is not None and geom_pass_pos:
            judge_rows = [
                {
                    "latex": flat_cells[pending[pos]],
                    "strokes": cand_strokes[pos],
                    "finished": True,
                }
                for pos in geom_pass_pos
            ]
            judge_kwargs: dict[str, Any] = {"batch_size": judge_batch_size}
            if tiered_judge or stroke_only_judge:
                judge_kwargs["stroke_only"] = bool(stroke_only_judge)
                if oracle_pos_in_judge and oracle_beam_size > 1:
                    judge_kwargs["oracle_indices"] = oracle_pos_in_judge
                    judge_kwargs["oracle_beam_size"] = oracle_beam_size
            verdicts = judge_rollouts_with_confidence(
                judge_model, judge_tok, judge_rows, device, **judge_kwargs,
            )
            for pos, (v_ok, pred_tex, reason, min_prob) in zip(geom_pass_pos, verdicts):
                idx = pending[pos]
                is_spot = pos in spot_checked_pos
                if is_spot and stats_out is not None:
                    stats_out["t1_spot_total"] = stats_out.get("t1_spot_total", 0) + 1
                elif tiered_judge and stats_out is not None:
                    stats_out["t2_total"] = stats_out.get("t2_total", 0) + 1

                if reason not in ("ok", "wrong_latex", "oracle_ok") or not min_prob >= min_judge_prob:
                    continue
                target = flat_cells[idx]
                accepted_cell = (
                    v_ok
                    or _otherwise_match(target, pred_tex)
                    or (_is_dangling_prefix_cell(target) and _prefix_tokens_match(target, pred_tex))
                    or _single_token_case_match(target, pred_tex)
                )
                if accepted_cell:
                    out_strokes[idx] = cand_strokes[pos]
                    cell_ok[idx] = True
                    if is_spot and stats_out is not None:
                        stats_out["t1_spot_ok"] = stats_out.get("t1_spot_ok", 0) + 1
                    elif tiered_judge and stats_out is not None:
                        stats_out["t2_ok"] = stats_out.get("t2_ok", 0) + 1
                        if reason == "oracle_ok":
                            stats_out["t2_oracle_rescued"] = stats_out.get("t2_oracle_rescued", 0) + 1

        if raw_traces_out is not None:
            for pos, idx in enumerate(pending):
                if cell_ok[idx]:
                    raw_traces_out[idx] = {"token_ids": all_enc[idx], **cand_meta[pos]["raw_trace"]}
        pending = [idx for idx in pending if not cell_ok[idx]]

    return out_strokes, cell_ok


def sample_writer_latents(
    n: int,
    style_dim: int,
    rng: np.random.Generator,
    bank: np.ndarray | None = None,
) -> np.ndarray:
    """Sample realistic human writer style vectors by interpolating real bank writers + prior noise."""
    if bank is None or len(bank) < 2:
        return rng.normal(0.0, 0.9, size=(n, style_dim)).astype(np.float32)

    idx_a = rng.integers(0, len(bank), size=n)
    idx_b = rng.integers(0, len(bank), size=n)
    alpha = rng.uniform(0.55, 1.0, size=(n, 1)).astype(np.float32)
    z = alpha * bank[idx_a] + (1.0 - alpha) * bank[idx_b]
    z += rng.normal(0.0, 0.12, size=(n, style_dim)).astype(np.float32)
    return z.astype(np.float32)


def strokes_to_v1_schema(strokes: list[np.ndarray], times: list[np.ndarray]) -> list[dict[str, Any]]:
    out = []
    for idx, (st, tm) in enumerate(zip(strokes, times)):
        pts = [
            {"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "time": round(float(t), 2)}
            for p, t in zip(st, tm)
        ]
        if pts:
            out.append({"id": str(idx), "points": pts})
    return out


def _load_generator_checkpoint(
    path: Path, device: torch.device,
) -> tuple[InkForgeModel, InkForgeTokenizer, dict[str, Any]]:
    try:
        from inkforge.v3 import load_inkforge_checkpoint
    except ModuleNotFoundError as exc:
        if exc.name != "inkforge.v3":
            raise
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("format") == "inkforge-checkpoint-v3":
            raise RuntimeError("Loading an InkForge v3 checkpoint requires the inkforge.v3 package") from exc
        cfg = InkForgeConfig.from_dict(checkpoint["config"])
        tokenizer = InkForgeTokenizer.from_dict(checkpoint["tokenizer"])
        model = InkForgeModel(cfg)
        model.load_state_dict(checkpoint.get("ema_state_dict") or checkpoint["model_state_dict"])
        return model.to(device).eval(), tokenizer, checkpoint
    return load_inkforge_checkpoint(path, device, grad_checkpoint=False, prefer_ema=True)


_REAL_STRATA_WEIGHTS = {"single": 35, "long_tree": 35, "multiline": 12, "matrix": 10, "cases": 8}


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight InkForge synthetic human math handwriting generator")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained InkForge best.pt / latest.pt")
    parser.add_argument("--style-bank", type=Path, default=None, help="Optional writer_styles.npz from training")
    parser.add_argument("--unimer-jsonl", type=Path, default=DEFAULT_UNIMER_JSONL)
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_synth"))
    parser.add_argument("--target-count", type=int, default=200000, help="Total valid samples to generate")
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=2048, help="Flattened cell batch size for global length bucketing (default 2048 fills every length bucket)")
    parser.add_argument("--max-chunk-seqs", type=int, default=512, help="Max concurrent sequences per InkForge forward chunk (dynamically capped by KV budget)")
    parser.add_argument("--structured-prob", type=float, default=0.55, help="Fraction of prompts composed procedurally instead of sampled from UniMER")
    parser.add_argument("--temp-min", type=float, default=0.28)
    parser.add_argument("--temp-max", type=float, default=0.50)
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="Text CFG scale (1.5 for InkForge v2/v3)")
    parser.add_argument("--judge-ckpt", type=Path, default=DEFAULT_INKTEX_V2_CKPT, help="InkTeX v2 judge for cell verification")
    parser.add_argument("--no-verify-cells", action="store_true", help="Disable InkTeX v2 atomic-cell verification")
    parser.add_argument("--strict-judge", action="store_true", help="Disable tiered hit-and-miss / stroke-only judging and judge every cell bimodally")
    parser.add_argument("--tier1-spot-check", type=float, default=0.08, help="Hit-and-miss InkTeX spot-check fraction on Tier-1 easy cells")
    parser.add_argument("--oracle-beam-size", type=int, default=3, help="Beam size for Oracle@K rescue on rare-Greek confusion cells (1 disables)")
    parser.add_argument("--max-cell-retries", type=int, default=1, help="Selective retries per failed cell with the same writer style")
    parser.add_argument("--min-judge-prob", type=float, default=0.60, help="Minimum InkTeX v2 greedy token probability (0 disables the confidence gate)")
    parser.add_argument("--preview-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 0.0 <= args.min_judge_prob <= 1.0:
        parser.error("--min-judge-prob must be between 0 and 1")
    if not 0.0 <= args.tier1_spot_check <= 1.0:
        parser.error("--tier1-spot-check must be between 0 and 1")
    if args.max_cell_retries < 0:
        parser.error("--max-cell-retries must be nonnegative")
    if not args.no_verify_cells and not args.judge_ckpt.is_file():
        parser.error(f"InkTeX v2 judge checkpoint is missing at {args.judge_ckpt}. Set --judge-ckpt or --no-verify-cells.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, tokenizer, checkpoint = _load_generator_checkpoint(args.checkpoint, device)
    cfg = model.cfg
    step = checkpoint.get("step")
    del checkpoint
    tiered_mode = not args.strict_judge
    print(
        f"[gen] Loaded InkForge ({model.parameter_count()/1e6:.2f}M params, step={step}) on {device} "
        f"| batch={args.batch_size} chunk={args.max_chunk_seqs} tiered={tiered_mode}"
    )

    judge_model = None
    judge_tok = None
    if not args.no_verify_cells:
        judge_model, judge_tok, _ = load_v2_checkpoint(args.judge_ckpt, None, device, use_ema=True)
        judge_model.eval()
        for p in judge_model.parameters():
            p.requires_grad_(False)
        print(
            f"[gen] Loaded InkTeX v2 verifier (mode={'tiered-stroke+oracle' if tiered_mode else 'strict-bimodal'}, "
            f"retries={args.max_cell_retries}, min_prob={args.min_judge_prob:.2f}, "
            f"spot={args.tier1_spot_check:.0%}, beam={args.oracle_beam_size}) from {args.judge_ckpt}"
        )

    style_bank = None
    bank_path = args.style_bank or (args.checkpoint.parent / "writer_styles.npz")
    if not bank_path.is_file():
        fallback_bank = Path(r"E:\math-recogniser-training\inkforge_v2_model\writer_styles.npz")
        if fallback_bank.is_file():
            bank_path = fallback_bank
    if bank_path.is_file():
        style_bank = np.load(bank_path)["mu_bank"]
        print(f"[gen] Loaded {len(style_bank):,} real human writer styles from {bank_path}")

    unimer_pools = load_stratified_unimer_pools(tokenizer, args.unimer_jsonl, max_prompts=120000, seed=args.seed)
    real_kinds = [kind for kind, pool in unimer_pools.items() if pool]
    real_weights = [_REAL_STRATA_WEIGHTS[kind] for kind in real_kinds]
    counts = ", ".join(f"{kind}={len(pool):,}" for kind, pool in unimer_pools.items())
    print(f"[gen] Loaded UniMER STEM prompts ({counts})")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Resume cleanly if shards already exist
    existing_shards = sorted(out_dir.glob("inkforge_synth_*.jsonl"))
    generated = 0
    for sh in existing_shards:
        with sh.open("rb") as f:
            generated += sum(1 for _ in f)
    shard_idx = len(existing_shards)
    if generated > 0:
        print(f"[gen] Resuming from {generated:,} existing samples across {shard_idx} shard(s)")

    py_rng = random.Random(args.seed + generated)
    np_rng = np.random.default_rng(args.seed + generated)
    unimer_cursors = {kind: generated % len(unimer_pools[kind]) for kind in real_kinds}

    t0 = time.perf_counter()
    start_generated = generated
    rejected = 0
    in_shard = 0
    tier_stats: dict[str, int] = {}
    preview_buf: list[tuple[str, list[np.ndarray]]] = []

    def open_shard(idx: int):
        return (out_dir / f"inkforge_synth_{idx:05d}.jsonl").open("a", encoding="utf-8")

    shard_f = open_shard(shard_idx)
    try:
        while generated < args.target_count:
            # Build a batch of prompts whose flattened cell count is ~args.batch_size
            prompts_batch: list[StructuredPrompt] = []
            flat_cells: list[str] = []
            cell_owner: list[int] = []
            while len(flat_cells) < args.batch_size:
                if real_kinds and py_rng.random() >= args.structured_prob:
                    kind = py_rng.choices(real_kinds, weights=real_weights)[0]
                    pool = unimer_pools[kind]
                    cursor = unimer_cursors[kind]
                    pr = pool[cursor]
                    unimer_cursors[kind] = (cursor + 1) % len(pool)
                else:
                    pr = sample_programmatic_structured_prompt(py_rng)
                p_idx = len(prompts_batch)
                prompts_batch.append(pr)
                for c in pr.cells:
                    flat_cells.append(c)
                    cell_owner.append(p_idx)
                if len(prompts_batch) >= args.batch_size:
                    break

            # Assign ONE consistent writer latent `z` and temperature `tau` per equation (shared by all its cells!)
            n_prompts = len(prompts_batch)
            prompt_zs = sample_writer_latents(n_prompts, cfg.style_dim, np_rng, bank=style_bank)
            prompt_temps = np_rng.uniform(args.temp_min, args.temp_max, size=(n_prompts,)).astype(np.float32)

            cell_zs_np = prompt_zs[np.asarray(cell_owner)]
            cell_temps_np = prompt_temps[np.asarray(cell_owner)]
            cell_strokes_flat, cell_ok_flat = generate_verified_cells(
                model,
                tokenizer,
                flat_cells,
                cell_zs_np,
                cell_temps_np,
                device,
                cfg_scale=args.cfg_scale,
                max_chunk_seqs=args.max_chunk_seqs,
                judge_model=judge_model,
                judge_tok=judge_tok,
                judge_batch_size=128 if tiered_mode else 32,
                max_retries=args.max_cell_retries,
                cell_owner=cell_owner,
                min_judge_prob=args.min_judge_prob,
                tiered_judge=tiered_mode,
                tier1_spot_check=args.tier1_spot_check,
                stroke_only_judge=tiered_mode,
                oracle_beam_size=args.oracle_beam_size,
                stats_out=tier_stats,
                rng=np_rng,
            )

            # Group generated cells back per prompt (every atomic cell must pass!)
            grouped: list[list[list[np.ndarray]]] = [[] for _ in range(n_prompts)]
            grouped_ok: list[bool] = [True] * n_prompts
            for c_st, c_ok, owner in zip(cell_strokes_flat, cell_ok_flat, cell_owner):
                grouped[owner].append(c_st)
                if not c_ok:
                    grouped_ok[owner] = False

            for p_idx, pr in enumerate(prompts_batch):
                if generated >= args.target_count:
                    break
                if not grouped_ok[p_idx]:
                    rejected += 1
                    continue
                assembled = assemble_structured_strokes(pr, grouped[p_idx], np_rng)
                if not passes_geometry_gate(pr.latex, assembled):
                    rejected += 1
                    continue

                smoothed = smooth_strokes_catmull_rom(assembled, subdivisions=2)
                times = synthesize_realistic_times(smoothed, np_rng)
                rec = {
                    "schemaVersion": "stroke-latex-v1",
                    "id": f"inkforge:{generated:07d}",
                    "source": "synthetic",
                    "sourceDataset": f"inkforge_{pr.kind}",
                    "split": "train",
                    "synthetic": True,
                    "writerId": f"inkforge_w:{generated:07d}",
                    "latex": pr.latex,
                    "latexOriginal": pr.latex,
                    "latexNormalized": pr.latex,
                    "strokes": strokes_to_v1_schema(smoothed, times),
                    "metadata": {
                        "kind": pr.kind,
                        "subkind": pr.meta.get("subkind", pr.kind),
                        "temperature": round(float(prompt_temps[p_idx]), 3),
                    },
                }
                shard_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                generated += 1
                in_shard += 1

                if len(preview_buf) < 18:
                    preview_buf.append((f"[{pr.meta.get('subkind', pr.kind)}] {pr.latex}", smoothed))

                if generated % args.preview_every == 0 and preview_buf:
                    render_contact_sheet(
                        preview_buf,
                        preview_dir / f"samples_{generated:07d}.png",
                        cols=3,
                        tile_w=460,
                        tile_h=175,
                    )
                    preview_buf = []

                if in_shard >= args.shard_size:
                    shard_f.close()
                    shard_idx += 1
                    in_shard = 0
                    shard_f = open_shard(shard_idx)

            shard_f.flush()
            if device.type == "cuda" and torch.cuda.memory_reserved(device) > int(9.2 * (1024**3)):
                torch.cuda.empty_cache()

            done_now = generated - start_generated
            if done_now > 0 and (done_now % 500 < n_prompts or done_now >= args.target_count - start_generated):
                elapsed = time.perf_counter() - t0
                rate = done_now / max(elapsed, 1e-3)
                eta_min = (args.target_count - generated) / max(rate, 1e-6) / 60.0
                accept_pct = 100.0 * done_now / max(1, done_now + rejected)
                t1_tot = tier_stats.get("t1_spot_total", 0)
                t1_ok = tier_stats.get("t1_spot_ok", 0)
                t1_str = f" | t1_spot={t1_ok}/{t1_tot} ({100*t1_ok/t1_tot:.1f}%)" if t1_tot else ""
                ora_cnt = tier_stats.get("t2_oracle_rescued", 0)
                ora_str = f" | ora5={ora_cnt}" if ora_cnt else ""
                print(
                    f"[gen] {generated:,}/{args.target_count:,} "
                    f"({rate*60:.0f} eq/min | accept={accept_pct:.1f}%{t1_str}{ora_str} | ETA {eta_min:.1f}m)",
                    flush=True,
                )
    finally:
        shard_f.close()

    print(f"[gen] DONE! Generated {generated:,} samples -> {out_dir}")


if __name__ == "__main__":
    main()
