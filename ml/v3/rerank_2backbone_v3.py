"""InkTeX v3 2-Backbone (`ConvNeXt-V2-Tiny` + `ConvNeXt-V2-Base`) Cascade-Gated Reranker.

Subcommands:
  1. `build-val-cache`: Run ONE `encode("auto")` per backbone on locked `val_crohme` and `val_mw`,
     build merged union pools (`Tiny bi8/vi5/r2l3` U `Base bi5/vi5/r2l3`), and cross-score every
     candidate under all 12 heads (`{Tiny, Base} x {bi, vi, st} x {l2r, r2l}`) reusing cached `mem_kv`.
  2. `fit-val`: Run strict 5-fold connected-component grouped nested OOF + zero-shot `CROHME <-> MW`
     transfer ablations comparing:
       - `tiny_b5c` (locked baseline)
       - `base_b5c` (standalone Base)
       - `m1_rescore_only` (Tiny union + Base 6-head rescore)
       - `m2_2backbone_union` (merged Tiny U Base union + symmetric 2-backbone linear stacker)
       - `m3_cascade_tau{2.0,2.5,3.0,3.5}` (fast Tiny early-exit when `tau_b5c > tau`, invoking Base only on hard equations)
     Saves locked weights JSON strictly from locked val (`val_crohme + val_mw`).
  3. `eval-test`: One-shot official test evaluation on `CROHME2019_test`, `CROHME2023_test`, and
     `mathwriting` using locked val-fit weights, outputting JSONs compatible with `evaluation.prepare`
     (official CROHME SymLG / LgEval) and `v2.paired_eval_v2`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

from tokenizer.latex_tokenizer import tokenize_latex
from training.metrics import edit_distance
from v2.eval_v2 import _load_crohme_test, _load_mathwriting_test, sha256_file
from v2.pack_v2 import DEFAULT_CROHME, DEFAULT_MATHWRITING
from v3.eval_v3 import _row_vision, featurize_eval_rows, load_locked_val_v3, score_predictions_v3
from v3.eval_verifier_oof_v3 import build_grouped_folds
from v3.model_v3 import InkTeXV3Model, _key_bias, load_v3_checkpoint
from v3.pack_v3 import DEFAULT_OUTPUT_V3
from v3.rerank_v3 import (
    FEATURE_NAMES_SINGLE,
    LOCKED_WEIGHTS_B5C_UNION,
    PRESET_B5C,
    _bidi_disagree,
    _edit_region_margin,
    _extract_body,
    _score_sum,
    _worst_tok,
    is_braces_balanced,
    score_pos_bidi,
)
from v3.tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3, safe_standardize_v3
from v3.vision_raster_v3 import select_width_bucket_v3


RERANK_CACHE_FORMAT = "inktex-rerank-cache-v2"  # t_/b_-prefixed head scores; caches without the tag but with t_ scores are equivalent

FEATURE_NAMES_2BACKBONE: tuple[str, ...] = (
    # Tiny 6-head + quality signals
    "t_b5c_score",
    "t_bi_pos",
    "t_vi_pos",
    "t_st_pos",
    "t_bi_l2r",
    "t_bi_r2l",
    "t_vi_l2r",
    "t_vi_r2l",
    "t_bi_worst",
    "t_vi_worst",
    # Base 6-head + quality signals
    "b_b5c_score",
    "b_bi_pos",
    "b_vi_pos",
    "b_st_pos",
    "b_bi_l2r",
    "b_bi_r2l",
    "b_vi_l2r",
    "b_vi_r2l",
    "b_bi_worst",
    "b_vi_worst",
    # Cross-backbone consensus & structural signals
    "both_models_propose",
    "is_tiny_top1",
    "is_base_top1",
    "mbr_2model",
    "eq_log_count",
    "syntax_invalid",
    "len_rel",
)


# --------------------------------------------------------------------------- Single-Model Feature Helper


def _single_model_b5c_scores(
    cands: list[dict[str, Any]],
    idxs: list[int],
    anchor_idx: int,
    prefix: str,
) -> tuple[np.ndarray, int, float, int]:
    """Compute locked `B5c_union` scores for one backbone (`prefix` = 't_' or 'b_').

    Returns `(scores_over_idxs, pick_pos_in_idxs, tau_distinct, vi_top1_idx)`.
    """
    anc = cands[anchor_idx]
    anc_ids = anc["body_ids"]
    anc_vi_l2r = anc["scores"][f"{prefix}vi_l2r"]
    lp_e, ab, asl = PRESET_B5C.lp_exp, PRESET_B5C.alpha_base, PRESET_B5C.alpha_slope

    bi_l2r_vals = sorted([_score_sum(cands[i]["scores"][f"{prefix}bi_l2r"], lp_e) for i in idxs], reverse=True)
    vi_l2r_vals = sorted([_score_sum(cands[i]["scores"][f"{prefix}vi_l2r"], lp_e) for i in idxs], reverse=True)
    bi_margin = (bi_l2r_vals[0] - bi_l2r_vals[1]) if len(bi_l2r_vals) > 1 else 2.0
    vi_margin = (vi_l2r_vals[0] - vi_l2r_vals[1]) if len(vi_l2r_vals) > 1 else 2.0
    vi_top1_i = max(
        idxs,
        key=lambda i: score_pos_bidi(
            cands[i]["scores"][f"{prefix}vi_l2r"], cands[i]["scores"][f"{prefix}vi_r2l"],
            lp_exp=lp_e, alpha_base=ab, alpha_slope=asl,
        ),
    )

    eq_cnt: dict[str, int] = defaultdict(int)
    for i in idxs:
        eq_cnt[cands[i]["std_v3"]] += 1
    mean_len = sum(max(len(cands[i]["body_ids"]), 1) for i in idxs) / len(idxs)
    is_short = 1.0 if len(anc_ids) < 12 else 0.0

    base_s = [
        score_pos_bidi(cands[i]["scores"][f"{prefix}bi_l2r"], cands[i]["scores"][f"{prefix}bi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        + 0.65 * score_pos_bidi(cands[i]["scores"][f"{prefix}vi_l2r"], cands[i]["scores"][f"{prefix}vi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        for i in idxs
    ]
    mx_b = max(base_s)
    exps = [math.exp(s - mx_b) for s in base_s]
    zb = sum(exps)
    probs = [e / zb for e in exps]
    toks = [cands[i]["toks_v3"] for i in idxs]
    mbr_u = [
        sum(
            probs[b] * (1.0 if a == b else 1.0 - edit_distance(toks[a], toks[b]) / max(len(toks[a]), len(toks[b]), 1))
            for b in range(len(idxs))
        )
        for a in range(len(idxs))
    ]

    feats = []
    for k, i in enumerate(idxs):
        c = cands[i]
        sc = c["scores"]
        bi_l, bi_r = sc[f"{prefix}bi_l2r"], sc[f"{prefix}bi_r2l"]
        vi_l, vi_r = sc[f"{prefix}vi_l2r"], sc[f"{prefix}vi_r2l"]
        st_l, st_r = sc[f"{prefix}st_l2r"], sc[f"{prefix}st_r2l"]
        bi_pos = score_pos_bidi(bi_l, bi_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        vi_pos = score_pos_bidi(vi_l, vi_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        st_pos = score_pos_bidi(st_l, st_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        feats.append([
            _score_sum(bi_l, 0.0),
            _score_sum(bi_r, 0.0),
            bi_pos,
            _score_sum(vi_l, 0.0),
            _score_sum(vi_r, 0.0),
            vi_pos,
            st_pos,
            _worst_tok(bi_l, bi_r),
            _worst_tok(vi_l, vi_r),
            -_bidi_disagree(bi_l, bi_r),
            _edit_region_margin(c["body_ids"], vi_l, anc_ids, anc_vi_l2r),
            bi_margin if i == anchor_idx else 0.0,
            vi_margin if i == vi_top1_i else 0.0,
            vi_pos * is_short,
            math.log(eq_cnt[c["std_v3"]]),
            mbr_u[k],
            0.0 if c["balanced"] else -1.0,
            (len(c["body_ids"]) - mean_len) / max(mean_len, 1.0),
        ])

    X = np.asarray(feats, dtype=np.float64)
    anc_pos = idxs.index(anchor_idx)
    X_rel = X - X[anc_pos : anc_pos + 1]
    w = np.asarray([LOCKED_WEIGHTS_B5C_UNION[n] for n in FEATURE_NAMES_SINGLE], dtype=np.float64)
    scores = X_rel @ w
    order = sorted(range(len(idxs)), key=lambda k: float(scores[k]), reverse=True)
    best_k = order[0]
    pick_k = best_k if float(scores[best_k] - scores[anc_pos]) > PRESET_B5C.hysteresis else anc_pos

    # Distinct top-1 minus top-2 margin (tau_b5c)
    win_std = cands[idxs[pick_k]]["std_v3"]
    second_s = None
    for k in order:
        if cands[idxs[k]]["std_v3"] != win_std:
            second_s = float(scores[k])
            break
    tau_distinct = (float(scores[pick_k]) - second_s) if second_s is not None else 99.0
    return scores, pick_k, tau_distinct, vi_top1_i


def build_2backbone_features(
    cands: list[dict[str, Any]],
    idxs: list[int],
    tiny_anchor_idx: int,
    base_anchor_idx: int,
) -> tuple[np.ndarray, int, float, int]:
    """Build 27-feature relative matrix `X_rel` anchored at Tiny's locked B5c winner.

    Returns `(X_rel, tiny_b5c_win_pos, tiny_tau_distinct, base_b5c_win_pos)`.
    """
    t_scores, t_pick_k, t_tau, _ = _single_model_b5c_scores(cands, idxs, tiny_anchor_idx, "t_")
    b_scores, b_pick_k, _, _ = _single_model_b5c_scores(cands, idxs, base_anchor_idx, "b_")
    lp_e, ab, asl = PRESET_B5C.lp_exp, PRESET_B5C.alpha_base, PRESET_B5C.alpha_slope

    # Combined 2-backbone MBR utility
    comb_s = [float(t_scores[k] + b_scores[k]) for k in range(len(idxs))]
    mx_c = max(comb_s)
    exps = [math.exp(max(-30.0, min(30.0, 0.5 * (s - mx_c)))) for s in comb_s]
    zc = sum(exps)
    probs = [e / zc for e in exps]
    toks = [cands[i]["toks_v3"] for i in idxs]
    mbr_2m = [
        sum(
            probs[b] * (1.0 if a == b else 1.0 - edit_distance(toks[a], toks[b]) / max(len(toks[a]), len(toks[b]), 1))
            for b in range(len(idxs))
        )
        for a in range(len(idxs))
    ]

    eq_cnt: dict[str, int] = defaultdict(int)
    for i in idxs:
        eq_cnt[cands[i]["std_v3"]] += 1
    mean_len = sum(max(len(cands[i]["body_ids"]), 1) for i in idxs) / len(idxs)
    t_win_std = cands[idxs[t_pick_k]]["std_v3"]
    b_win_std = cands[idxs[b_pick_k]]["std_v3"]

    feats = []
    for k, i in enumerate(idxs):
        c = cands[i]
        sc = c["scores"]
        srcs = c["sources"]
        has_t = any(s.startswith("t_") for s in srcs)
        has_b = any(s.startswith("b_") for s in srcs)

        t_bi_l, t_bi_r = sc["t_bi_l2r"], sc["t_bi_r2l"]
        t_vi_l, t_vi_r = sc["t_vi_l2r"], sc["t_vi_r2l"]
        t_st_l, t_st_r = sc["t_st_l2r"], sc["t_st_r2l"]
        b_bi_l, b_bi_r = sc["b_bi_l2r"], sc["b_bi_r2l"]
        b_vi_l, b_vi_r = sc["b_vi_l2r"], sc["b_vi_r2l"]
        b_st_l, b_st_r = sc["b_st_l2r"], sc["b_st_r2l"]

        feats.append([
            float(t_scores[k]),
            score_pos_bidi(t_bi_l, t_bi_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
            score_pos_bidi(t_vi_l, t_vi_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
            score_pos_bidi(t_st_l, t_st_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
            _score_sum(t_bi_l, 0.0),
            _score_sum(t_bi_r, 0.0),
            _score_sum(t_vi_l, 0.0),
            _score_sum(t_vi_r, 0.0),
            _worst_tok(t_bi_l, t_bi_r),
            _worst_tok(t_vi_l, t_vi_r),
            float(b_scores[k]),
            score_pos_bidi(b_bi_l, b_bi_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
            score_pos_bidi(b_vi_l, b_vi_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
            score_pos_bidi(b_st_l, b_st_r, lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
            _score_sum(b_bi_l, 0.0),
            _score_sum(b_bi_r, 0.0),
            _score_sum(b_vi_l, 0.0),
            _score_sum(b_vi_r, 0.0),
            _worst_tok(b_bi_l, b_bi_r),
            _worst_tok(b_vi_l, b_vi_r),
            1.0 if (has_t and has_b) else 0.0,
            1.0 if c["std_v3"] == t_win_std else 0.0,
            1.0 if c["std_v3"] == b_win_std else 0.0,
            mbr_2m[k],
            math.log(eq_cnt[c["std_v3"]]),
            0.0 if c["balanced"] else -1.0,
            (len(c["body_ids"]) - mean_len) / max(mean_len, 1.0),
        ])

    X = np.asarray(feats, dtype=np.float64)
    X_rel = X - X[t_pick_k : t_pick_k + 1]
    return X_rel, t_pick_k, t_tau, b_pick_k


# --------------------------------------------------------------------------- Batched Two-Model Proposal + 12-Head Scoring


@torch.inference_mode()
def _propose_and_cache_batch(
    model: InkTeXV3Model,
    inputs: dict[str, torch.Tensor | None],
    *,
    bi_beam: int,
    vi_beam: int,
    r2l_beam: int,
    max_tokens: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Run ONE `encode("auto")`, pre-project `{bi, vi, st}` KV caches, and decode beams."""
    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        mem_bi, mask_bi, aux = model.encode(**inputs, modality_mode="auto")
        bsz = mem_bi.shape[0]
        bi_kv = [l.project_memory(mem_bi) for l in model.decoder.layers]
        bi_mb = _key_bias(mask_bi, bsz, mem_bi.shape[1], mem_bi.dtype, device)

        vi_mem, vi_mask = aux["vision_mem"], aux["vision_mask"]
        vi_kv = [l.project_memory(vi_mem) for l in model.decoder.layers]
        vi_mb = _key_bias(vi_mask, bsz, vi_mem.shape[1], vi_mem.dtype, device)

        st_mem, st_mask = aux["stroke_mem"], aux["stroke_mask"]
        st_kv = [l.project_memory(st_mem) for l in model.decoder.layers]
        st_mb = _key_bias(st_mask, bsz, st_mem.shape[1], st_mem.dtype, device)

        bi_out = model.decoder.decode_beam_cached(
            mem_bi, mask_bi, beam_size=bi_beam, max_tokens=max_tokens,
            length_penalty=0.6, r2l_alpha=0.0, direction="l2r", mem_kv=bi_kv, mem_bias=bi_mb,
        )
        vi_out = model.decoder.decode_beam_cached(
            vi_mem, vi_mask, beam_size=vi_beam, max_tokens=max_tokens,
            length_penalty=0.6, r2l_alpha=0.0, direction="l2r", mem_kv=vi_kv, mem_bias=vi_mb,
        )
        r2l_out = model.decoder.decode_beam_cached(
            mem_bi, mask_bi, beam_size=r2l_beam, max_tokens=max_tokens,
            length_penalty=0.6, r2l_alpha=0.0, direction="r2l", mem_kv=bi_kv, mem_bias=bi_mb,
        )
    return {
        "bi_kv": bi_kv, "bi_mb": bi_mb,
        "vi_kv": vi_kv, "vi_mb": vi_mb,
        "st_kv": st_kv, "st_mb": st_mb,
        "bi_beams": bi_out["beam_tokens"],
        "vi_beams": vi_out["beam_tokens"],
        "r2l_beams": r2l_out["beam_tokens"],
    }


@torch.inference_mode()
def _score_6heads(
    model: InkTeXV3Model,
    pack: dict[str, Any],
    flat_hyps: list[list[int]],
    flat_bidx: list[int],
    prefix: str,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, list[list[float]]]:
    use_amp = device.type == "cuda"
    out: dict[str, list[list[float]]] = {}
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        for mod in ("bi", "vi", "st"):
            kv = pack[f"{mod}_kv"]
            mb = pack[f"{mod}_mb"]
            for direction in ("l2r", "r2l"):
                lps, _ = model.decoder.score_sequences_cached(
                    flat_hyps, flat_bidx, kv, mb, direction=direction, max_chunk=96,
                )
                out[f"{prefix}{mod}_{direction}"] = lps
    return out


def _collect_dataset_2backbone(
    tiny_model: InkTeXV3Model,
    base_model: InkTeXV3Model,
    tok: LatexTokenizerV3,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 12,
    max_tokens: int = MAX_SEQ_TOKENS_V3,
) -> list[dict[str, Any]]:
    """Run Tiny + Base on `rows`, returning cached 12-head candidate structures (exact `val_rerank_cache` style)."""
    tiny_model.eval()
    base_model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    banned = {tok.pad_id, tok.bos_l2r_id, tok.bos_r2l_id, tok.unk_id}

    work = []
    groups: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        img, w = _row_vision(r)
        work.append({**r, "_img": img, "_w": w})
        groups[select_width_bucket_v3(w)].append(i)
    batches = [
        idxs[s : s + batch_size]
        for b in sorted(groups)
        for idxs in (groups[b],)
        for s in range(0, len(idxs), batch_size)
    ]

    cached: list[dict[str, Any] | None] = [None] * len(rows)
    done = 0
    t0 = time.time()

    for b_idxs in batches:
        batch = featurize_eval_rows([work[i] for i in b_idxs], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
        inputs = {
            k: (batch[k].to(device) if isinstance(batch[k], torch.Tensor) else None)
            for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
        }

        t_pack = _propose_and_cache_batch(tiny_model, inputs, bi_beam=8, vi_beam=5, r2l_beam=3, max_tokens=max_tokens, device=device, amp_dtype=amp_dtype)
        b_pack = _propose_and_cache_batch(base_model, inputs, bi_beam=5, vi_beam=5, r2l_beam=3, max_tokens=max_tokens, device=device, amp_dtype=amp_dtype)

        per_row_cands: list[list[dict[str, Any]]] = []
        flat_hyps: list[list[int]] = []
        flat_bidx: list[int] = []
        row_slices: list[tuple[int, int]] = []

        for bi in range(len(b_idxs)):
            by_ids: dict[tuple[int, ...], dict[str, Any]] = {}

            def _add(beams: list[list[int]], src: str) -> None:
                for rank, seq in enumerate(beams):
                    body, term = _extract_body(seq, tok.eos_id, banned)
                    key = tuple(body)
                    if key not in by_ids:
                        txt = tok.decode(body)
                        st = safe_standardize_v3(txt)
                        by_ids[key] = {
                            "body_ids": body,
                            "text": txt,
                            "std_v3": st,
                            "toks_v3": tokenize_latex(st),
                            "balanced": is_braces_balanced(txt),
                            "terminated": term,
                            "sources": {src: rank},
                            "scores": {},
                        }
                    else:
                        if src not in by_ids[key]["sources"]:
                            by_ids[key]["sources"][src] = rank
                        by_ids[key]["terminated"] = by_ids[key]["terminated"] or term

            _add(t_pack["bi_beams"][bi][:5], "t_bi5")
            _add(t_pack["bi_beams"][bi], "t_bi8")
            _add(t_pack["vi_beams"][bi], "t_vi5")
            _add(t_pack["r2l_beams"][bi], "t_r2l3")
            _add(b_pack["bi_beams"][bi], "b_bi5")
            _add(b_pack["vi_beams"][bi], "b_vi5")
            _add(b_pack["r2l_beams"][bi], "b_r2l3")

            cands = list(by_ids.values())
            per_row_cands.append(cands)
            s0 = len(flat_hyps)
            for c in cands:
                flat_hyps.append(c["body_ids"])
                flat_bidx.append(bi)
            row_slices.append((s0, len(flat_hyps)))

        t_scores = _score_6heads(tiny_model, t_pack, flat_hyps, flat_bidx, "t_", device, amp_dtype)
        b_scores = _score_6heads(base_model, b_pack, flat_hyps, flat_bidx, "b_", device, amp_dtype)
        all_scores = {**t_scores, **b_scores}

        for bi, gi in enumerate(b_idxs):
            cands = per_row_cands[bi]
            s0, s1 = row_slices[bi]
            for j, c in enumerate(cands):
                idx_f = s0 + j
                c["scores"] = {k: all_scores[k][idx_f] for k in all_scores}
            r = rows[gi]
            cached[gi] = {
                "id": r["id"],
                "target": r["target"],
                "target_v3": safe_standardize_v3(r["target"]),
                "writer_id": r.get("writer_id"),
                "ink_hash": r.get("ink_hash"),
                "candidates": cands,
            }

        done += len(b_idxs)
        if done % 200 < batch_size or done == len(rows):
            print(f"[2bb] processed {done}/{len(rows)} ({done/max(time.time()-t0,1e-3):.1f} ex/s)", flush=True)

    return [x for x in cached if x is not None]


# --------------------------------------------------------------------------- L2-Regularized Listwise Linear Fitter (PyTorch LBFGS)


def _fit_linear_listwise(
    rows: list[dict[str, Any]],
    *,
    l2: float = 2.0,
    steal_penalty: float = 1.25,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized listwise logistic weights over relative 27-dim features + steal-penalized hysteresis."""
    feat_dim = len(FEATURE_NAMES_2BACKBONE)
    # Collect rows where gold is in candidate pool (and at least 1 wrong candidate exists)
    X_list = []
    pos_masks = []
    for r in rows:
        target = r["target_v3"]
        pm = [1.0 if st == target else 0.0 for st in r["cand_stds"]]
        if sum(pm) > 0 and sum(pm) < len(pm):
            X_list.append(torch.tensor(r["X_rel"], dtype=torch.float64))
            pos_masks.append(torch.tensor(pm, dtype=torch.float64))

    w = torch.zeros(feat_dim, dtype=torch.float64, requires_grad=True)
    # Warm-start at equal sum of Tiny B5c + Base B5c
    with torch.no_grad():
        w[0] = 1.0
        w[10] = 1.0

    opt = torch.optim.LBFGS([w], lr=0.8, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = 0.5 * l2 * (w * w).sum()
        for Xt, pm in zip(X_list, pos_masks):
            logits = Xt @ w
            lse_all = torch.logsumexp(logits, dim=0)
            lse_pos = torch.logsumexp(logits.masked_fill(pm < 0.5, -1e9), dim=0)
            loss = loss + (lse_all - lse_pos)
        loss = loss / max(len(X_list), 1)
        loss.backward()
        return loss

    opt.step(closure)
    w_np = w.detach().cpu().numpy()

    # Sweep hysteresis threshold on training rows maximizing (wins - steal_penalty * steals) vs Tiny B5c
    best_obj = -1e9
    best_h = 0.0
    for h in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.3, 1.6, 2.0):
        wins = steals = 0
        for r in rows:
            s = r["X_rel"] @ w_np
            best_k = int(np.argmax(s))
            t_k = r["t_pick_k"]
            pick_k = best_k if float(s[best_k] - s[t_k]) > h else t_k
            ok0 = (r["cand_stds"][t_k] == r["target_v3"])
            ok1 = (r["cand_stds"][pick_k] == r["target_v3"])
            if ok1 and not ok0:
                wins += 1
            elif ok0 and not ok1:
                steals += 1
        obj = wins - steal_penalty * steals + 0.01 * h
        if obj > best_obj:
            best_obj = obj
            best_h = h
    return w_np, best_h


def _eval_rows_with_weights(
    rows: list[dict[str, Any]],
    w: np.ndarray,
    hyst: float,
    *,
    tau_gate: float | None = None,
) -> dict[str, Any]:
    n = len(rows)
    t_ok = b_ok = m_ok = oracle_ok = 0
    wins = steals = invoked = 0
    for r in rows:
        target = r["target_v3"]
        stds = r["cand_stds"]
        if target in stds:
            oracle_ok += 1
        tk = r["t_pick_k"]
        bk = r["b_pick_k"]
        ok_t = (stds[tk] == target)
        ok_b = (stds[bk] == target)
        t_ok += int(ok_t)
        b_ok += int(ok_b)

        if tau_gate is not None and r["t_tau"] > tau_gate:
            pick_k = tk
        else:
            invoked += 1
            s = r["X_rel"] @ w
            best_k = int(np.argmax(s))
            pick_k = best_k if float(s[best_k] - s[tk]) > hyst else tk
        ok_m = (stds[pick_k] == target)
        m_ok += int(ok_m)
        if ok_m and not ok_t:
            wins += 1
        elif ok_t and not ok_m:
            steals += 1
    return {
        "n": n,
        "tiny_b5c": t_ok / n,
        "base_b5c": b_ok / n,
        "exact": m_ok / n,
        "oracle": oracle_ok / n,
        "wins": wins,
        "steals": steals,
        "net": wins - steals,
        "delta_pp": (m_ok - t_ok) / n * 100.0,
        "invoked_frac": invoked / n,
    }


def _prepare_featurized_rows(raw_rows: list[dict[str, Any]], pool_mode: str = "union") -> list[dict[str, Any]]:
    """Build featurized rows for `pool_mode` in {'tiny_only', 'union'}."""
    out = []
    for row in raw_rows:
        cands = row["candidates"]
        if pool_mode == "tiny_only":
            idxs = [i for i, c in enumerate(cands) if any(s.startswith("t_") for s in c["sources"])]
        else:
            idxs = list(range(len(cands)))
        t_bi5 = [i for i in idxs if "t_bi5" in cands[i]["sources"]] or idxs
        b_bi5 = [i for i in idxs if "b_bi5" in cands[i]["sources"]] or idxs
        t_anc = max(t_bi5, key=lambda i: _score_sum(cands[i]["scores"]["t_bi_l2r"], 0.6))
        b_anc = max(b_bi5, key=lambda i: _score_sum(cands[i]["scores"]["b_bi_l2r"], 0.6))
        X_rel, t_pick_k, t_tau, b_pick_k = build_2backbone_features(cands, idxs, t_anc, b_anc)
        out.append({
            "id": row["id"],
            "target_v3": row["target_v3"],
            "idxs": idxs,
            "cand_stds": [cands[i]["std_v3"] for i in idxs],
            "X_rel": X_rel,
            "t_pick_k": t_pick_k,
            "b_pick_k": b_pick_k,
            "t_tau": t_tau,
        })
    return out


# --------------------------------------------------------------------------- CLI Subcommands


def cmd_build_val_cache(args: argparse.Namespace) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tiny_model, tok, _ = load_v3_checkpoint(args.tiny_checkpoint, device, use_ema=True)
    base_model, tok_b, _ = load_v3_checkpoint(args.base_checkpoint, device, use_ema=True)
    assert tok.to_dict() == tok_b.to_dict(), "Tokenizer mismatch between Tiny and Base checkpoints"

    cache: dict[str, list[dict[str, Any]]] = {}
    for ds in ("val_crohme", "val_mw"):
        rows = load_locked_val_v3(args.shards_dir, ds, tok, need_vision=True, need_strokes=True)
        print(f"\n=== Building 2-backbone locked-val cache for {ds} (n={len(rows)}) ===", flush=True)
        cache[ds] = _collect_dataset_2backbone(tiny_model, base_model, tok, rows, device, batch_size=args.batch_size)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": RERANK_CACHE_FORMAT,
            "tiny_checkpoint": str(args.tiny_checkpoint),
            "base_checkpoint": str(args.base_checkpoint),
            "tiny_sha256": sha256_file(args.tiny_checkpoint),
            "base_sha256": sha256_file(args.base_checkpoint),
            "val_crohme": cache["val_crohme"],
            "val_mw": cache["val_mw"],
        },
        args.output,
    )
    print(f"[2bb] Saved locked-val cache to {args.output}", flush=True)


def cmd_fit_val(args: argparse.Namespace) -> None:
    cache = torch.load(args.val_cache, map_location="cpu", weights_only=False)
    all_meta = [("val_crohme", r) for r in cache["val_crohme"]] + [("val_mw", r) for r in cache["val_mw"]]
    folds = build_grouped_folds(all_meta, n_folds=5)
    n_c = len(cache["val_crohme"])

    results: dict[str, Any] = {}
    for mode_name, pool_mode, l2_val in (
        ("m1_rescore_only_l2_4", "tiny_only", 4.0),
        ("m2_union_l2_2", "union", 2.0),
        ("m2_union_l2_5", "union", 5.0),
        ("m2_union_l2_10", "union", 10.0),
    ):
        rc = _prepare_featurized_rows(cache["val_crohme"], pool_mode=pool_mode)
        rm = _prepare_featurized_rows(cache["val_mw"], pool_mode=pool_mode)
        all_rows = rc + rm

        # Zero-parameter symmetric baseline check (`t_b5c + b_b5c` equal average)
        if mode_name == "m2_union_l2_2":
            w_eq = np.zeros(len(FEATURE_NAMES_2BACKBONE), dtype=np.float64)
            w_eq[0] = 1.0
            w_eq[10] = 1.0
            eq_c = _eval_rows_with_weights(rc, w_eq, 0.15)
            eq_m = _eval_rows_with_weights(rm, w_eq, 0.15)
            print(
                f"[ZERO-FIT EQUAL SUM t_b5c+b_b5c (h=0.15)] "
                f"C: Tiny={eq_c['tiny_b5c']*100:.2f}% Base={eq_c['base_b5c']*100:.2f}% -> 2BB={eq_c['exact']*100:.2f}% ({eq_c['wins']}W/{eq_c['steals']}S, {eq_c['delta_pp']:+.2f}pp, oracle={eq_c['oracle']*100:.2f}%) | "
                f"MW: Tiny={eq_m['tiny_b5c']*100:.2f}% Base={eq_m['base_b5c']*100:.2f}% -> 2BB={eq_m['exact']*100:.2f}% ({eq_m['wins']}W/{eq_m['steals']}S, {eq_m['delta_pp']:+.2f}pp, oracle={eq_m['oracle']*100:.2f}%)",
                flush=True,
            )

        # 5-fold grouped nested OOF
        oof_c_ok = oof_m_ok = oof_c_w = oof_c_s = oof_m_w = oof_m_s = 0
        oof_t_c = oof_t_m = 0
        fold_ws = []
        for f in range(5):
            tr = [all_rows[i] for i in range(len(all_rows)) if folds[i] != f]
            w_f, h_f = _fit_linear_listwise(tr, l2=l2_val, steal_penalty=args.steal_penalty)
            fold_ws.append((w_f, h_f))
            va_c = [all_rows[i] for i in range(n_c) if folds[i] == f]
            va_m = [all_rows[i] for i in range(n_c, len(all_rows)) if folds[i] == f]
            ec = _eval_rows_with_weights(va_c, w_f, h_f)
            em = _eval_rows_with_weights(va_m, w_f, h_f)
            oof_c_ok += round(ec["exact"] * ec["n"])
            oof_m_ok += round(em["exact"] * em["n"])
            oof_t_c += round(ec["tiny_b5c"] * ec["n"])
            oof_t_m += round(em["tiny_b5c"] * em["n"])
            oof_c_w += ec["wins"]
            oof_c_s += ec["steals"]
            oof_m_w += em["wins"]
            oof_m_s += em["steals"]

        # Zero-shot cross-domain transfer
        w_c, h_c = _fit_linear_listwise(rc, l2=l2_val, steal_penalty=args.steal_penalty)
        w_m, h_m = _fit_linear_listwise(rm, l2=l2_val, steal_penalty=args.steal_penalty)
        xf_c2m = _eval_rows_with_weights(rm, w_c, h_c)
        xf_m2c = _eval_rows_with_weights(rc, w_m, h_m)

        # Full locked fit
        w_full, h_full = _fit_linear_listwise(all_rows, l2=l2_val, steal_penalty=args.steal_penalty)

        # Cascade tau sweep using OOF fold weights (strictly leak-free!)
        cascade_oof = {}
        for tau in (2.0, 2.5, 3.0, 3.5):
            cc_ok = cm_ok = cc_w = cc_s = cm_w = cm_s = cc_inv = cm_inv = 0
            for f in range(5):
                w_f, h_f = fold_ws[f]
                va_c = [all_rows[i] for i in range(n_c) if folds[i] == f]
                va_m = [all_rows[i] for i in range(n_c, len(all_rows)) if folds[i] == f]
                ec = _eval_rows_with_weights(va_c, w_f, h_f, tau_gate=tau)
                em = _eval_rows_with_weights(va_m, w_f, h_f, tau_gate=tau)
                cc_ok += round(ec["exact"] * ec["n"])
                cm_ok += round(em["exact"] * em["n"])
                cc_w += ec["wins"]; cc_s += ec["steals"]
                cm_w += em["wins"]; cm_s += em["steals"]
                cc_inv += round(ec["invoked_frac"] * ec["n"])
                cm_inv += round(em["invoked_frac"] * em["n"])
            cascade_oof[f"tau_{tau}"] = {
                "oof_crohme": cc_ok / n_c,
                "oof_mw": cm_ok / len(rm),
                "oof_avg": 0.5 * (cc_ok / n_c + cm_ok / len(rm)),
                "crohme_ws": [cc_w, cc_s],
                "mw_ws": [cm_w, cm_s],
                "invoked_crohme": cc_inv / n_c,
                "invoked_mw": cm_inv / len(rm),
            }

        res = {
            "pool_mode": pool_mode,
            "l2": l2_val,
            "tiny_crohme": oof_t_c / n_c,
            "tiny_mw": oof_t_m / len(rm),
            "oof_crohme": oof_c_ok / n_c,
            "oof_mw": oof_m_ok / len(rm),
            "oof_avg": 0.5 * (oof_c_ok / n_c + oof_m_ok / len(rm)),
            "oof_crohme_ws": [oof_c_w, oof_c_s],
            "oof_mw_ws": [oof_m_w, oof_m_s],
            "xfer_mw_to_crohme": xf_m2c["exact"],
            "xfer_mw_to_crohme_ws": [xf_m2c["wins"], xf_m2c["steals"]],
            "xfer_crohme_to_mw": xf_c2m["exact"],
            "xfer_crohme_to_mw_ws": [xf_c2m["wins"], xf_c2m["steals"]],
            "cascade_oof": cascade_oof,
            "full_weights": {name: float(val) for name, val in zip(FEATURE_NAMES_2BACKBONE, w_full)},
            "full_hysteresis": float(h_full),
        }
        results[mode_name] = res
        print(
            f"[{mode_name}] OOF: C={res['oof_crohme']*100:.2f}% ({oof_c_w}W/{oof_c_s}S, {(res['oof_crohme']-res['tiny_crohme'])*100:+.2f}pp) | "
            f"MW={res['oof_mw']*100:.2f}% ({oof_m_w}W/{oof_m_s}S, {(res['oof_mw']-res['tiny_mw'])*100:+.2f}pp) | "
            f"Avg={res['oof_avg']*100:.2f}% | "
            f"XFER: M->C={xf_m2c['exact']*100:.2f}% ({xf_m2c['wins']}W/{xf_m2c['steals']}S), "
            f"C->M={xf_c2m['exact']*100:.2f}% ({xf_c2m['wins']}W/{xf_c2m['steals']}S) | h={h_full}",
            flush=True,
        )
        for tk, cv in cascade_oof.items():
            print(
                f"   cascade {tk}: C={cv['oof_crohme']*100:.2f}% ({cv['crohme_ws'][0]}W/{cv['crohme_ws'][1]}S, inv={cv['invoked_crohme']*100:.1f}%) | "
                f"MW={cv['oof_mw']*100:.2f}% ({cv['mw_ws'][0]}W/{cv['mw_ws'][1]}S, inv={cv['invoked_mw']*100:.1f}%) | "
                f"Avg={cv['oof_avg']*100:.2f}%",
                flush=True,
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[2bb] Saved locked-val OOF ablations & weights to {args.output_json}", flush=True)


def cmd_eval_test(args: argparse.Namespace) -> None:
    """One-shot official test evaluation using strictly val-locked 2-backbone weights."""
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    locked = json.loads(args.weights_json.read_text(encoding="utf-8"))
    cfg_entry = locked[args.preset_key]
    w_vec = np.asarray([cfg_entry["full_weights"][n] for n in FEATURE_NAMES_2BACKBONE], dtype=np.float64)
    hyst = float(cfg_entry["full_hysteresis"])
    tau_gates: list[tuple[str, float | None]] = [("2bb_union", None)]
    for t in args.cascade_taus:
        tau_gates.append((f"2bb_cascade_tau{t:g}", float(t)))

    tiny_model, tok, ck_t = load_v3_checkpoint(args.tiny_checkpoint, device, use_ema=True)
    base_model, tok_b, ck_b = load_v3_checkpoint(args.base_checkpoint, device, use_ema=True)
    assert tok.to_dict() == tok_b.to_dict()

    crohme = _load_crohme_test(args.crohme_dir) if {"crohme2019", "crohme2023"} & set(args.datasets) else None
    args.output_dir.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, dict[str, Any]] = {}
    for pname, tau in tau_gates:
        payloads[pname] = {
            "checkpoint": f"{args.tiny_checkpoint.resolve()} + {args.base_checkpoint.resolve()}",
            "tiny_sha256": sha256_file(args.tiny_checkpoint),
            "base_sha256": sha256_file(args.base_checkpoint),
            "split": "test",
            "mode": "bimodal_2backbone",
            "rerank_preset": pname,
            "weights_preset_key": args.preset_key,
            "rerank_hysteresis": hyst,
            "cascade_tau_b5c": tau,
            "standardizers": ["ink-standard-v2", "ink-standard-v3"],
            "datasets": {},
        }
    # Also save standalone Base B5c predictions for diagnostic comparison
    payloads["base_b5c_union"] = {
        "checkpoint": str(args.base_checkpoint.resolve()),
        "base_sha256": sha256_file(args.base_checkpoint),
        "split": "test",
        "mode": "bimodal",
        "rerank_preset": "base_b5c_union",
        "standardizers": ["ink-standard-v2", "ink-standard-v3"],
        "datasets": {},
    }

    for ds_arg in args.datasets:
        is_mw = ds_arg == "mathwriting"
        if ds_arg == "crohme2019":
            ds_key, rows = "CROHME2019_test", crohme["CROHME2019_test"]
        elif ds_arg == "crohme2023":
            ds_key, rows = "CROHME2023_test", crohme["CROHME2023_test"]
        elif ds_arg == "mathwriting":
            ds_key, rows = "mathwriting", _load_mathwriting_test(args.mathwriting_dir)
        else:
            raise ValueError(f"Unsupported dataset: {ds_arg}")

        t0 = time.perf_counter()
        raw_cached = _collect_dataset_2backbone(tiny_model, base_model, tok, rows, device, batch_size=args.batch_size)
        dt = time.perf_counter() - t0

        # Score each preset
        preds_by_p: dict[str, list[dict[str, Any]]] = {p: [] for p in payloads}
        exits_by_p: dict[str, int] = {p: 0 for p in payloads}

        for row in raw_cached:
            cands = row["candidates"]
            idxs = list(range(len(cands)))
            t_bi5 = [i for i in idxs if "t_bi5" in cands[i]["sources"]] or idxs
            b_bi5 = [i for i in idxs if "b_bi5" in cands[i]["sources"]] or idxs
            t_anc = max(t_bi5, key=lambda i: _score_sum(cands[i]["scores"]["t_bi_l2r"], 0.6))
            b_anc = max(b_bi5, key=lambda i: _score_sum(cands[i]["scores"]["b_bi_l2r"], 0.6))
            X_rel, t_pick_k, t_tau, b_pick_k = build_2backbone_features(cands, idxs, t_anc, b_anc)
            scores = X_rel @ w_vec
            order = sorted(range(len(idxs)), key=lambda k: float(scores[k]), reverse=True)
            best_k = order[0]

            # Standalone Base B5c
            preds_by_p["base_b5c_union"].append({
                "id": row["id"],
                "target": row["target"],
                "prediction": cands[idxs[b_pick_k]]["text"],
                "l2r_prediction": cands[b_anc]["text"],
                "beam_predictions": [cands[idxs[b_pick_k]]["text"]],
                "terminated": bool(cands[idxs[b_pick_k]]["terminated"]),
            })

            for pname, tau in tau_gates:
                if tau is not None and t_tau > tau:
                    pick_k = t_pick_k
                    exits_by_p[pname] += 1
                else:
                    pick_k = best_k if float(scores[best_k] - scores[t_pick_k]) > hyst else t_pick_k
                ordered_texts = [cands[idxs[pick_k]]["text"]] + [cands[idxs[k]]["text"] for k in order if k != pick_k]
                preds_by_p[pname].append({
                    "id": row["id"],
                    "target": row["target"],
                    "prediction": cands[idxs[pick_k]]["text"],
                    "l2r_prediction": cands[t_anc]["text"],
                    "beam_predictions": ordered_texts,
                    "terminated": bool(cands[idxs[pick_k]]["terminated"]),
                })

        for pname in payloads:
            preds = preds_by_p[pname]
            m = score_predictions_v3(preds, is_mathwriting=is_mw)
            m["early_exit_rate"] = exits_by_p[pname] / max(len(preds), 1)
            payloads[pname]["datasets"][ds_key] = {"examples": len(preds), "metrics": m, "predictions": preds}
            print(
                f"[{pname}] {ds_key} n={len(preds)} std_v2={m['std_v2_exact']*100:.2f}% std_v3={m['std_v3_exact']*100:.2f}% "
                f"oracle={m['oracle_k_std_v3_exact']*100:.2f}% cer_v3={m['std_v3_token_cer']:.4f} "
                f"exit={m['early_exit_rate']*100:.1f}% ({dt:.1f}s)",
                flush=True,
            )

    for pname, payload in payloads.items():
        out_p = args.output_dir / f"v3_{pname}.json"
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summ = {k: v for k, v in payload.items() if k != "datasets"}
        summ["datasets"] = {k: v["metrics"] for k, v in payload["datasets"].items()}
        out_p.with_name(out_p.stem + "_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"[2bb] Saved official test predictions to {args.output_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="InkTeX v3 2-Backbone Cascade-Gated Reranker")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("build-val-cache")
    p1.add_argument("--tiny-checkpoint", type=Path, required=True)
    p1.add_argument("--base-checkpoint", type=Path, required=True)
    p1.add_argument("--shards-dir", type=Path, default=DEFAULT_OUTPUT_V3)
    p1.add_argument("--output", type=Path, required=True)
    p1.add_argument("--batch-size", type=int, default=12)
    p1.add_argument("--device", default=None)

    p2 = sub.add_parser("fit-val")
    p2.add_argument("--val-cache", type=Path, required=True)
    p2.add_argument("--output-json", type=Path, required=True)
    p2.add_argument("--steal-penalty", type=float, default=1.25)

    p3 = sub.add_parser("eval-test")
    p3.add_argument("--tiny-checkpoint", type=Path, required=True)
    p3.add_argument("--base-checkpoint", type=Path, required=True)
    p3.add_argument("--weights-json", type=Path, required=True)
    p3.add_argument("--preset-key", default="m2_union_l2_5")
    p3.add_argument("--cascade-taus", type=float, nargs="*", default=[2.5, 3.0])
    p3.add_argument("--datasets", nargs="+", default=["crohme2019", "crohme2023", "mathwriting"])
    p3.add_argument("--output-dir", type=Path, required=True)
    p3.add_argument("--crohme-dir", type=Path, default=DEFAULT_CROHME)
    p3.add_argument("--mathwriting-dir", type=Path, default=DEFAULT_MATHWRITING)
    p3.add_argument("--batch-size", type=int, default=12)
    p3.add_argument("--device", default=None)

    args = p.parse_args()
    if args.cmd == "build-val-cache":
        cmd_build_val_cache(args)
    elif args.cmd == "fit-val":
        cmd_fit_val(args)
    elif args.cmd == "eval-test":
        cmd_eval_test(args)


if __name__ == "__main__":
    main()
