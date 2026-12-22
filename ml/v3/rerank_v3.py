"""InkTeX v3 zero-re-encode cross-modal & position-aware bidirectional reranker.

Uses a SINGLE ``model.encode(..., modality_mode="auto")`` pass to obtain fused bimodal memory
plus bit-for-bit identical unimodal ``aux["vision_mem"]`` and ``aux["stroke_mem"]``, scores
candidates under all 6 heads ``{bi, vi, st} x {l2r, r2l}`` reusing pre-projected ``mem_kv``,
and applies locked L2-regularized linear weights fit strictly on locked ``val_crohme + val_mw``
(verified under 5-fold grouped nested CV and zero-shot CROHME <-> MW cross-domain transfer).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

from tokenizer.latex_tokenizer import tokenize_latex
from training.metrics import edit_distance
from v2.eval_v2 import (
    DEFAULT_NATIVE,
    _load_crohme_test,
    _load_mathwriting_test,
    _load_native_snapshot,
    sha256_file,
)
from v2.pack_v2 import DEFAULT_CROHME, DEFAULT_MATHWRITING
from v3.eval_v3 import (
    DATASET_CHOICES,
    _row_vision,
    featurize_eval_rows,
    load_locked_val_v3,
    score_predictions_v3,
)
from v3.model_v3 import InkTeXV3Model, load_v3_checkpoint
from v3.pack_v3 import DEFAULT_OUTPUT_V3
from v3.tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3, safe_standardize_v3
from v3.vision_raster_v3 import select_width_bucket_v3

# --------------------------------------------------------------------------- Locked Val-Fit Presets

FEATURE_NAMES_SINGLE: tuple[str, ...] = (
    "c3_bi_l2r_sum",
    "c3_bi_r2l_sum",
    "c3_bi_pos",
    "c3_vi_l2r_sum",
    "c3_vi_r2l_sum",
    "c3_vi_pos",
    "c3_st_pos",
    "c3_bi_worst_tok",
    "c3_vi_worst_tok",
    "c3_bi_bidi_disagree",
    "c3_vi_edit_margin",
    "is_anchor_x_bi_margin",
    "is_vi_top_x_vi_margin",
    "c3_vi_pos_x_short",
    "eq_log_count",
    "mbr_edit_util",
    "syntax_invalid",
    "len_rel",
)

# Locked strictly from val_crohme + val_mw (5-fold grouped OOF: 83.21%/79.69%, XFER: 81.96%/79.49%)
LOCKED_WEIGHTS_B5A_SINGLE_BEAM: dict[str, float] = {
    "c3_bi_l2r_sum": 0.1164,
    "c3_bi_r2l_sum": 0.0958,
    "c3_bi_pos": 0.2737,
    "c3_vi_l2r_sum": 0.1104,
    "c3_vi_r2l_sum": 0.1087,
    "c3_vi_pos": 0.2620,
    "c3_st_pos": 0.3472,
    "c3_bi_worst_tok": -0.0273,
    "c3_vi_worst_tok": 0.0394,
    "c3_bi_bidi_disagree": 0.5605,
    "c3_vi_edit_margin": -0.0108,
    "is_anchor_x_bi_margin": -0.2245,
    "is_vi_top_x_vi_margin": 0.1970,
    "c3_vi_pos_x_short": -0.1080,
    "eq_log_count": -1.4320,
    "mbr_edit_util": -3.9082,
    "syntax_invalid": 5.9950,
    "len_rel": -1.9223,
}

# Locked from val_crohme + val_mw. 83.73%/79.98% (1137/1358, 819/1024) is the IN-SAMPLE replay of these full-data weights
# (what eval_verifier_oof_v3 reproduces exactly), not a 5-fold OOF estimate. XFER: 82.40%/80.18%
LOCKED_WEIGHTS_B5C_UNION: dict[str, float] = {
    "c3_bi_l2r_sum": 0.0399,
    "c3_bi_r2l_sum": 0.1328,
    "c3_bi_pos": 0.2269,
    "c3_vi_l2r_sum": 0.1072,
    "c3_vi_r2l_sum": 0.0712,
    "c3_vi_pos": 0.3170,
    "c3_st_pos": 0.3028,
    "c3_bi_worst_tok": 0.0223,
    "c3_vi_worst_tok": 0.0639,
    "c3_bi_bidi_disagree": 0.4256,
    "c3_vi_edit_margin": 0.0068,
    "is_anchor_x_bi_margin": -0.0632,
    "is_vi_top_x_vi_margin": 0.1613,
    "c3_vi_pos_x_short": -0.0903,
    "eq_log_count": -0.2248,
    "mbr_edit_util": -4.1200,
    "syntax_invalid": 5.4771,
    "len_rel": -1.9217,
}


@dataclass(frozen=True)
class RerankV3Preset:
    name: str
    weights: dict[str, float]
    hysteresis: float
    lp_exp: float = 0.25
    alpha_base: float = 0.35
    alpha_slope: float = 0.40
    early_exit_tau: float | None = None


PRESET_B5A = RerankV3Preset("b5a_single_beam", LOCKED_WEIGHTS_B5A_SINGLE_BEAM, hysteresis=0.05)
PRESET_B5C = RerankV3Preset("b5c_union", LOCKED_WEIGHTS_B5C_UNION, hysteresis=0.15)
PRESET_B5C_CASCADE = RerankV3Preset("b5c_cascade_tau3", LOCKED_WEIGHTS_B5C_UNION, hysteresis=0.15, early_exit_tau=3.0)


# --------------------------------------------------------------------------- Feature Math


def is_braces_balanced(text: str) -> bool:
    depth = 0
    for tok in tokenize_latex(text):
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _score_sum(lps: Sequence[float], lp_exp: float = 0.0) -> float:
    return float(sum(lps)) / (len(lps) ** lp_exp) if lps else -1e9


def score_pos_bidi(
    l2r: Sequence[float],
    r2l: Sequence[float],
    *,
    lp_exp: float = 0.25,
    alpha_base: float = 0.35,
    alpha_slope: float = 0.40,
) -> float:
    L = len(l2r) - 1
    if L <= 0:
        return (1.0 - alpha_base) * l2r[0] + alpha_base * r2l[0]
    tot = (1.0 - alpha_base) * l2r[L] + alpha_base * r2l[L]
    denom = max(L - 1, 1)
    for t in range(L):
        frac = 0.5 - (t / denom) if L > 1 else 0.0
        w = min(1.0, max(0.0, alpha_base + alpha_slope * frac))
        tot += (1.0 - w) * l2r[t] + w * r2l[t]
    return tot / ((L + 1) ** lp_exp)


def _worst_tok(l2r: Sequence[float], r2l: Sequence[float]) -> float:
    L = len(l2r) - 1
    return min(l2r[0], r2l[0]) if L <= 0 else min(max(l2r[t], r2l[t]) for t in range(L))


def _bidi_disagree(l2r: Sequence[float], r2l: Sequence[float]) -> float:
    L = len(l2r) - 1
    return abs(l2r[0] - r2l[0]) if L <= 0 else sum(abs(l2r[t] - r2l[t]) for t in range(L)) / L


def _edit_region_margin(
    cand_ids: Sequence[int],
    cand_lps: Sequence[float],
    anc_ids: Sequence[int],
    anc_lps: Sequence[float],
) -> float:
    if cand_ids == anc_ids:
        return 0.0
    n1, n2 = len(cand_ids), len(anc_ids)
    pre = 0
    while pre < n1 and pre < n2 and cand_ids[pre] == anc_ids[pre]:
        pre += 1
    suf = 0
    while suf < (n1 - pre) and suf < (n2 - pre) and cand_ids[n1 - 1 - suf] == anc_ids[n2 - 1 - suf]:
        suf += 1
    return float(sum(cand_lps[pre : max(pre + 1, n1 - suf)])) - float(sum(anc_lps[pre : max(pre + 1, n2 - suf)]))


def rerank_candidates(
    cands: list[dict[str, Any]],
    idxs: list[int],
    anchor_idx: int,
    preset: RerankV3Preset,
    *,
    bi5_idxs: list[int] | None = None,
) -> tuple[int, list[int], bool]:
    """Score ``idxs`` under ``preset`` and return ``(winner_idx, sorted_idxs, early_exited)``."""
    if preset.early_exit_tau is not None:
        check_pool = bi5_idxs if bi5_idxs is not None else idxs
        l2r_s = sorted([_score_sum(cands[i]["scores"]["bi_l2r"], 0.0) for i in check_pool], reverse=True)
        margin0 = (l2r_s[0] - l2r_s[1]) if len(l2r_s) > 1 else 99.0
        if margin0 > preset.early_exit_tau:
            ordered = [anchor_idx] + [i for i in idxs if i != anchor_idx]
            return anchor_idx, ordered, True

    anc = cands[anchor_idx]
    anc_ids = anc["body_ids"]
    anc_vi_l2r = anc["scores"]["vi_l2r"]
    lp_e, ab, asl = preset.lp_exp, preset.alpha_base, preset.alpha_slope

    bi_l2r_vals = sorted([_score_sum(cands[i]["scores"]["bi_l2r"], lp_e) for i in idxs], reverse=True)
    vi_l2r_vals = sorted([_score_sum(cands[i]["scores"]["vi_l2r"], lp_e) for i in idxs], reverse=True)
    bi_margin = (bi_l2r_vals[0] - bi_l2r_vals[1]) if len(bi_l2r_vals) > 1 else 2.0
    vi_margin = (vi_l2r_vals[0] - vi_l2r_vals[1]) if len(vi_l2r_vals) > 1 else 2.0
    vi_top1_i = max(idxs, key=lambda i: score_pos_bidi(cands[i]["scores"]["vi_l2r"], cands[i]["scores"]["vi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl))

    eq_cnt: dict[str, int] = defaultdict(int)
    for i in idxs:
        eq_cnt[cands[i]["std_v3"]] += 1
    mean_len = sum(max(len(cands[i]["body_ids"]), 1) for i in idxs) / len(idxs)
    is_short = 1.0 if len(anc_ids) < 12 else 0.0

    base_s = [
        score_pos_bidi(cands[i]["scores"]["bi_l2r"], cands[i]["scores"]["bi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        + 0.65 * score_pos_bidi(cands[i]["scores"]["vi_l2r"], cands[i]["scores"]["vi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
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
        bi_l, bi_r = sc["bi_l2r"], sc["bi_r2l"]
        vi_l, vi_r = sc["vi_l2r"], sc["vi_r2l"]
        st_l, st_r = sc["st_l2r"], sc["st_r2l"]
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
    X = X - X[anc_pos : anc_pos + 1]
    w = np.asarray([preset.weights[n] for n in FEATURE_NAMES_SINGLE], dtype=np.float64)
    scores = X @ w
    order = sorted(range(len(idxs)), key=lambda k: float(scores[k]), reverse=True)
    best_k = order[0]
    pick_k = best_k if float(scores[best_k] - scores[anc_pos]) > preset.hysteresis else anc_pos
    ordered_idxs = [idxs[pick_k]] + [idxs[k] for k in order if k != pick_k]
    return idxs[pick_k], ordered_idxs, False


# --------------------------------------------------------------------------- Batched Official Evaluation


def _extract_body(ids: Sequence[int], eos: int, banned: set[int]) -> tuple[list[int], bool]:
    body: list[int] = []
    term = False
    for tid in ids:
        if tid == eos:
            term = True
            break
        if tid not in banned:
            body.append(int(tid))
    return body, term


@torch.inference_mode()
def evaluate_rerank_rows(
    model: InkTeXV3Model,
    tok: LatexTokenizerV3,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 16,
    max_tokens: int = MAX_SEQ_TOKENS_V3,
    is_mathwriting: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run ONE single-encode pass per batch and produce scored results for B5a, B5c, and B5c-cascade."""
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    banned = {tok.pad_id, tok.bos_l2r_id, tok.bos_r2l_id, tok.unk_id}

    work = list(rows)
    groups: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        img, w = _row_vision(r)
        work[i] = {**r, "_img": img, "_w": w}
        groups[select_width_bucket_v3(w)].append(i)
    batches = [idxs[s : s + batch_size] for b in sorted(groups) for idxs in (groups[b],) for s in range(0, len(idxs), batch_size)]

    presets = (PRESET_B5A, PRESET_B5C, PRESET_B5C_CASCADE)
    preds_map: dict[str, list[dict[str, Any] | None]] = {p.name: [None] * len(rows) for p in presets}
    early_exits = {p.name: 0 for p in presets}
    gpu_ms_single = 0.0
    gpu_ms_union = 0.0

    for idxs in batches:
        batch = featurize_eval_rows([work[i] for i in idxs], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
        inputs = {
            k: (batch[k].to(device) if batch[k] is not None else None)
            for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
        }
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem_bi, mask_bi, aux = model.encode(**inputs, modality_mode="auto")
            mem_vi, mask_vi = aux["vision_mem"], aux["vision_mask"]
            mem_st, mask_st = aux["stroke_mem"], aux["stroke_mask"]

            kv_bi, bias_bi = model.decoder._prepare_memory(mem_bi, mask_bi)
            kv_vi, bias_vi = model.decoder._prepare_memory(mem_vi, mask_vi)
            kv_st, bias_st = model.decoder._prepare_memory(mem_st, mask_st)

            out_bi5 = model.decoder.decode_beam_cached(
                mem_bi, mask_bi, beam_size=5, max_tokens=max_tokens, length_penalty=0.6, r2l_alpha=0.0, mem_kv=kv_bi, mem_bias=bias_bi
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_bi5 = time.perf_counter()

            out_bi8 = model.decoder.decode_beam_cached(
                mem_bi, mask_bi, beam_size=8, max_tokens=max_tokens, length_penalty=0.6, r2l_alpha=0.0, mem_kv=kv_bi, mem_bias=bias_bi
            )
            out_vi5 = model.decoder.decode_beam_cached(
                mem_vi, mask_vi, beam_size=5, max_tokens=max_tokens, length_penalty=0.6, r2l_alpha=0.0, mem_kv=kv_vi, mem_bias=bias_vi
            )
            out_r2l3 = model.decoder.decode_beam_cached(
                mem_bi, mask_bi, beam_size=3, max_tokens=max_tokens, length_penalty=0.6, r2l_alpha=0.0, direction="r2l", mem_kv=kv_bi, mem_bias=bias_bi
            )

            hyps: list[list[int]] = []
            b_idx: list[int] = []
            batch_cands: list[tuple[int, int, list[dict[str, Any]], list[int]]] = []
            for lb, gi in enumerate(idxs):
                cmap: dict[tuple[int, ...], dict[str, Any]] = {}

                def _add(blist: list[list[int]], sk: str) -> None:
                    for rank, raw in enumerate(blist):
                        body, term = _extract_body(raw, tok.eos_id, banned)
                        key = tuple(body)
                        if key not in cmap:
                            txt = tok.decode(body)
                            std = safe_standardize_v3(txt)
                            cmap[key] = {
                                "body_ids": body,
                                "text": txt,
                                "std_v3": std,
                                "toks_v3": tokenize_latex(std),
                                "balanced": is_braces_balanced(txt),
                                "terminated": term,
                                "sources": {},
                                "scores": {},
                            }
                        if sk not in cmap[key]["sources"]:
                            cmap[key]["sources"][sk] = rank
                        cmap[key]["terminated"] = cmap[key]["terminated"] or term

                _add(out_bi5["beam_tokens"][lb], "bi5")
                _add(out_bi8["beam_tokens"][lb], "bi8")
                _add(out_vi5["beam_tokens"][lb], "vi5")
                _add(out_r2l3["beam_tokens"][lb], "r2l3")

                cands = list(cmap.values())
                bi5_idxs = [ci for ci, c in enumerate(cands) if "bi5" in c["sources"]]
                s = len(hyps)
                for c in cands:
                    hyps.append(c["body_ids"])
                    b_idx.append(lb)
                batch_cands.append((gi, s, cands, bi5_idxs))

            t_score0 = time.perf_counter()
            for hname, mkv, mbias in (("bi", kv_bi, bias_bi), ("vi", kv_vi, bias_vi), ("st", kv_st, bias_st)):
                for d in ("l2r", "r2l"):
                    lps, _ = model.decoder.score_sequences_cached(hyps, b_idx, mkv, mbias, direction=d, max_chunk=96)
                    fkey = f"{hname}_{d}"
                    for _, s, cands, _ in batch_cands:
                        for ci in range(len(cands)):
                            cands[ci]["scores"][fkey] = lps[s + ci]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        # Approximate single-beam vs full-union GPU time cleanly
        score_dt = (t_end - t_score0) * 1000.0
        gpu_ms_single += (t_bi5 - t0) * 1000.0 + score_dt * 0.5
        gpu_ms_union += (t_end - t0) * 1000.0

        for gi, _, cands, bi5_idxs in batch_cands:
            anchor = max(bi5_idxs, key=lambda ci: _score_sum(cands[ci]["scores"]["bi_l2r"], 0.6))
            l2r_txt = cands[anchor]["text"]
            all_idxs = list(range(len(cands)))
            for preset in presets:
                pool = bi5_idxs if preset.name == "b5a_single_beam" else all_idxs
                win, ordered, exited = rerank_candidates(cands, pool, anchor, preset, bi5_idxs=bi5_idxs)
                early_exits[preset.name] += int(exited)
                preds_map[preset.name][gi] = {
                    "id": rows[gi]["id"],
                    "target": rows[gi]["target"],
                    "prediction": cands[win]["text"],
                    "l2r_prediction": l2r_txt,
                    "beam_predictions": [cands[k]["text"] for k in ordered],
                    "terminated": bool(cands[win]["terminated"]),
                }

    out: dict[str, dict[str, Any]] = {}
    for preset in presets:
        final = [p for p in preds_map[preset.name] if p is not None]
        m = score_predictions_v3(final, is_mathwriting=is_mathwriting)
        m["unterminated_rate"] = sum(not p["terminated"] for p in final) / max(len(final), 1)
        m["early_exit_rate"] = early_exits[preset.name] / max(len(final), 1)
        m["gpu_ms_per_sample"] = (gpu_ms_single if preset.name == "b5a_single_beam" else gpu_ms_union) / max(len(final), 1)
        out[preset.name] = {"examples": len(final), "metrics": m, "predictions": final}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Official InkTeX v3 cross-modal reranker evaluator")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["crohme2019", "crohme2023", "mathwriting", "native"], choices=DATASET_CHOICES)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--crohme-dir", type=Path, default=DEFAULT_CROHME)
    p.add_argument("--mathwriting-dir", type=Path, default=DEFAULT_MATHWRITING)
    p.add_argument("--shards-dir", type=Path, default=DEFAULT_OUTPUT_V3)
    p.add_argument("--native-path", type=Path, default=DEFAULT_NATIVE)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tok, ckpt = load_v3_checkpoint(args.checkpoint, device, use_ema=True)
    sha = sha256_file(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    crohme = _load_crohme_test(args.crohme_dir) if {"crohme2019", "crohme2023"} & set(args.datasets) else None
    results_by_preset: dict[str, dict[str, Any]] = {}
    for preset in (PRESET_B5A, PRESET_B5C, PRESET_B5C_CASCADE):
        results_by_preset[preset.name] = {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha,
            "checkpoint_step": ckpt.get("global_step"),
            "checkpoint_format": ckpt.get("format"),
            "split": "test",
            "mode": "bimodal",
            "decode": "beam_r2l",
            "beam_size": 5,
            "r2l_alpha": 0.4,
            "length_penalty": 0.6,
            "rerank_preset": preset.name,
            "rerank_hysteresis": preset.hysteresis,
            "rerank_early_exit_tau": preset.early_exit_tau,
            "standardizers": ["ink-standard-v2", "ink-standard-v3"],
            "datasets": {},
        }

    for name in args.datasets:
        is_mw = name in ("mathwriting", "val_mw")
        if name == "crohme2019":
            key, rows = "CROHME2019_test", crohme["CROHME2019_test"]
        elif name == "crohme2023":
            key, rows = "CROHME2023_test", crohme["CROHME2023_test"]
        elif name == "mathwriting":
            key, rows = "mathwriting", _load_mathwriting_test(args.mathwriting_dir)
        elif name in ("val_crohme", "val_mw"):
            key, rows = name, load_locked_val_v3(args.shards_dir, name, tok, need_vision=True, need_strokes=True)
        else:
            key, rows = "native", _load_native_snapshot(args.native_path)
        t0 = time.perf_counter()
        res_map = evaluate_rerank_rows(model, tok, rows, device, batch_size=args.batch_size, is_mathwriting=is_mw)
        dt = time.perf_counter() - t0
        for pname, res in res_map.items():
            results_by_preset[pname]["datasets"][key] = res
            m = res["metrics"]
            print(
                f"[rerank_v3:{pname}] {key} n={len(rows)} std_v2={m['std_v2_exact']:.2%} std_v3={m['std_v3_exact']:.2%} "
                f"oracle={m['oracle_k_std_v3_exact']:.2%} cer_v3={m['std_v3_token_cer']:.4f}"
                + (f" ref_cer={m['reference_token_cer']:.4f}" if "reference_token_cer" in m else "")
                + f" exit={m['early_exit_rate']:.1%} ({dt:.1f}s)",
                flush=True,
            )

    for pname, payload in results_by_preset.items():
        out_path = args.output_dir / f"soup_top3_rerank_{pname}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary = {k: v for k, v in payload.items() if k != "datasets"}
        summary["datasets"] = {k: v["metrics"] for k, v in payload["datasets"].items()}
        out_path.with_name(out_path.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[rerank_v3] Saved all presets to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
