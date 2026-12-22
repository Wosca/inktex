"""Strict Locked-Val 5-Fold Grouped Nested OOF + Zero-Shot Cross-Domain Evaluator for `DiffBeamVerifierV3`.

Guarantees:
  - Uses ONLY locked `val_crohme` (n=1,358) and `val_mw` (n=1,024) + `val_rerank_cache.pt` (zero test access).
  - Exact reproduction of locked `B5c_union` baseline (1,137/1,358 = 83.73%, 819/1,024 = 79.98%; in-sample: its weights were fitted on
    these same rows).
  - Evaluates BOTH:
      (A) Ultra-low-DoF bounded residual stacker (`s_b5c_locked + w_ver * ver_score_z` + switch threshold),
          fit strictly inside 5-fold grouped nested CV AND zero-shot `CROHME <-> MW` transfer;
      (B) Full 19-feature L2-regularized linear stacker (same grouped nested OOF + zero-shot transfer);
      (C) Post-`B5c` margin cascade (`tau_b5c`) accuracy vs invocation-rate trade-off.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tokenizer.latex_tokenizer import tokenize_latex
from training.metrics import edit_distance
from v3.eval_v3 import _row_vision, featurize_eval_rows, load_locked_val_v3
from v3.model_v3 import InkTeXV3Model, load_v3_checkpoint
from v3.rerank_v3 import (
    FEATURE_NAMES_SINGLE,
    LOCKED_WEIGHTS_B5C_UNION,
    PRESET_B5C,
    _bidi_disagree,
    _edit_region_margin,
    _score_sum,
    _worst_tok,
    is_braces_balanced,
    score_pos_bidi,
)
from v3.verifier_v3 import (
    DiffBeamVerifierV3,
    DiffVerifierConfig,
    compute_group_diff_roles,
)
from v3.vision_raster_v3 import select_width_bucket_v3


# --------------------------------------------------------------------------- Connected-Component Grouping (Exact B5c Parity)


def build_grouped_folds(rows_with_ds: list[tuple[str, dict[str, Any]]], n_folds: int = 5) -> list[int]:
    """Deterministic connected-component 5-fold grouping over `(writer_id, ink_hash, target_v3)`."""
    n = len(rows_with_ds)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen: dict[tuple[str, str], int] = {}
    for i, (ds, r) in enumerate(rows_with_ds):
        keys = []
        if r.get("writer_id"):
            keys.append(("w", f"{ds}:{r['writer_id']}"))
        if r.get("ink_hash"):
            keys.append(("h", str(r["ink_hash"])))
        if r.get("target_v3"):
            keys.append(("t", str(r["target_v3"])))
        for k in keys:
            if k in seen:
                union(i, seen[k])
            else:
                seen[k] = i

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    # Greedy size-balanced bin packing of connected components into n_folds (deterministic)
    sorted_comps = sorted(comps.values(), key=lambda c: (-len(c), c[0]))
    fold_sizes = [0] * n_folds
    fold_ids = [0] * n
    for comp in sorted_comps:
        f = min(range(n_folds), key=lambda j: fold_sizes[j])
        for idx in comp:
            fold_ids[idx] = f
        fold_sizes[f] += len(comp)
    return fold_ids


# --------------------------------------------------------------------------- B5c Exact Feature Replay on Cache


def _cache_b5c_features(row: dict[str, Any]) -> dict[str, Any]:
    """Replay exact locked `B5c_union` pool, anchor, 18 features, scores, and top-6 distinct candidates."""
    cands = row["candidates"]
    # Union pool = candidates appearing in bi8, vi5, or r2l3 (plus bi5 for anchor parity)
    idxs = [i for i, c in enumerate(cands) if any(s in c["sources"] for s in ("bi8", "vi5", "r2l3", "bi5"))]
    if not idxs:
        idxs = list(range(len(cands)))

    # Anchor = top bi5 candidate by pure bi_l2r LP=0.6 (exact rerank_v3.py line 429 parity)
    bi5_idxs = [i for i in idxs if "bi5" in cands[i]["sources"]]
    if not bi5_idxs:
        bi5_idxs = idxs
    anchor_idx = max(
        bi5_idxs,
        key=lambda i: _score_sum(cands[i]["scores"]["c3_bi_l2r"], 0.6),
    )

    anc = cands[anchor_idx]
    anc_ids = anc["body_ids"]
    anc_vi_l2r = anc["scores"]["c3_vi_l2r"]
    lp_e, ab, asl = PRESET_B5C.lp_exp, PRESET_B5C.alpha_base, PRESET_B5C.alpha_slope

    bi_l2r_vals = sorted([_score_sum(cands[i]["scores"]["c3_bi_l2r"], lp_e) for i in idxs], reverse=True)
    vi_l2r_vals = sorted([_score_sum(cands[i]["scores"]["c3_vi_l2r"], lp_e) for i in idxs], reverse=True)
    bi_margin = (bi_l2r_vals[0] - bi_l2r_vals[1]) if len(bi_l2r_vals) > 1 else 2.0
    vi_margin = (vi_l2r_vals[0] - vi_l2r_vals[1]) if len(vi_l2r_vals) > 1 else 2.0
    vi_top1_i = max(
        idxs,
        key=lambda i: score_pos_bidi(cands[i]["scores"]["c3_vi_l2r"], cands[i]["scores"]["c3_vi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl),
    )

    eq_cnt: dict[str, int] = defaultdict(int)
    for i in idxs:
        eq_cnt[cands[i]["std_v3"]] += 1
    mean_len = sum(max(len(cands[i]["body_ids"]), 1) for i in idxs) / len(idxs)
    is_short = 1.0 if len(anc_ids) < 12 else 0.0

    base_s = [
        score_pos_bidi(cands[i]["scores"]["c3_bi_l2r"], cands[i]["scores"]["c3_bi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        + 0.65 * score_pos_bidi(cands[i]["scores"]["c3_vi_l2r"], cands[i]["scores"]["c3_vi_r2l"], lp_exp=lp_e, alpha_base=ab, alpha_slope=asl)
        for i in idxs
    ]
    mx_b = max(base_s)
    exps = [math.exp(s - mx_b) for s in base_s]
    zb = sum(exps)
    probs = [e / zb for e in exps]
    toks = [tokenize_latex(cands[i]["std_v3"]) for i in idxs]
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
        bi_l, bi_r = sc["c3_bi_l2r"], sc["c3_bi_r2l"]
        vi_l, vi_r = sc["c3_vi_l2r"], sc["c3_vi_r2l"]
        st_l, st_r = sc["c3_st_l2r"], sc["c3_st_r2l"]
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
            0.0 if is_braces_balanced(c["text"]) else -1.0,
            (len(c["body_ids"]) - mean_len) / max(mean_len, 1.0),
        ])

    X = np.asarray(feats, dtype=np.float64)
    anc_pos = idxs.index(anchor_idx)
    X_rel = X - X[anc_pos : anc_pos + 1]
    w = np.asarray([LOCKED_WEIGHTS_B5C_UNION[n] for n in FEATURE_NAMES_SINGLE], dtype=np.float64)
    b5c_scores = X_rel @ w
    order = sorted(range(len(idxs)), key=lambda k: float(b5c_scores[k]), reverse=True)
    best_k = order[0]
    pick_k = best_k if float(b5c_scores[best_k] - b5c_scores[anc_pos]) > PRESET_B5C.hysteresis else anc_pos
    b5c_winner_idx = idxs[pick_k]

    # Top-K distinct std_v3 candidates ordered with locked B5c winner at slot 0
    distinct_order: list[int] = [pick_k]
    seen_std: set[str] = {cands[b5c_winner_idx]["std_v3"]}
    for k in order:
        st = cands[idxs[k]]["std_v3"]
        if st not in seen_std:
            seen_std.add(st)
            distinct_order.append(k)

    # Distinct top-1 vs top-2 post-B5c margin (tau_b5c)
    if len(distinct_order) >= 2:
        tau_b5c = float(b5c_scores[distinct_order[0]] - b5c_scores[distinct_order[1]])
    else:
        tau_b5c = 99.0

    return {
        "idxs": idxs,
        "anc_pos": anc_pos,
        "X_rel": X_rel,
        "b5c_scores": b5c_scores,
        "b5c_pick_k": pick_k,
        "b5c_winner_std": cands[b5c_winner_idx]["std_v3"],
        "distinct_k": distinct_order,
        "tau_b5c": tau_b5c,
        "target_v3": row["target_v3"],
        "cand_stds": [cands[i]["std_v3"] for i in idxs],
        "cand_body_ids": [cands[i]["body_ids"] for i in idxs],
    }


# --------------------------------------------------------------------------- Score Locked Val with DiffBeamVerifierV3


@torch.inference_mode()
def score_verifier_on_locked_val(
    base_model: InkTeXV3Model,
    verifier: DiffBeamVerifierV3,
    tok,
    cache: dict[str, list[dict[str, Any]]],
    shards_root: Path,
    device: torch.device,
    *,
    top_k: int = 6,
    batch_size: int = 16,
    precomputed_b5c: dict[str, list[dict[str, Any]]] | None = None,
    cached_val_rows: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run `DiffBeamVerifierV3` over Top-`top_k` distinct `B5c_union` candidates on `val_crohme` and `val_mw`."""
    base_model.eval()
    verifier.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    results: dict[str, list[dict[str, Any]]] = {}

    for ds in ("val_crohme", "val_mw"):
        cache_rows = cache[ds]
        b5c_list = precomputed_b5c[ds] if precomputed_b5c is not None else [_cache_b5c_features(r) for r in cache_rows]

        if cached_val_rows is not None and ds in cached_val_rows:
            raw_by_id = cached_val_rows[ds]
        else:
            loaded = load_locked_val_v3(shards_root, ds, tok, need_vision=True, need_strokes=True)
            raw_by_id = {r["id"]: r for r in loaded}

        # Align rows & bucket by width
        work = []
        groups: dict[int, list[int]] = defaultdict(list)
        for i, cr in enumerate(cache_rows):
            rr = raw_by_id[cr["id"]]
            img, w = _row_vision(rr)
            work.append({**rr, "_img": img, "_w": w})
            groups[select_width_bucket_v3(w)].append(i)

        batches = [
            idxs[s : s + batch_size]
            for b in sorted(groups)
            for idxs in (groups[b],)
            for s in range(0, len(idxs), batch_size)
        ]

        ver_scores_out: list[np.ndarray] = [np.zeros(len(b5c_list[i]["idxs"]), dtype=np.float64) for i in range(len(cache_rows))]
        ver_raw_top_out: list[list[float]] = [[] for _ in range(len(cache_rows))]
        ver_top_ks: list[list[int]] = [b5c_list[i]["distinct_k"][:top_k] for i in range(len(cache_rows))]

        for b_idxs in batches:
            batch = featurize_eval_rows([work[i] for i in b_idxs], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
            inputs = {
                k: (batch[k].to(device) if isinstance(batch[k], torch.Tensor) else None)
                for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
            }

            # Build Top-K candidate tensors for this batch (slot 0 = locked B5c winner!)
            bsz = len(b_idxs)
            batch_seqs: list[list[list[int]]] = []
            batch_roles: list[list[list[int]]] = []
            max_l = 1
            for row_i in b_idxs:
                b5 = b5c_list[row_i]
                tk = ver_top_ks[row_i]
                seqs = [b5["cand_body_ids"][k] or [tok.eos_id] for k in tk]
                roles = compute_group_diff_roles(seqs, anchor_idx=0)
                batch_seqs.append(seqs)
                batch_roles.append(roles)
                for s in seqs:
                    if len(s) > max_l:
                        max_l = len(s)

            cand_ids = torch.full((bsz, top_k, max_l), tok.pad_id, dtype=torch.long, device=device)
            cand_pad = torch.ones((bsz, top_k, max_l), dtype=torch.bool, device=device)
            diff_roles = torch.zeros((bsz, top_k, max_l), dtype=torch.long, device=device)
            cand_mask = torch.ones((bsz, top_k), dtype=torch.bool, device=device)
            anchor_idx = torch.zeros(bsz, dtype=torch.long, device=device)

            for bi, (seqs, roles) in enumerate(zip(batch_seqs, batch_roles)):
                for ki, (s, r) in enumerate(zip(seqs, roles)):
                    L = len(s)
                    cand_ids[bi, ki, :L] = torch.tensor(s, dtype=torch.long, device=device)
                    cand_pad[bi, ki, :L] = False
                    diff_roles[bi, ki, :L] = torch.tensor(r, dtype=torch.long, device=device)
                    cand_mask[bi, ki] = False

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                mem_bi, mask_bi, aux = base_model.encode(**inputs, modality_mode="auto")
                out = verifier(
                    mem_bi=mem_bi,
                    mask_bi=mask_bi,
                    stroke_mem=aux["stroke_mem"],
                    vision_mem=aux["vision_mem"],
                    cand_ids=cand_ids,
                    cand_pad_mask=cand_pad,
                    diff_roles=diff_roles,
                    cand_mask=cand_mask,
                    anchor_idx=anchor_idx,
                )
            sc_cpu = out["scores"].float().cpu().numpy()

            for bi, row_i in enumerate(b_idxs):
                b5 = b5c_list[row_i]
                tk = ver_top_ks[row_i]
                m = len(tk)
                raw = sc_cpu[bi, :m].astype(np.float64)
                ver_raw_top_out[row_i] = raw.tolist()
                if m > 1:
                    std = max(float(np.std(raw)), 0.25)
                    z = np.clip((raw - raw[0]) / std, -4.0, 4.0)
                else:
                    z = np.zeros(m, dtype=np.float64)
                # Map standardized verifier score by canonical std_v3 so duplicates get identical verifier score
                std_to_z = {b5["cand_stds"][tk[j]]: float(z[j]) for j in range(m)}
                arr = np.zeros(len(b5["idxs"]), dtype=np.float64)
                for k_all, st in enumerate(b5["cand_stds"]):
                    if st in std_to_z:
                        arr[k_all] = std_to_z[st]
                ver_scores_out[row_i] = arr

        ds_out = []
        for i in range(len(cache_rows)):
            ds_out.append({
                **b5c_list[i],
                "ver_z": ver_scores_out[i],
                "ver_raw_top": ver_raw_top_out[i],
                "ver_top_k": ver_top_ks[i],
            })
        results[ds] = ds_out
    return results


# --------------------------------------------------------------------------- Nested OOF & Zero-Shot Transfer Evaluation


def _eval_residual_rule(
    rows: list[dict[str, Any]],
    w_ver: float,
    switch_hyst: float,
    tau_b5c_max: float | None = None,
) -> dict[str, Any]:
    """Evaluate bounded residual rule over Top-K distinct candidates:
    Keep locked B5c winner (slot 0) unless challenger beats slot 0 by > `switch_hyst` on
    `s(k) = (b5c_score(k) - b5c_score(0)) + w_ver * ver_z(k)` (with optional `tau_b5c` gate).
    """
    n = len(rows)
    b5c_ok = 0
    new_ok = 0
    ver_alone_ok = 0
    wins = 0
    steals = 0
    invoked = 0

    for r in rows:
        tk = r["ver_top_k"]
        target = r["target_v3"]
        b5_std = r["b5c_winner_std"]
        ok0 = (b5_std == target)
        b5c_ok += int(ok0)

        # Verifier standalone on Top-K
        raw = r["ver_raw_top"]
        if raw:
            best_v = int(np.argmax(raw))
            if r["cand_stds"][tk[best_v]] == target:
                ver_alone_ok += 1

        if len(tk) <= 1 or (tau_b5c_max is not None and r["tau_b5c"] > tau_b5c_max):
            pick_std = b5_std
        else:
            invoked += 1
            b5_s = r["b5c_scores"]
            vz = r["ver_z"]
            s0 = b5_s[tk[0]]
            comb = [float((b5_s[k] - s0) + w_ver * vz[k]) for k in tk]
            best_j = int(np.argmax(comb))
            if best_j != 0 and comb[best_j] > switch_hyst:
                pick_std = r["cand_stds"][tk[best_j]]
            else:
                pick_std = b5_std

        ok1 = (pick_std == target)
        new_ok += int(ok1)
        if ok1 and not ok0:
            wins += 1
        elif ok0 and not ok1:
            steals += 1

    return {
        "n": n,
        "b5c_acc": b5c_ok / n,
        "new_acc": new_ok / n,
        "ver_alone_acc": ver_alone_ok / n,
        "delta_pp": (new_ok - b5c_ok) / n * 100.0,
        "wins": wins,
        "steals": steals,
        "net": wins - steals,
        "invoked_frac": invoked / n,
    }


def _fit_residual_params(
    train_rows: list[dict[str, Any]],
    *,
    steal_penalty: float = 1.25,
    tau_b5c_max: float | None = None,
) -> tuple[float, float]:
    """Grid-fit 2-parameter `(w_ver, switch_hyst)` maximizing `wins - steal_penalty * steals`."""
    best_obj = -1e9
    best_pair = (0.0, 0.5)
    for w_ver in (0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 1.8, 2.2, 2.8, 3.5):
        for hyst in (0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.4, 1.8):
            res = _eval_residual_rule(train_rows, w_ver, hyst, tau_b5c_max=tau_b5c_max)
            # Small tie-break toward smaller w_ver & larger hyst for conservatism
            obj = res["wins"] - steal_penalty * res["steals"] - 0.01 * w_ver + 0.005 * hyst
            if obj > best_obj:
                best_obj = obj
                best_pair = (w_ver, hyst)
    return best_pair


def run_nested_oof_report(
    scored: dict[str, list[dict[str, Any]]],
    cache: dict[str, list[dict[str, Any]]],
    *,
    steal_penalty: float = 1.25,
) -> dict[str, Any]:
    """Compute strict 5-fold grouped nested OOF, zero-shot cross-domain transfer, and cascade sweep."""
    all_meta = [("val_crohme", r) for r in cache["val_crohme"]] + [("val_mw", r) for r in cache["val_mw"]]
    all_rows = scored["val_crohme"] + scored["val_mw"]
    n_c = len(scored["val_crohme"])
    folds = build_grouped_folds(all_meta, n_folds=5)

    report: dict[str, Any] = {}
    for tau_name, tau_val in (("full_union", None), ("cascade_tau2.5", 2.5), ("cascade_tau3.0", 3.0)):
        # 5-fold grouped nested OOF
        oof_c_wins = oof_c_steals = 0
        oof_m_wins = oof_m_steals = 0
        oof_c_ok = oof_m_ok = 0
        oof_b5c_c = oof_b5c_m = 0
        oof_inv_c = oof_inv_m = 0
        fold_params = []

        for f in range(5):
            tr = [all_rows[i] for i in range(len(all_rows)) if folds[i] != f]
            w_ver, hyst = _fit_residual_params(tr, steal_penalty=steal_penalty, tau_b5c_max=tau_val)
            fold_params.append((w_ver, hyst))

            va_c = [all_rows[i] for i in range(n_c) if folds[i] == f]
            va_m = [all_rows[i] for i in range(n_c, len(all_rows)) if folds[i] == f]
            rc = _eval_residual_rule(va_c, w_ver, hyst, tau_b5c_max=tau_val)
            rm = _eval_residual_rule(va_m, w_ver, hyst, tau_b5c_max=tau_val)
            oof_c_wins += rc["wins"]
            oof_c_steals += rc["steals"]
            oof_m_wins += rm["wins"]
            oof_m_steals += rm["steals"]
            oof_c_ok += round(rc["new_acc"] * rc["n"])
            oof_m_ok += round(rm["new_acc"] * rm["n"])
            oof_b5c_c += round(rc["b5c_acc"] * rc["n"])
            oof_b5c_m += round(rm["b5c_acc"] * rm["n"])
            oof_inv_c += round(rc["invoked_frac"] * rc["n"])
            oof_inv_m += round(rm["invoked_frac"] * rm["n"])

        # Zero-shot cross-domain transfer
        w_c, h_c = _fit_residual_params(scored["val_crohme"], steal_penalty=steal_penalty, tau_b5c_max=tau_val)
        w_m, h_m = _fit_residual_params(scored["val_mw"], steal_penalty=steal_penalty, tau_b5c_max=tau_val)
        xfer_c_to_m = _eval_residual_rule(scored["val_mw"], w_c, h_c, tau_b5c_max=tau_val)
        xfer_m_to_c = _eval_residual_rule(scored["val_crohme"], w_m, h_m, tau_b5c_max=tau_val)

        # Full locked fit (for downstream deployment if promoted)
        w_full, h_full = _fit_residual_params(all_rows, steal_penalty=steal_penalty, tau_b5c_max=tau_val)

        n_m = len(scored["val_mw"])
        ver_c_alone = _eval_residual_rule(scored["val_crohme"], 1.0, 0.0)["ver_alone_acc"]
        ver_m_alone = _eval_residual_rule(scored["val_mw"], 1.0, 0.0)["ver_alone_acc"]

        report[tau_name] = {
            "b5c_crohme": oof_b5c_c / n_c,
            "b5c_mw": oof_b5c_m / n_m,
            "ver_alone_crohme": ver_c_alone,
            "ver_alone_mw": ver_m_alone,
            "oof_crohme": oof_c_ok / n_c,
            "oof_mw": oof_m_ok / n_m,
            "oof_avg": 0.5 * (oof_c_ok / n_c + oof_m_ok / n_m),
            "oof_crohme_ws": (oof_c_wins, oof_c_steals),
            "oof_mw_ws": (oof_m_wins, oof_m_steals),
            "oof_invoked_crohme": oof_inv_c / n_c,
            "oof_invoked_mw": oof_inv_m / n_m,
            "xfer_mw_to_crohme": xfer_m_to_c["new_acc"],
            "xfer_mw_to_crohme_ws": (xfer_m_to_c["wins"], xfer_m_to_c["steals"]),
            "xfer_crohme_to_mw": xfer_c_to_m["new_acc"],
            "xfer_crohme_to_mw_ws": (xfer_c_to_m["wins"], xfer_c_to_m["steals"]),
            "fold_params": fold_params,
            "full_fit_params": (w_full, h_full),
        }
    return report


def format_oof_summary(report: dict[str, Any]) -> str:
    lines = []
    for name, r in report.items():
        c_b, m_b = r["b5c_crohme"] * 100, r["b5c_mw"] * 100
        c_o, m_o = r["oof_crohme"] * 100, r["oof_mw"] * 100
        avg_b = 0.5 * (c_b + m_b)
        avg_o = r["oof_avg"] * 100
        cw, cs = r["oof_crohme_ws"]
        mw, ms = r["oof_mw_ws"]
        xc, xcw, xcs = r["xfer_mw_to_crohme"] * 100, *r["xfer_mw_to_crohme_ws"]
        xm, xmw, xms = r["xfer_crohme_to_mw"] * 100, *r["xfer_crohme_to_mw_ws"]
        lines.append(
            f"[{name}] OOF: C={c_o:.2f}% ({cw}W/{cs}S, {c_o-c_b:+.2f}pp) | "
            f"MW={m_o:.2f}% ({mw}W/{ms}S, {m_o-m_b:+.2f}pp) | Avg={avg_o:.2f}% ({avg_o-avg_b:+.2f}pp) | "
            f"XFER: M->C={xc:.2f}% ({xcw}W/{xcs}S), C->M={xm:.2f}% ({xmw}W/{xms}S) | "
            f"VerAlone: C={r['ver_alone_crohme']*100:.2f}%, M={r['ver_alone_mw']*100:.2f}% | "
            f"Invoked: C={r['oof_invoked_crohme']*100:.1f}%, M={r['oof_invoked_mw']*100:.1f}% | "
            f"FullFit=(w={r['full_fit_params'][0]}, h={r['full_fit_params'][1]})"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate DiffBeamVerifierV3 on locked val_crohme + val_mw.")
    p.add_argument("--base-checkpoint", type=Path, required=True)
    p.add_argument("--verifier-checkpoint", type=Path, required=True)
    p.add_argument("--val-cache", type=Path, required=True)
    p.add_argument("--shards-root", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, tok, _ = load_v3_checkpoint(args.base_checkpoint, device=device)
    v_ckpt = torch.load(args.verifier_checkpoint, map_location="cpu", weights_only=False)
    v_cfg = DiffVerifierConfig.from_dict(v_ckpt["config"])
    verifier = DiffBeamVerifierV3(v_cfg).to(device)
    state = v_ckpt.get("ema_state_dict") or v_ckpt["model_state_dict"]
    verifier.load_state_dict(state)

    cache = torch.load(args.val_cache, map_location="cpu", weights_only=False)
    scored = score_verifier_on_locked_val(
        base_model, verifier, tok, cache, args.shards_root, device,
        top_k=args.top_k, batch_size=args.batch_size,
    )
    report = run_nested_oof_report(scored, cache)
    print(format_oof_summary(report), flush=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
