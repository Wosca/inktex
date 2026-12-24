"""Decision rule of the iPad app's refinement phase: beam 5 -> R2L rescoring -> LM fusion, from ONE bimodal encode.

Shipped part (standard library only, ported line by line to Swift): `app_rerank`, `rule_for` and the constants table `APP_RERANK_RULES`.

  base[i]  = (0.6 * sum(l2r log-probs of i) + 0.4 * sum(r2l log-probs of i)) / (tokens of i, EOS included) ** 0.6
  score[i] = base_scale * base[i] + lm_sum * SUM[i] + lm_mean * MEAN[i] + lm_min * MIN[i]
  winner   = the best score if it beats the best-base candidate by more than `hysteresis`, else the best-base candidate

SUM and MEAN average the two directions of the LM graph, MIN is the smaller one. The LM reads each candidate's raw beam ids:
`[BOS_L2R, *body[:254], EOS]` and `[BOS_R2L, *reversed(body[:254]), EOS]`. Nothing here needs the LaTeX standardiser.

Unknown bundles (no table entry for the manifest's `source.checkpoint.sha256` + `source.lm_checkpoint.sha256`, or no LM file) use the base
score alone, which is exactly `decode_beam_cached(beam_size=5, length_penalty=0.6, r2l_alpha=0.4)`. Never borrow another bundle's constants.

Why `base_scale`: the published LM weights were fitted on top of the B5c score (3 encodes x 2 directions, 18 features), which spreads further
than the length-normalised one-encode score. The offline part below fits that one number on val_crohme + val_mw and compares the rules:

  python -m v4.app_rerank build-pool --checkpoint <recogniser.pt> --output <pool.pt>
  python -m v4.app_rerank compare --pool <pool.pt> --lm-ckpt <lm.pt> [--rerank-cache <val_cache.pt>] --out-json <table.json>

Quote the "refit, nested OOF" rows as the leak-free gain of LM fusion; the shipped constants themselves were fitted on val.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, NamedTuple, Sequence

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

BEAM_SIZE = 5
LENGTH_PENALTY = 0.6
R2L_ALPHA = 0.4


# --------------------------------------------------------------------------- Shipped rule (port of record for Swift)


@dataclass(frozen=True)
class AppRerankRule:
    """LM fusion constants of one recogniser + LM pair."""

    name: str
    base_scale: float
    lm_sum: float
    lm_mean: float
    lm_min: float
    hysteresis: float


class AppRerankResult(NamedTuple):
    scores: list[float]
    winner: int


V4_MINI_SHA256 = "f8bb7804db665ce5a85552c4746005f2c8f470eaf7821779bbc5ba4f9db72bdc"  # soup_s1_2way.pt
V4_BASE_SHA256 = "6e98e1e5def3d5c90d85e1a8553c1992ecc88e5614fbc7b68886462c91a2da52"  # soup_bc_top3.pt
TINY_LM_SHA256 = "f090c0f66e3ca4f77059f3b2e4ac6b75f19a015cdfe2d21ee3b4529e45338740"
FULL_LM_SHA256 = "89d1c42002299ad6c731b9520888e728d8b499245fb990279fe618c5663bcdfa"

# (recogniser checkpoint sha256, LM checkpoint sha256) -> rule. LM weights and hysteresis are the published B5c ones; base_scale was fitted on
# val_crohme + val_mw (2.88 and 3.13) and rounded.
APP_RERANK_RULES: dict[tuple[str, str], AppRerankRule] = {
    (V4_MINI_SHA256, TINY_LM_SHA256): AppRerankRule("v4-mini+tiny-lm", 2.9, 0.135127, 0.293197, 0.037174, 0.0),
    (V4_BASE_SHA256, FULL_LM_SHA256): AppRerankRule("v4-base+full-lm", 3.1, 0.130234, 0.044716, 0.058617, 0.1),
}


def rule_for(checkpoint_sha256: str | None, lm_sha256: str | None) -> AppRerankRule | None:
    """Rule of a bundle, or None (= base score only) unless this exact recogniser + LM pair was fitted."""
    return APP_RERANK_RULES.get((checkpoint_sha256 or "", lm_sha256 or ""))


def base_score(l2r: Sequence[float], r2l: Sequence[float]) -> float:
    """Length-normalised L2R + R2L log-probability of one candidate; both lists hold one value per token, EOS included."""
    return ((1.0 - R2L_ALPHA) * sum(l2r) + R2L_ALPHA * sum(r2l)) / float(len(l2r)) ** LENGTH_PENALTY


def app_rerank(
    l2r_token_logps: Sequence[Sequence[float]],
    r2l_token_logps: Sequence[Sequence[float]],
    lm_l2r: Mapping[str, Sequence[float]] | None = None,
    lm_r2l: Mapping[str, Sequence[float]] | None = None,
    rule: AppRerankRule | None = None,
) -> AppRerankResult:
    """Score the beam candidates of one expression and pick the winner.

    ``lm_*`` are the LM graph outputs ``sum_lp`` / ``mean_lp`` / ``min_lp`` with one value per candidate. Without a rule or without LM
    scores, the result is the plain beam + R2L decision. The first candidate wins ties.
    """
    n = len(l2r_token_logps)
    if n == 0 or len(r2l_token_logps) != n:
        raise ValueError(f"Need the same non-zero number of L2R and R2L candidates, got {n} and {len(r2l_token_logps)}")
    base = [base_score(l2r_token_logps[i], r2l_token_logps[i]) for i in range(n)]
    ref = _argmax(base)
    if rule is None or lm_l2r is None or lm_r2l is None:
        return AppRerankResult(base, ref)
    scores = []
    for i in range(n):
        lm_sum = 0.5 * (lm_l2r["sum_lp"][i] + lm_r2l["sum_lp"][i])
        lm_mean = 0.5 * (lm_l2r["mean_lp"][i] + lm_r2l["mean_lp"][i])
        lm_min = min(lm_l2r["min_lp"][i], lm_r2l["min_lp"][i])
        scores.append(rule.base_scale * base[i] + rule.lm_sum * lm_sum + rule.lm_mean * lm_mean + rule.lm_min * lm_min)
    best = _argmax(scores)
    return AppRerankResult(scores, best if scores[best] - scores[ref] > rule.hysteresis else ref)


def _argmax(values: Sequence[float]) -> int:
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best


# --------------------------------------------------------------------------- Offline: the app's candidate pool on locked val


POOL_FORMAT = "inktex-app-pool-v1"
DEFAULT_SHARDS = Path(r"E:\math-recogniser-training\v4-shards")
SCALE_GRID = (1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
SETUPS = {"raw": "candidate", "canonical": "formula"}  # LM spelling -> decision level


def collect_app_rows(model: Any, tok: Any, rows: Sequence[dict[str, Any]], device: Any, *, batch_size: int = 8) -> list[dict[str, Any]]:
    """What the app sees for each row: greedy ids, the beam-5 pool after R2L rescoring, and its per-token scores (rerank-cache layout)."""
    import torch
    from v3.eval_v3 import _row_vision, featurize_eval_rows
    from v3.rerank_v3 import _extract_body
    from v3.tokenizer_v3 import safe_standardize_v3
    from v3.vision_raster_v3 import select_width_bucket_v3

    banned = {tok.pad_id, tok.bos_l2r_id, tok.bos_r2l_id, tok.unk_id}
    dec = model.decoder
    widths = [_row_vision(r)[1] for r in rows]
    groups: dict[int, list[int]] = defaultdict(list)
    for i in sorted(range(len(rows)), key=lambda i: widths[i]):
        groups[select_width_bucket_v3(widths[i])].append(i)
    out: list[dict[str, Any]] = [{} for _ in rows]
    with torch.inference_mode():
        for idxs in (g[s : s + batch_size] for g in groups.values() for s in range(0, len(g), batch_size)):
            batch = featurize_eval_rows([rows[i] for i in idxs], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
            names = ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
            mem, mask, _ = model.encode(**{k: batch[k].to(device) if batch[k] is not None else None for k in names}, modality_mode="auto")
            greedy = dec.decode_greedy_cached(mem, mask, bos_id=tok.bos_l2r_id, eos_id=tok.eos_id, pad_id=tok.pad_id).cpu().tolist()
            beams = dec.decode_beam_cached(mem, mask, beam_size=BEAM_SIZE, length_penalty=LENGTH_PENALTY, r2l_alpha=R2L_ALPHA)
            flat: list[dict[str, Any]] = []
            owner: list[int] = []
            for b, i in enumerate(idxs):
                cands = []
                for rank, (ids, score) in enumerate(zip(beams["beam_tokens"][b], beams["beam_scores"][b])):
                    body, done = _extract_body(ids, tok.eos_id, banned)
                    text = tok.decode(body)
                    cands.append({"body_ids": body, "text": text, "std_v3": safe_standardize_v3(text), "terminated": done, "beam_score": score,
                                  "sources": {"t_bi5": rank}, "scores": {}})
                flat += cands
                owner += [b] * len(cands)
                r = rows[i]
                out[i] = {"id": r["id"], "target": r["target"], "target_v3": safe_standardize_v3(r["target"]), "writer_id": r.get("writer_id"),
                          "ink_hash": r.get("ink_hash"), "greedy_ids": _extract_body(greedy[b], tok.eos_id, banned)[0], "candidates": cands}
            kv, bias = dec._prepare_memory(mem, mask)
            for direction in ("l2r", "r2l"):
                lps, _ = dec.score_sequences_cached([c["body_ids"] for c in flat], owner, kv, bias, direction=direction)
                for c, lp in zip(flat, lps):
                    c["scores"][f"t_bi_{direction}"] = lp
    return out


def cmd_build_pool(args: argparse.Namespace) -> None:
    import torch
    from v2.eval_v2 import sha256_file
    from v3.eval_v3 import load_locked_val_v3
    from v3.model_v3 import load_v3_checkpoint
    from v4.eval_latex_prior_oof import VAL_SPLITS

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tok, _ = load_v3_checkpoint(args.checkpoint, device)
    pool: dict[str, Any] = {"format": POOL_FORMAT, "tiny_checkpoint": str(args.checkpoint), "tiny_sha256": sha256_file(args.checkpoint),
                            "beam_size": BEAM_SIZE, "length_penalty": LENGTH_PENALTY, "r2l_alpha": R2L_ALPHA, "precision": "fp32"}
    for split in VAL_SPLITS:
        rows = load_locked_val_v3(args.shards_dir, split, tok, need_vision=True, need_strokes=True)
        pool[split] = collect_app_rows(model, tok, rows, device, batch_size=args.batch_size)
        print(f"[app_rerank] {split}: {len(rows)} rows", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pool, args.output)


# --------------------------------------------------------------------------- Offline: rules under grouped out-of-fold validation


def app_items(rows: Sequence[dict[str, Any]], lm: Sequence[dict[str, Any]], *, normalise: bool = True) -> list[dict[str, Any]]:
    """Items for `v4.eval_latex_prior_oof._pack_items`: features `[base, lm sum, mean, min]` relative to the beam + R2L pick (`base_pick`)."""
    import numpy as np
    from v4.eval_latex_prior_oof import LM_FEATURES

    items = []
    for r, sc in zip(rows, lm):
        l2r, r2l = ([c["scores"][f"t_bi_{d}"] for c in r["candidates"]] for d in ("l2r", "r2l"))
        base, ref = app_rerank(l2r, r2l)
        if not normalise:
            base = [b * len(x) ** LENGTH_PENALTY for b, x in zip(base, l2r)]
        X = np.stack([np.asarray(v, dtype=np.float64) for v in (base, *(sc[k] for k in LM_FEATURES))], axis=1)
        items.append({"X": X - X[ref], "cand_stds": [c["std_v3"] for c in r["candidates"]], "target_v3": r["target_v3"], "base_pick": ref})
    return items


def fit_rule(p: dict[str, Any], lm_weights: Sequence[float] | None, l2: float = 0.0) -> Any:
    """Listwise maximum likelihood -> `[base_scale, sum, mean, min]`. Given ``lm_weights`` stay fixed; with None they are fitted too."""
    import numpy as np
    import torch

    n_gold = p["gold"].sum(axis=1)
    use = np.flatnonzero((n_gold > 0) & (n_gold < p["valid"].sum(axis=1)))  # all-gold / no-gold rows carry no gradient
    X, valid, gold = (torch.from_numpy(p[k][use]) for k in ("X", "valid", "gold"))
    fixed = torch.tensor(lm_weights if lm_weights is not None else (), dtype=torch.float64)
    theta = torch.tensor([1.0] if lm_weights is not None else [1.0, 0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        z = X @ torch.cat([theta, fixed])
        nll = torch.logsumexp(z.masked_fill(~valid, -1e9), 1) - torch.logsumexp(z.masked_fill(~gold, -1e9), 1)
        loss = (nll.sum() + 0.5 * l2 * (theta[1:] ** 2).sum()) / max(len(use), 1)
        loss.backward()
        return loss

    if len(use):
        opt.step(closure)
    return np.concatenate([theta.detach().numpy(), fixed.numpy()])


def refit_nested(p: dict[str, Any], folds: Any, is_c: Any, decision: str) -> tuple[Any, list[float]]:
    """Nested OOF of a full refit (scale, 3 LM weights, L2, hysteresis), all chosen inside the training folds -> `(correct, L2 per fold)`."""
    import numpy as np
    from v4.eval_latex_prior_oof import L2_GRID, _choose_hysteresis, _correct, _take

    def fitted(q: dict[str, Any], l2: float) -> tuple[Any, float]:
        w = fit_rule(q, None, l2)
        return w, _choose_hysteresis(q, w, decision, 1.5)

    def cross(q: dict[str, Any], f: Any, l2: float) -> Any:
        ok = np.zeros(len(f), dtype=bool)
        for k in np.unique(f):
            ok[f == k] = _correct(_take(q, f == k), *fitted(_take(q, f != k), l2), decision)
        return ok

    out, chosen = np.zeros(len(folds), dtype=bool), []
    for k in np.unique(folds):
        tr = folds != k
        q, c = _take(p, tr), is_c[tr]
        macro = []
        for l2 in L2_GRID:
            ok = cross(q, folds[tr], l2)
            macro.append(float(np.mean([ok[m].mean() for m in (c, ~c) if m.any()])))
        chosen.append(L2_GRID[int(np.argmax(macro))])
        out[~tr] = _correct(_take(p, ~tr), *fitted(q, chosen[-1]), decision)
    return out, chosen


def paired(new: Any, old: Any, clusters: Any, *, n_boot: int = 10000, seed: int = 0) -> dict[str, Any]:
    """Paired change of ``new`` over ``old`` in exact rate: wins, losses, McNemar p, and a 95% interval that resamples whole ``clusters``."""
    import numpy as np
    from v2.paired_eval_v2 import mcnemar_exact_p

    d = new.astype(np.int64) - old.astype(np.int64)
    _, idx = np.unique(clusters, return_inverse=True)
    size, net = np.bincount(idx).astype(np.float64), np.bincount(idx, weights=d)
    rng = np.random.default_rng(seed)
    draws = []
    for s in range(0, n_boot, 500):
        pick = rng.integers(0, len(size), size=(min(500, n_boot - s), len(size)))
        draws.append(net[pick].sum(axis=1) / size[pick].sum(axis=1))
    lo, hi = np.percentile(100.0 * np.concatenate(draws), [2.5, 97.5])
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    return {"delta_pp": round(100.0 * float(d.mean()), 2), "ci95_pp": [round(float(lo), 2), round(float(hi), 2)], "wins": wins, "losses": losses,
            "p": float(f"{mcnemar_exact_p(wins, losses):.3g}")}


def spelling_report(rows: Sequence[dict[str, Any]], tok: Any) -> dict[str, Any]:
    """How often the canonical spelling differs from the raw beam ids, per candidate, per beam + R2L winner and per row."""
    from v4.latex_prior_v4 import lm_input_body

    diff = [[tok.encode_body(c["std_v3"]) != list(c["body_ids"]) for c in r["candidates"]] for r in rows]
    lm_diff = [lm_input_body(c, tok, spelling="canonical") != list(c["body_ids"]) for r in rows for c in r["candidates"]]
    winners = [d[app_rerank(*([c["scores"][f"t_bi_{k}"] for c in r["candidates"]] for k in ("l2r", "r2l"))).winner] for d, r in zip(diff, rows)]
    dup = [len({c["std_v3"] for c in r["candidates"]}) < len(r["candidates"]) for r in rows]
    return {"candidates": len(lm_diff), "candidates_canonical_differs": sum(map(sum, diff)), "candidates_lm_input_differs": sum(lm_diff),
            "rows": len(rows), "winners_canonical_differs": sum(winners), "rows_with_two_spellings_of_one_formula": sum(dup)}


def pool_difference(rows: Sequence[dict[str, Any]], cache_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """True beam-5 pool against the rerank cache's `t_bi5` (the first 5 of a beam-8 search)."""
    same = overlap = top = base_top = ours = theirs = 0
    for r, c in zip(rows, cache_rows):
        a, b = r["candidates"], [x for x in c["candidates"] if "t_bi5" in x["sources"]]
        ids_a, ids_b = ({tuple(x["body_ids"]) for x in s} for s in (a, b))
        same += ids_a == ids_b
        overlap += len(ids_a & ids_b)
        pick = [[s[_argmax([sum(x["scores"]["t_bi_l2r"]) / len(x["scores"]["t_bi_l2r"]) ** LENGTH_PENALTY for x in s])]["body_ids"],
                 s[app_rerank(*([x["scores"][f"t_bi_{d}"] for x in s] for d in ("l2r", "r2l"))).winner]["body_ids"]] for s in (a, b)]
        top += pick[0][0] == pick[1][0]
        base_top += pick[0][1] == pick[1][1]
        ours += any(x["std_v3"] == r["target_v3"] for x in a)
        theirs += any(x["std_v3"] == r["target_v3"] for x in b)
    return {"rows": len(rows), "identical_pools": same, "mean_shared_candidates": round(overlap / len(rows), 3), "same_l2r_top1": top,
            "same_beam_r2l_pick": base_top, "oracle_beam5": ours, "oracle_cache_bi5": theirs}


def published_weights_per_fold(cache_rows: list[dict[str, Any]], lm: list[dict[str, Any]], folds: Any, is_c: Any) -> list[tuple[Any, float]]:
    """LM weights, L2 and hysteresis of the published recipe refitted without each fold, on top of the locked B5c score.

    Not leak-free: the 18 B5c weights underneath were fitted on all of val_crohme + val_mw, scored fold included. `refit_nested` uses no B5c
    score and is the leak-free estimate.
    """
    import numpy as np
    from v4.eval_latex_prior_oof import L2_GRID, _fit_packed, _pack_items, _select_l2, _take, build_base_and_extra_features

    p = _pack_items(build_base_and_extra_features(cache_rows, lm, None))
    out = []
    for k in np.unique(folds):
        q = _take(p, folds != k)
        w, h = _fit_packed(q, _select_l2(q, folds[folds != k], is_c[folds != k], L2_GRID, "formula"), "formula")
        out.append((w[1:], h))
    return out


def compare_rules(
    pool: dict[str, Any], lm_model: Any, lm_sha256: str | None, tok: Any, device: Any, *, cache: dict[str, Any] | None = None, n_boot: int = 10000,
) -> dict[str, Any]:
    """Every decision rule on val_crohme + val_mw. ``cache`` (the B5c rerank cache) adds the pool difference and the per-fold recipe row.

    Only the "refit, nested OOF" rows are leak-free: the "published" rows rest on LM weights or B5c weights that saw every val row.
    """
    import numpy as np
    from v3.eval_verifier_oof_v3 import build_grouped_folds
    from v3.tokenizer_v3 import safe_standardize_v3
    from v4.eval_latex_prior_oof import VAL_SPLITS, _base_correct, _correct, _pack_items, _take, build_oof_folds, score_val_rows_with_prior

    rows = [{**r, "candidates": [c for c in r["candidates"] if "t_bi5" in c["sources"]]} for s in VAL_SPLITS for r in pool[s]]
    splits = [s for s in VAL_SPLITS for _ in pool[s]]
    is_c = np.array([s == VAL_SPLITS[0] for s in splits])
    folds, fold_report = build_oof_folds(splits, rows)
    clusters = np.asarray(build_grouped_folds(list(zip(splits, rows)), n_folds=len(rows)))  # one fold per connected component
    rule = rule_for(pool.get("tiny_sha256"), lm_sha256)
    gold = lambda r, i: r["candidates"][i]["std_v3"] == r["target_v3"]  # noqa: E731
    l2r = [[sum(x) / len(x) ** LENGTH_PENALTY for x in (c["scores"]["t_bi_l2r"] for c in r["candidates"])] for r in rows]

    ok: dict[str, Any] = {}
    if all("greedy_ids" in r for r in rows):
        ok["greedy"] = np.array([safe_standardize_v3(tok.decode(r["greedy_ids"])) == r["target_v3"] for r in rows])
    ok["beam_l2r_top1"] = np.array([gold(r, _argmax(s)) for r, s in zip(rows, l2r)])
    report: dict[str, Any] = {"fits": {}, "scale_grid_in_sample": {}}
    per_fold = None
    if cache is not None:
        cache_rows = [r for s in VAL_SPLITS for r in cache[s]]
        if [r["id"] for r in cache_rows] != [r["id"] for r in rows]:
            raise ValueError("--rerank-cache holds other rows than --pool")
        report["pool_vs_cache_t_bi5"] = {s: pool_difference([r for r, x in zip(rows, splits) if x == s], cache[s]) for s in VAL_SPLITS}
        if rule is not None:
            per_fold = published_weights_per_fold(
                cache_rows, score_val_rows_with_prior(lm_model, cache_rows, device, tok=tok, spelling="canonical"), folds, is_c)

    for spelling, decision in SETUPS.items():
        lm = score_val_rows_with_prior(lm_model, rows, device, tok=tok, spelling=spelling)
        p = _pack_items(app_items(rows, lm))
        ok["beam_r2l"] = _base_correct(p)
        name = lambda what: f"{what} [{spelling}/{decision}]"  # noqa: E731
        for other in APP_RERANK_RULES.values():
            w = np.array([other.base_scale, other.lm_sum, other.lm_mean, other.lm_min])
            ok[name("table rule " + other.name)] = _correct(p, w, other.hysteresis, decision)
        if rule is not None:
            pub, hyst = (rule.lm_sum, rule.lm_mean, rule.lm_min), rule.hysteresis
            at = lambda s, q=p: _correct(q, np.array([s, *pub]), hyst, decision)  # noqa: E731
            ok[name("published, scale 1")] = at(1.0)

            def scaled_oof(q: dict[str, Any], weights: Any) -> tuple[Any, list[float]]:
                res, scales = np.zeros(len(rows), dtype=bool), []
                for n, k in enumerate(np.unique(folds)):
                    lm_w, h = weights[n]
                    w = fit_rule(_take(q, folds != k), lm_w)
                    scales.append(round(float(w[0]), 3))
                    res[folds == k] = _correct(_take(q, folds == k), w, h, decision)
                return res, scales

            fixed = [(pub, hyst)] * len(np.unique(folds))
            ok[name("published, scale OOF")], scales = scaled_oof(p, fixed)
            fits = {"scale_per_fold": scales, "scale_all": round(float(fit_rule(p, pub)[0]), 3),
                    "scale_val_crohme_only": round(float(fit_rule(_take(p, is_c), pub)[0]), 3),
                    "scale_val_mw_only": round(float(fit_rule(_take(p, ~is_c), pub)[0]), 3)}
            if per_fold is not None:
                ok[name("published recipe refitted per fold, scale OOF")], fits["scale_per_fold_refitted_recipe"] = scaled_oof(p, per_fold)
            raw_sum = _pack_items(app_items(rows, lm, normalise=False))
            ok[name("published, scale OOF, base not length-normalised")], fits["scale_per_fold_unnormalised"] = scaled_oof(raw_sum, fixed)
            report["fits"][spelling] = fits
            report["scale_grid_in_sample"][spelling] = {str(s): [int(at(s)[m].sum()) for m in (is_c, ~is_c)] for s in SCALE_GRID}
        ok[name("refit, nested OOF")], l2s = refit_nested(p, folds, is_c, decision)
        weights_all = [round(float(x), 4) for x in fit_rule(p, None, 300.0)]
        report["fits"].setdefault(spelling, {}).update(refit_l2_per_fold=l2s, refit_weights_all_l2_300=weights_all)
        ok["oracle"] = p["gold"].any(axis=1)

    domains = {VAL_SPLITS[0]: is_c, VAL_SPLITS[1]: ~is_c, "both": np.ones(len(rows), dtype=bool)}

    def versus(a: str, b: str) -> dict[str, Any]:
        return {d: paired(ok[a][m], ok[b][m], clusters[m], n_boot=n_boot) for d, m in domains.items()}

    table = {}
    for method, good in ok.items():
        table[method] = {d: {"n": int(m.sum()), "correct": int(good[m].sum()), "exact": round(100.0 * float(good[m].mean()), 2)}
                         for d, m in domains.items()}
        if method not in ("beam_r2l", "oracle"):
            for d, v in versus(method, "beam_r2l").items():
                table[method][d]["vs_beam_r2l"] = v
    contrasts = {}
    if rule is not None:
        s, r = "published, scale OOF", "raw/candidate"
        for a, b in ((f"{s} [{r}]", f"published, scale 1 [{r}]"), (f"refit, nested OOF [{r}]", f"{s} [{r}]"),
                     (f"{s}, base not length-normalised [{r}]", f"{s} [{r}]"), (f"{s} [{r}]", f"{s} [canonical/formula]")):
            contrasts[f"{a}  minus  {b}"] = versus(a, b)
    return {"recogniser_sha256": pool.get("tiny_sha256"), "lm_sha256": lm_sha256, "app_rule": asdict(rule) if rule else None, "folds": fold_report,
            "clusters": int(len(np.unique(clusters))), "table": table, "contrasts": contrasts, "spelling": spelling_report(rows, tok), **report}


def cmd_compare(args: argparse.Namespace) -> None:
    import torch
    from v2.eval_v2 import sha256_file
    from v3.tokenizer_v3 import LatexTokenizerV3
    from v4.eval_latex_prior_oof import validate_rerank_cache
    from v4.latex_prior_v4 import load_latex_prior_v4

    device = torch.device(args.device or "cpu")  # LM scoring on CUDA uses bfloat16, which already flips single near-ties
    pool = torch.load(args.pool, map_location="cpu", weights_only=False)
    validate_rerank_cache(pool, args.pool)
    cache = None
    if args.rerank_cache is not None:
        cache = torch.load(args.rerank_cache, map_location="cpu", weights_only=False)
        validate_rerank_cache(cache, args.rerank_cache)
        if cache.get("tiny_sha256") != pool.get("tiny_sha256"):
            raise ValueError(f"{args.rerank_cache} was built from another recogniser than {args.pool}")
    tok = LatexTokenizerV3.load(args.shards_dir / "tokenizer_v3.json")
    lm, _ = load_latex_prior_v4(args.lm_ckpt, device)
    res = {"pool": str(args.pool), "pool_format": pool.get("format"), "rerank_cache": str(args.rerank_cache) if cache else None,
           "lm_checkpoint": str(args.lm_ckpt), **compare_rules(pool, lm, sha256_file(args.lm_ckpt), tok, device, cache=cache, n_boot=args.n_boot)}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for method, row in res["table"].items():
        cells = []
        for split in ("val_crohme", "val_mw", "both"):
            v = row[split].get("vs_beam_r2l")
            change = f" {v['delta_pp']:+5.2f} [{v['ci95_pp'][0]:+.2f},{v['ci95_pp'][1]:+.2f}] {v['wins']}W/{v['losses']}L" if v else ""
            cells.append(f"{row[split]['exact']:6.2f}{change}")
        print(f"{method:72s} | " + " | ".join(f"{c:36s}" for c in cells), flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-pool", help="decode val_crohme + val_mw as the app does (FP32, one bimodal encode, beam 5, R2L)")
    b.add_argument("--checkpoint", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--batch-size", type=int, default=8)
    b.set_defaults(func=cmd_build_pool)
    c = sub.add_parser("compare", help="compare the decision rules on a pool; also accepts a rerank cache, whose t_bi5 candidates it uses")
    c.add_argument("--pool", type=Path, required=True)
    c.add_argument("--lm-ckpt", type=Path, required=True)
    c.add_argument("--rerank-cache", type=Path, default=None, help="B5c rerank cache of the same recogniser")
    c.add_argument("--out-json", type=Path, required=True)
    c.add_argument("--n-boot", type=int, default=10000)
    c.set_defaults(func=cmd_compare)
    for s in (b, c):
        s.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS, help="val shards and tokenizer_v3.json")
        s.add_argument("--device", default=None, help="default: build-pool cuda if available, compare cpu (FP32 LM scores)")
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
