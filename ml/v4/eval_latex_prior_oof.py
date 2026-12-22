"""Locked-Val Weight Fitting, Nested Grouped OOF & Zero-Shot CROHME <-> MW Transfer for Phase 1 (`LatexPriorV4`).

Scores every candidate of a rerank cache (`val_crohme` 1,358 + `val_mw` 1,024) under:
  1. Pure generative LM checkpoint (`lm_pretrained_best.pt`: `lm_bidi_sum`, `lm_bidi_mean`, `lm_bidi_min`)
  2. Optional listwise beam reranker checkpoint (`--reranker-ckpt`, adds permutation-equivariant `listwise_logit`; off by default)

Base decisions (the reference every win/steal is counted against is the DEPLOYED pick, hysteresis included):
  - `tiny_b5c`: locked single-model `B5c_union` of the cache's primary ('tiny' slot) checkpoint
  - `2bb_cascade_vi`: `tiny_b5c + b_vi_weight * base_vi_pos` when `tau_b5c <= cascade_tau` (needs a 2-backbone cache)

Which number is which:
  - `oof_crohme` / `oof_mw`: NESTED 5-fold grouped OOF (L2 chosen inside the training folds). This is the number to report.
  - `plain_cv_at_final_l2`: plain CV at the L2 it selected, so slightly optimistic. It only chooses the L2 of `full_weights`.
  - `full_weights` / `full_hyst`: fitted on all rows; written to `--weights-json` for `v4/eval_test_b5c_lm.py`.
Reports exact `Exact%`, `Wins`, `Steals`, `Net`, `Delta_pp` — NEVER touches test sets!

Weights only suit the checkpoint whose candidates they were fitted on. To refit for a new checkpoint (v4 in the 'tiny' slot):
  python -m v3.rerank_2backbone_v3 build-val-cache --tiny-checkpoint <v4.pt> --base-checkpoint <second.pt> --output <val_cache.pt>
  python -m v4.eval_latex_prior_oof --val-cache <val_cache.pt> --lm-ckpt <lm.pt> --out-json <oof.json> --weights-json <weights.json>
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v2.eval_v2 import sha256_file  # noqa: E402
from v3.eval_verifier_oof_v3 import build_grouped_folds  # noqa: E402
from v3.pack_v3 import DEFAULT_OUTPUT_V3  # noqa: E402
from v3.rerank_2backbone_v3 import _single_model_b5c_scores  # noqa: E402
from v3.rerank_v3 import _score_sum, score_pos_bidi  # noqa: E402
from v3.shards_v3 import InkTeXV3EvalDataset  # noqa: E402
from v3.tokenizer_v3 import LatexTokenizerV3  # noqa: E402
from v4.latex_prior_v4 import LatexPriorV4, lm_input_body, load_latex_prior_v4, pack_l2r_r2l_batch  # noqa: E402

LM_FEATURES = ("lm_bidi_sum", "lm_bidi_mean", "lm_bidi_min")
BASE_MODES = ("tiny_b5c", "2bb_cascade_vi")
SPELLINGS = ("canonical", "raw")
DECISIONS = ("formula", "candidate")
# Locked 2bb_cascade_vi rule: B5c + 0.35 * base-vision score, only when the B5c margin is <= 2.5
DEFAULT_B_VI_WEIGHT = 0.35
DEFAULT_CASCADE_TAU = 2.5
L2_GRID = (5.0, 20.0, 80.0, 300.0)
HYST_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
WEIGHTS_FORMAT = "inktex-b5c-lm-weights-v1"
VAL_SPLITS = ("val_crohme", "val_mw")


# --------------------------------------------------------------------------- Fitted fusion rule (shared with eval_test_b5c_lm.py)


@dataclass(frozen=True)
class LmFusionV4:
    """Everything needed to replay the fitted B5c + LM decision on another candidate cache."""

    weights: tuple[float, float, float]  # (lm_bidi_sum, lm_bidi_mean, lm_bidi_min); the base score has weight 1
    hysteresis: float
    base_mode: str = "tiny_b5c"
    lm_spelling: str = "canonical"
    decision: str = "formula"
    b_vi_weight: float = DEFAULT_B_VI_WEIGHT
    cascade_tau: float = DEFAULT_CASCADE_TAU
    b_vi_hysteresis: float = 0.0
    l2: float | None = None

    def __post_init__(self) -> None:
        if len(self.weights) != len(LM_FEATURES):
            raise ValueError(f"Expected {len(LM_FEATURES)} LM weights {LM_FEATURES}, got {self.weights}")
        for value, allowed in ((self.base_mode, BASE_MODES), (self.lm_spelling, SPELLINGS), (self.decision, DECISIONS)):
            if value not in allowed:
                raise ValueError(f"Unknown fusion setting {value!r} (expected one of {allowed})")

    @property
    def w(self) -> np.ndarray:
        return np.array([1.0, *self.weights], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "weights": dict(zip(LM_FEATURES, self.weights))}


def save_fusion_weights(path: Path, fitted_on: dict[str, Any], entries: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": WEIGHTS_FORMAT, "fitted_on": fitted_on, "entries": entries}, indent=2), encoding="utf-8")


def load_fusion_weights(path: Path, base_mode: str) -> tuple[LmFusionV4, dict[str, Any]]:
    """Read one base mode's fusion rule from a `--weights-json` file -> `(fusion, fitted_on)`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != WEIGHTS_FORMAT:
        raise ValueError(f"{path} is not a {WEIGHTS_FORMAT} file (pass the --weights-json output of eval_latex_prior_oof.py)")
    if base_mode not in data["entries"]:
        raise ValueError(f"{path} has no weights for base mode {base_mode!r} (available: {sorted(data['entries'])})")
    entry = dict(data["entries"][base_mode])
    # Direct indexing on purpose: a rule with a missing field must fail, not silently take a default
    kw = {k: entry[k] for k in LmFusionV4.__dataclass_fields__}
    kw["weights"] = tuple(float(entry["weights"][k]) for k in LM_FEATURES)
    return LmFusionV4(**kw), data["fitted_on"]


# --------------------------------------------------------------------------- LM scoring


@torch.inference_mode()
def score_val_rows_with_prior(
    model: LatexPriorV4,
    rows: list[dict[str, Any]],
    device: torch.device,
    *,
    batch_groups: int = 32,
    tok: LatexTokenizerV3 | None = None,
    spelling: str = "raw",
) -> list[dict[str, np.ndarray]]:
    """Score every candidate in each row with bidirectional LM stats + permutation-equivariant listwise logit.

    ``spelling='canonical'`` (needs ``tok``) feeds the LM each candidate's `std_v3` spelling, see `lm_input_body`.
    """
    model.eval()
    max_len = model.cfg.max_seq_len
    bodies = [[lm_input_body(c, tok, spelling=spelling, max_seq_len=max_len) for c in r["candidates"]] for r in rows]
    order = sorted(range(len(rows)), key=lambda i: max(map(len, bodies[i]), default=0))  # similar lengths together -> less padding
    out: list[dict[str, np.ndarray]] = [{} for _ in rows]
    use_amp = device.type == "cuda"
    for s in range(0, len(rows), batch_groups):
        chunk = order[s : s + batch_groups]
        gsizes = [len(bodies[i]) for i in chunk]
        l2r, r2l = pack_l2r_r2l_batch([b for i in chunk for b in bodies[i]], max_seq_len=max_len)
        l2r, r2l = l2r.to(device), r2l.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, _, stats = model.score_candidate_groups(l2r, r2l, gsizes)
        logits_np = logits.float().cpu().numpy()
        l2r_sum = stats["lm_l2r_sum"].float().cpu().numpy()
        r2l_sum = stats["lm_r2l_sum"].float().cpu().numpy()
        l2r_mean = stats["lm_l2r_mean"].float().cpu().numpy()
        r2l_mean = stats["lm_r2l_mean"].float().cpu().numpy()
        l2r_min = stats["lm_l2r_min"].float().cpu().numpy()
        r2l_min = stats["lm_r2l_min"].float().cpu().numpy()
        pos = 0
        for g_i, (row_i, k) in enumerate(zip(chunk, gsizes)):
            out[row_i] = {
                "lm_bidi_sum": 0.5 * (l2r_sum[pos : pos + k] + r2l_sum[pos : pos + k]),
                "lm_bidi_mean": 0.5 * (l2r_mean[pos : pos + k] + r2l_mean[pos : pos + k]),
                "lm_bidi_min": np.minimum(l2r_min[pos : pos + k], r2l_min[pos : pos + k]),
                "listwise_logit": logits_np[g_i, :k],
            }
            pos += k
    return out


# --------------------------------------------------------------------------- Features


def build_base_and_extra_features(
    raw_rows: list[dict[str, Any]],
    lm_scores: list[dict[str, np.ndarray]] | None,
    rr_scores: list[dict[str, np.ndarray]] | None,
    *,
    base_mode: str = "tiny_b5c",
    feature_set: str = "lm_only",
    b_vi_weight: float = DEFAULT_B_VI_WEIGHT,
    cascade_tau: float = DEFAULT_CASCADE_TAU,
    b_vi_hysteresis: float = 0.0,
) -> list[dict[str, Any]]:
    """Build candidate feature matrix `[base_score, *new_features]` centered on the deployed base pick (`base_pick`)."""
    if base_mode not in BASE_MODES:
        raise ValueError(f"Unknown base mode {base_mode!r} (expected one of {BASE_MODES})")
    items: list[dict[str, Any]] = []
    for row_idx, row in enumerate(raw_rows):
        cands = row["candidates"]
        idxs = [i for i, c in enumerate(cands) if any(s.startswith("t_") for s in c["sources"])]
        if not idxs:
            idxs = list(range(len(cands)))
        t_bi5 = [i for i in idxs if "t_bi5" in cands[i]["sources"]] or idxs
        t_anc = max(t_bi5, key=lambda i: _score_sum(cands[i]["scores"]["t_bi_l2r"], 0.6))
        # t_pick_pos already applies the 0.15 B5c hysteresis, so it is the deployed pick; argmax(t_scores) is not
        t_scores, t_pick_pos, t_tau, _ = _single_model_b5c_scores(cands, idxs, t_anc, "t_")
        base_s = t_scores - t_scores[t_pick_pos]
        base_pick_pos = t_pick_pos

        if base_mode == "2bb_cascade_vi" and t_tau <= cascade_tau:
            b_vi = np.array(
                [
                    score_pos_bidi(
                        cands[i]["scores"]["b_vi_l2r"],
                        cands[i]["scores"]["b_vi_r2l"],
                        lp_exp=0.6,
                        alpha_base=0.45,
                        alpha_slope=0.05,
                    )
                    for i in idxs
                ],
                dtype=np.float64,
            )
            base_s = base_s + b_vi_weight * (b_vi - b_vi[t_pick_pos])
            best = int(np.argmax(base_s))
            if base_s[best] > b_vi_hysteresis:
                base_pick_pos = best

        cols = [base_s - base_s[base_pick_pos]]

        if feature_set in ("lm_only", "lm_and_listwise") and lm_scores is not None:
            sc = lm_scores[row_idx]
            for k in LM_FEATURES:
                arr = sc[k][idxs].astype(np.float64)
                cols.append(arr - arr[base_pick_pos])
        if feature_set in ("listwise_only", "lm_and_listwise") and rr_scores is not None:
            arr = rr_scores[row_idx]["listwise_logit"][idxs].astype(np.float64)
            cols.append(arr - arr[base_pick_pos])

        X = np.stack(cols, axis=1)  # (K, D)
        items.append(
            {
                "id": row["id"],
                "target_v3": row["target_v3"],
                "writer_id": row.get("writer_id"),
                "ink_hash": row.get("ink_hash"),
                "cand_stds": [cands[i]["std_v3"] for i in idxs],
                "X": X,
                "base_pick": base_pick_pos,
                "idxs": idxs,
                "anchor_idx": t_anc,
                "tiny_scores": t_scores,
                "tiny_pick": t_pick_pos,
            }
        )
    return items


# --------------------------------------------------------------------------- Decision & fitting on padded tensors


def _pack_items(items: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Pad items to `(N, K, ...)` arrays: features `X`, `valid`, `gold`, same-formula matrix `same`, reference pick `ref`."""
    n, d = len(items), items[0]["X"].shape[1]
    k_max = max(len(it["cand_stds"]) for it in items)
    p = {
        "X": np.zeros((n, k_max, d), dtype=np.float64),
        "valid": np.zeros((n, k_max), dtype=bool),
        "gold": np.zeros((n, k_max), dtype=bool),
        "same": np.zeros((n, k_max, k_max), dtype=bool),
        "ref": np.array([it["base_pick"] for it in items], dtype=np.int64),
    }
    for i, it in enumerate(items):
        stds = np.array(it["cand_stds"], dtype=object)
        k = len(stds)
        p["X"][i, :k] = it["X"]
        p["valid"][i, :k] = True
        p["gold"][i, :k] = stds == it["target_v3"]
        p["same"][i, :k, :k] = stds[:, None] == stds[None, :]
    return p


def _take(p: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in p.items()}


def _best_and_margin(p: dict[str, np.ndarray], w: np.ndarray, decision: str) -> tuple[np.ndarray, np.ndarray]:
    """Per row: best candidate and its score gain over the reference pick.

    ``'formula'`` scores a formula by the summed probability of all its spellings, which is what the fit maximises; the best formula is
    represented by its best-scoring spelling, or by the reference itself when that already spells it (gain 0). ``'candidate'`` compares
    single candidates.
    """
    rows = np.arange(len(p["ref"]))
    s = np.where(p["valid"], p["X"] @ w, -np.inf)
    if decision == "candidate":
        best = s.argmax(axis=1)
        return best, s[rows, best] - s[rows, p["ref"]]
    if decision != "formula":
        raise ValueError(f"Unknown decision {decision!r} (expected one of {DECISIONS})")
    prob = np.exp(s - s.max(axis=1, keepdims=True))
    with np.errstate(divide="ignore"):
        f = np.log(np.einsum("nij,nj->ni", p["same"].astype(np.float64), prob))
    top = f.argmax(axis=1)
    members = p["same"][rows, top]
    margin = f[rows, top] - f[rows, p["ref"]]
    best = np.where(members, s, -np.inf).argmax(axis=1)
    keep = members[rows, p["ref"]]
    return np.where(keep, p["ref"], best), np.where(keep, 0.0, margin)


def decide_picks(
    items: Sequence[dict[str, Any]], w: np.ndarray, hyst: float, decision: str = "formula",
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fused pick position per item + all candidate positions ranked by fused score (pick first)."""
    if not items:
        return np.zeros(0, dtype=np.int64), []
    p = _pack_items(items)
    best, margin = _best_and_margin(p, w, decision)
    picks = np.where(margin > hyst, best, p["ref"])
    orders = []
    for it, pick in zip(items, picks):
        order = np.argsort(-(it["X"] @ w), kind="stable")
        orders.append(np.concatenate([[pick], order[order != pick]]))
    return picks, orders


def _fit_weights_packed(p: dict[str, np.ndarray], l2: float) -> np.ndarray:
    d_extra = p["X"].shape[2] - 1
    w_ext = torch.zeros(d_extra, dtype=torch.float64, requires_grad=True)
    n_gold = p["gold"].sum(axis=1)
    usable = np.flatnonzero((n_gold > 0) & (n_gold < p["valid"].sum(axis=1)))  # all-gold / no-gold rows carry no gradient
    if d_extra and len(usable):
        X = torch.from_numpy(p["X"][usable])
        base, ext = X[..., 0], X[..., 1:]
        not_valid = torch.from_numpy(~p["valid"][usable])
        not_gold = torch.from_numpy(~p["gold"][usable])
        opt = torch.optim.LBFGS([w_ext], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = base + ext @ w_ext
            nll = torch.logsumexp(logits.masked_fill(not_valid, -1e9), 1) - torch.logsumexp(logits.masked_fill(not_gold, -1e9), 1)
            loss = (0.5 * l2 * (w_ext * w_ext).sum() + nll.sum()) / len(usable)
            loss.backward()
            return loss

        opt.step(closure)
    return np.concatenate([[1.0], w_ext.detach().numpy()])


def _choose_hysteresis(p: dict[str, np.ndarray], w: np.ndarray, decision: str, steal_penalty: float) -> float:
    rows = np.arange(len(p["ref"]))
    best, margin = _best_and_margin(p, w, decision)
    ok_ref, ok_best = p["gold"][rows, p["ref"]], p["gold"][rows, best]
    best_obj, best_h = -1e9, 0.0
    for h in HYST_GRID:
        switch = margin > h
        obj = (switch & ok_best & ~ok_ref).sum() - steal_penalty * (switch & ok_ref & ~ok_best).sum() + 0.01 * h
        if obj > best_obj:
            best_obj, best_h = float(obj), h
    return best_h


def _fit_packed(p: dict[str, np.ndarray], l2: float, decision: str, steal_penalty: float = 1.5) -> tuple[np.ndarray, float]:
    w = _fit_weights_packed(p, l2)
    return w, (_choose_hysteresis(p, w, decision, steal_penalty) if len(w) > 1 else 0.0)


def fit_additive_weights(
    train_items: list[dict[str, Any]],
    *,
    l2: float = 20.0,
    steal_penalty: float = 1.5,
    decision: str = "formula",
) -> tuple[np.ndarray, float]:
    """Fit additive weights `[1.0, w_new...]` via L2-regularized listwise NLL + hysteresis threshold."""
    return _fit_packed(_pack_items(train_items), l2, decision, steal_penalty)


def _correct(p: dict[str, np.ndarray], w: np.ndarray, hyst: float, decision: str) -> np.ndarray:
    best, margin = _best_and_margin(p, w, decision)
    return p["gold"][np.arange(len(p["ref"])), np.where(margin > hyst, best, p["ref"])]


def _base_correct(p: dict[str, np.ndarray]) -> np.ndarray:
    return p["gold"][np.arange(len(p["ref"])), p["ref"]]


def eval_items(items: list[dict[str, Any]], w: np.ndarray, hyst: float, decision: str = "formula") -> dict[str, Any]:
    p = _pack_items(items)
    s = _summary(_base_correct(p), _correct(p, w, hyst, decision))
    return {
        "n": len(items), "base_exact": s["base"], "new_exact": s["oof"], "delta_pp": s["delta_pp"],
        "wins": s["W"], "steals": s["S"], "net": s["net"],
    }


def _summary(base_ok: np.ndarray, new_ok: np.ndarray) -> dict[str, Any]:
    n = max(len(base_ok), 1)
    b, p = int(base_ok.sum()), int(new_ok.sum())
    wins, steals = int((new_ok & ~base_ok).sum()), int((base_ok & ~new_ok).sum())
    return {
        "base": round(100.0 * b / n, 2),
        "oof": round(100.0 * p / n, 2),
        "delta_pp": round(100.0 * (p - b) / n, 2),
        "W": wins,
        "S": steals,
        "net": wins - steals,
    }


# --------------------------------------------------------------------------- Cross-validation


def _cross_val(p: dict[str, np.ndarray], folds: np.ndarray, l2: float, decision: str) -> np.ndarray:
    ok = np.zeros(len(folds), dtype=bool)
    for f in np.unique(folds):
        w, h = _fit_packed(_take(p, folds != f), l2, decision)
        ok[folds == f] = _correct(_take(p, folds == f), w, h, decision)
    return ok


def _select_l2(p: dict[str, np.ndarray], folds: np.ndarray, is_crohme: np.ndarray, l2_grid: Sequence[float], decision: str) -> float:
    """L2 with the best plain-CV macro exact rate (mean over the domains present in these rows)."""
    if len(np.unique(folds)) < 2:
        return float(max(l2_grid))  # nothing to validate on -> strongest regularisation
    best_l2, best_macro = float(l2_grid[0]), -1.0
    for l2 in l2_grid:
        ok = _cross_val(p, folds, l2, decision)
        macro = float(np.mean([ok[m].mean() for m in (is_crohme, ~is_crohme) if m.any()]))
        if macro > best_macro:
            best_l2, best_macro = float(l2), macro
    return best_l2


def run_oof_and_xfer(
    c_items: list[dict[str, Any]],
    m_items: list[dict[str, Any]],
    folds_all: np.ndarray,
    *,
    l2_grid: tuple[float, ...] = L2_GRID,
    decision: str = "formula",
) -> dict[str, Any]:
    """Nested grouped OOF (reported), zero-shot transfer, and the full-data fit whose L2 comes from plain CV (deployed)."""
    folds = np.asarray(folds_all, dtype=np.int64)
    p = _pack_items(c_items + m_items)
    is_c = np.arange(len(folds)) < len(c_items)
    if len(np.unique(folds)) < 2:
        raise ValueError("Need at least 2 non-empty folds")
    base_ok = _base_correct(p)

    nested_ok = np.zeros(len(folds), dtype=bool)
    fold_l2: dict[str, float] = {}
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        p_tr = _take(p, tr)
        fold_l2[str(f)] = _select_l2(p_tr, folds[tr], is_c[tr], l2_grid, decision)
        w, h = _fit_packed(p_tr, fold_l2[str(f)], decision)
        nested_ok[te] = _correct(_take(p, te), w, h, decision)

    best_l2 = _select_l2(p, folds, is_c, l2_grid, decision)
    plain_ok = _cross_val(p, folds, best_l2, decision)
    w_full, h_full = _fit_packed(p, best_l2, decision)

    def _xfer(src: np.ndarray, dst: np.ndarray, dst_items: list[dict[str, Any]]) -> dict[str, Any]:
        p_src = _take(p, src)
        w, h = _fit_packed(p_src, _select_l2(p_src, folds[src], is_c[src], l2_grid, decision), decision)
        return eval_items(dst_items, w, h, decision)

    return {
        "best_l2": best_l2,
        "decision": decision,
        "oof_crohme": _summary(base_ok[is_c], nested_ok[is_c]),
        "oof_mw": _summary(base_ok[~is_c], nested_ok[~is_c]),
        "nested_l2_per_fold": fold_l2,
        "plain_cv_at_final_l2": {
            "crohme": _summary(base_ok[is_c], plain_ok[is_c]),
            "mw": _summary(base_ok[~is_c], plain_ok[~is_c]),
        },
        "xfer_C_to_MW": _xfer(is_c, ~is_c, m_items) if c_items and m_items else None,
        "xfer_MW_to_C": _xfer(~is_c, is_c, c_items) if c_items and m_items else None,
        "full_weights": [float(x) for x in w_full],
        "full_hyst": h_full,
    }


# --------------------------------------------------------------------------- Rerank cache: validation, writer join, folds


def validate_rerank_cache(cache: Any, path: Path | str = "cache") -> bool:
    """Check that ``cache`` is a val cache this script can fit on; returns whether it also holds second-backbone scores."""
    missing = [s for s in VAL_SPLITS if not (isinstance(cache, dict) and cache.get(s))]
    if missing:
        raise ValueError(f"{path} has no rows for {missing}: weights are fitted on locked val_crohme + val_mw only")
    keys = [set(r["candidates"][0]["scores"]) for s in VAL_SPLITS for r in cache[s]]
    common = set.intersection(*keys)
    if "t_bi_l2r" not in common:
        old = " (it is an old eval_test_b5c_lm.py --save-cache file with unprefixed 'bi_l2r' scores)" if "bi_l2r" in common else ""
        raise ValueError(
            f"{path} lacks 't_bi_l2r' head scores{old}. Rebuild it with `python -m v3.rerank_2backbone_v3 build-val-cache` or with "
            "`python -m v4.eval_test_b5c_lm --no-lm --save-cache --datasets val_crohme val_mw`."
        )
    return "b_vi_l2r" in common


def join_group_metadata(cache: dict[str, Any], shards_dir: Path, tok: LatexTokenizerV3 | str | Path) -> dict[str, list[dict[str, Any]]]:
    """Return the val rows with `writer_id` / `ink_hash` filled in from shard metadata where the cache lost them.

    Caches written before `load_locked_val_v3` returned these fields store None everywhere, which silently groups by formula only.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for sp in VAL_SPLITS:
        rows = cache[sp]
        if not any(r.get("writer_id") or r.get("ink_hash") for r in rows):
            try:
                metas = {m["id"]: m for m in InkTeXV3EvalDataset(shards_dir, sp, tok, need_vision=False, need_strokes=False).metas}
            except (FileNotFoundError, KeyError) as e:
                metas = {}
                print(f"[phase1-eval] WARNING: no shard metadata for {sp} under {shards_dir} ({e!r})", flush=True)
            joined = [metas.get(r["id"], {}) for r in rows]
            rows = [{**r, "writer_id": m.get("writer_id"), "ink_hash": m.get("ink_hash")} for r, m in zip(rows, joined)]
            n = sum(bool(r["writer_id"] or r["ink_hash"]) for r in rows)
            print(f"[phase1-eval] {sp}: cache has no writer_id/ink_hash; joined {n}/{len(rows)} rows from shard metadata", flush=True)
        n_w = sum(bool(r.get("writer_id")) for r in rows)
        print(f"[phase1-eval] {sp}: writer_id on {n_w}/{len(rows)} rows", flush=True)
        if n_w == 0:
            print(f"[phase1-eval] WARNING: {sp} HAS NO WRITER IDS: folds group it by formula and ink only, so OOF may be optimistic", flush=True)
        out[sp] = rows
    return out


def build_oof_folds(
    splits: Sequence[str], rows: Sequence[dict[str, Any]], n_folds: int = 5, max_fold_frac: float = 0.4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """`build_grouped_folds`, falling back to writer-only groups when writer + formula links chain into one huge component."""
    folds = np.asarray(build_grouped_folds(list(zip(splits, rows)), n_folds=n_folds), dtype=np.int64)
    sizes = np.bincount(folds, minlength=n_folds)
    report: dict[str, Any] = {"grouping": "writer+ink+formula", "fold_sizes": sizes.tolist()}
    if (sizes.max() > max_fold_frac * len(rows) or sizes.min() == 0) and any(r.get("writer_id") for r in rows):
        by_writer = [(sp, {"writer_id": r.get("writer_id")}) for sp, r in zip(splits, rows)]
        folds = np.asarray(build_grouped_folds(by_writer, n_folds=n_folds), dtype=np.int64)
        report = {
            "grouping": "writer", "fold_sizes": np.bincount(folds, minlength=n_folds).tolist(), "chained_fold_sizes": sizes.tolist(),
        }
    seen_w, seen_t = defaultdict(set), defaultdict(set)
    for sp, r, f in zip(splits, rows, folds):
        if r.get("writer_id"):
            seen_w[(sp, r["writer_id"])].add(int(f))
        seen_t[r.get("target_v3")].add(int(f))
    report.update(
        rows_with_writer=sum(bool(r.get("writer_id")) for r in rows),
        rows_with_writer_by_split={s: sum(bool(r.get("writer_id")) for sp, r in zip(splits, rows) if sp == s) for s in dict.fromkeys(splits)},
        writers=len(seen_w),
        writers_split_across_folds=sum(len(v) > 1 for v in seen_w.values()),
        formulas_split_across_folds=sum(len(v) > 1 for v in seen_t.values()),
    )
    return folds, report


def _cached_checkpoint_sha(cache: dict[str, Any], slot: str, cache_path: Path) -> str | None:
    """SHA-256 of a cache's source checkpoint; for untagged caches only if the file has not changed since the cache was written."""
    if cache.get(f"{slot}_sha256"):
        return str(cache[f"{slot}_sha256"])
    ckpt = Path(cache.get(f"{slot}_checkpoint") or "")
    return sha256_file(ckpt) if ckpt.is_file() and ckpt.stat().st_mtime <= cache_path.stat().st_mtime else None


def _checkpoint_changed_since_cache(cache: dict[str, Any], slot: str, cache_path: Path) -> bool:
    """True if an untagged cache's checkpoint file is newer than the cache, i.e. probably not the model it was built from."""
    ckpt = Path(cache.get(f"{slot}_checkpoint") or "")
    changed = not cache.get(f"{slot}_sha256") and ckpt.is_file() and ckpt.stat().st_mtime > cache_path.stat().st_mtime
    if changed:
        print(f"[phase1-eval] WARNING: {ckpt} is newer than {cache_path}: these weights are probably not fitted on its current contents", flush=True)
    return changed


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val-cache", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v3_base170m\eval\val_2backbone_cache.pt"))
    parser.add_argument("--lm-ckpt", type=Path, required=True)
    parser.add_argument("--reranker-ckpt", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--weights-json", type=Path, default=None, help="output: fitted rule (default: <out-json>_weights.json)")
    parser.add_argument("--lm-spelling", choices=SPELLINGS, default="canonical", help="score std_v3 (as in LM training) or raw beam ids")
    parser.add_argument("--decision", choices=DECISIONS, default="formula", help="compare whole formulas or single candidates")
    parser.add_argument("--b-vi-weight", type=float, default=DEFAULT_B_VI_WEIGHT, help="2bb_cascade_vi: weight of the second vision score")
    parser.add_argument("--cascade-tau", type=float, default=DEFAULT_CASCADE_TAU, help="2bb_cascade_vi: skip it above this B5c margin")
    parser.add_argument("--b-vi-hyst", type=float, default=0.0, help="2bb_cascade_vi: score gain needed to leave the B5c pick")
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_OUTPUT_V3, help="val shards (writer metadata) and tokenizer_v3.json")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if args.reranker_ckpt is not None and not args.reranker_ckpt.is_file():
        raise FileNotFoundError(f"--reranker-ckpt not found: {args.reranker_ckpt}")
    weights_json = args.weights_json or args.out_json.with_name(args.out_json.stem + "_weights.json")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache = torch.load(args.val_cache, map_location="cpu", weights_only=False)
    has_base = validate_rerank_cache(cache, args.val_cache)
    tok = LatexTokenizerV3.load(args.shards_dir / "tokenizer_v3.json")
    for c in (c for sp in VAL_SPLITS for r in cache[sp][:50] for c in r["candidates"]):
        if tok.decode(c["body_ids"]) != c["text"]:
            raise ValueError(f"{args.shards_dir / 'tokenizer_v3.json'} is not the tokenizer {args.val_cache} was built with")
    val = join_group_metadata(cache, args.shards_dir, tok)
    val_c, val_m = val["val_crohme"], val["val_mw"]
    folds_all, fold_report = build_oof_folds(["val_crohme"] * len(val_c) + ["val_mw"] * len(val_m), val_c + val_m)
    print(f"[phase1-eval] folds: {json.dumps(fold_report)}", flush=True)

    print(f"[phase1-eval] Scoring {len(val_c)} CROHME + {len(val_m)} MW rows ({args.lm_spelling}) with LM: {args.lm_ckpt}", flush=True)

    def _score(ckpt: Path) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
        model, _ = load_latex_prior_v4(ckpt, device)
        scored = score_val_rows_with_prior(model, val_c + val_m, device, tok=tok, spelling=args.lm_spelling)
        return scored[: len(val_c)], scored[len(val_c) :]

    lm_c, lm_m = _score(args.lm_ckpt)
    rr_c = rr_m = None
    if args.reranker_ckpt is not None:
        print(f"[phase1-eval] Scoring with Listwise Reranker: {args.reranker_ckpt}", flush=True)
        rr_c, rr_m = _score(args.reranker_ckpt)

    base_kw = {"b_vi_weight": args.b_vi_weight, "cascade_tau": args.cascade_tau, "b_vi_hysteresis": args.b_vi_hyst}
    results: dict[str, Any] = {}
    entries: dict[str, dict[str, Any]] = {}
    if not has_base:
        print("[phase1-eval] Cache has no second backbone: fitting tiny_b5c only", flush=True)
    for base_mode in BASE_MODES if has_base else BASE_MODES[:1]:
        feat_sets = ["lm_only"]
        if rr_c is not None:
            feat_sets.extend(["listwise_only", "lm_and_listwise"])
        for fs in feat_sets:
            key = f"{base_mode}__{fs}"
            c_it = build_base_and_extra_features(val_c, lm_c, rr_c, base_mode=base_mode, feature_set=fs, **base_kw)
            m_it = build_base_and_extra_features(val_m, lm_m, rr_m, base_mode=base_mode, feature_set=fs, **base_kw)
            res = run_oof_and_xfer(c_it, m_it, folds_all, decision=args.decision)
            results[key] = res
            oc, om = res["oof_crohme"], res["oof_mw"]
            pc, pm = res["plain_cv_at_final_l2"]["crohme"], res["plain_cv_at_final_l2"]["mw"]
            xc, xm = res["xfer_MW_to_C"], res["xfer_C_to_MW"]
            print(
                f"  {key:34s} | nested OOF C: {oc['base']:.2f}->{oc['oof']:.2f} ({oc['delta_pp']:+.2f}pp {oc['W']}W/{oc['S']}S) | "
                f"nested OOF MW: {om['base']:.2f}->{om['oof']:.2f} ({om['delta_pp']:+.2f}pp {om['W']}W/{om['S']}S) | "
                f"XFER C:{xc['delta_pp']:+.2f}pp MW:{xm['delta_pp']:+.2f}pp | "
                f"plain CV that chose L2={res['best_l2']:g} (optimistic): {pc['delta_pp']:+.2f}/{pm['delta_pp']:+.2f}pp",
                flush=True,
            )
            if fs == "lm_only":
                fusion = LmFusionV4(
                    weights=tuple(res["full_weights"][1:]), hysteresis=res["full_hyst"], base_mode=base_mode, lm_spelling=args.lm_spelling,
                    decision=args.decision, l2=res["best_l2"], **base_kw,
                )
                entries[base_mode] = {
                    **fusion.to_dict(), "nested_oof": {"crohme": oc, "mw": om}, "plain_cv_at_final_l2": res["plain_cv_at_final_l2"],
                }

    results["settings"] = {"lm_spelling": args.lm_spelling, "decision": args.decision, **base_kw, "folds": fold_report}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    fitted_on = {
        "val_cache": str(args.val_cache.resolve()),
        "primary_checkpoint": cache.get("tiny_checkpoint"),
        "primary_sha256": _cached_checkpoint_sha(cache, "tiny", args.val_cache),
        "primary_changed_since_cache": _checkpoint_changed_since_cache(cache, "tiny", args.val_cache),
        "base_checkpoint": cache.get("base_checkpoint"),
        "base_changed_since_cache": _checkpoint_changed_since_cache(cache, "base", args.val_cache),
        "base_sha256": _cached_checkpoint_sha(cache, "base", args.val_cache),
        "lm_checkpoint": str(args.lm_ckpt.resolve()),
        "lm_sha256": sha256_file(args.lm_ckpt),
        "rows": {"val_crohme": len(val_c), "val_mw": len(val_m)},
        "folds": fold_report,
    }
    save_fusion_weights(weights_json, fitted_on, entries)
    print(f"[phase1-eval] Saved -> {args.out_json} and fitted weights -> {weights_json}", flush=True)
    return results


if __name__ == "__main__":
    main()
