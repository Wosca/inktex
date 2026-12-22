"""One-Shot Official Test & Locked-Val Evaluator for `B5c_union + LatexPriorV4` (optionally with a second backbone).

Single backbone (`--checkpoint`): ONE encode pass per batch on any InkTeX v3/v4 checkpoint:
  - Generates the `B5c_union` candidate pool exactly as the val cache does (`bi8`, its top 5 as the anchor pool `bi5`, `vi5`, `r2l3`)
  - Scores every candidate under `(bi, vi, st) x (l2r, r2l)` + `LatexPriorV4` (`lm_bidi_sum`, `lm_bidi_mean`, `lm_bidi_min`)
  - Emits exact `paired_eval_v2`-compatible JSONs + summaries for `b5c_union` (baseline) and `b5c_union_lm`
Two backbones (`--checkpoint` + `--base-checkpoint`): the 12-head cache of `v3.rerank_2backbone_v3` decided by `2bb_cascade_vi`, emitting
`b5c_union`, `2bb_cascade_vi` and `2bb_cascade_vi_lm`.

The LM fusion weights are fitted on the candidates of ONE checkpoint and must be named explicitly. To refit for a new checkpoint:
  1. python -m v3.rerank_2backbone_v3 build-val-cache --tiny-checkpoint <v4.pt> --base-checkpoint <second.pt> --output <val_cache.pt>
     (v4 goes in the 'tiny' slot. Without a second model, `--no-lm --save-cache --datasets val_crohme val_mw` of this script writes an
     equivalent single-backbone cache to `<output-dir>/<tag>_rerank_cache.pt`.)
  2. python -m v4.eval_latex_prior_oof --val-cache <val_cache.pt> --lm-ckpt <lm.pt> --out-json <oof.json> --weights-json <weights.json>
  3. python -m v4.eval_test_b5c_lm --checkpoint <v4.pt> --lm-ckpt <lm.pt> --weights-json <weights.json> --output-dir <dir>
Weights fitted on another checkpoint or LM are refused unless `--allow-checkpoint-mismatch` is given.

`--crohme-rules` adds a second file per mode, `<tag>_<mode>_crohme_rules.json`, with the frozen `v4.crohme_rules` applied to the same
candidates. It holds the CROHME datasets only; the normal files do not change.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v2.eval_v2 import (  # noqa: E402
    DEFAULT_NATIVE,
    _load_crohme_test,
    _load_mathwriting_test,
    _load_native_snapshot,
    sha256_file,
)
from v2.pack_v2 import DEFAULT_CROHME, DEFAULT_MATHWRITING  # noqa: E402
from v3.eval_v3 import (  # noqa: E402
    DATASET_CHOICES,
    _row_vision,
    featurize_eval_rows,
    load_locked_val_v3,
    score_predictions_v3,
)
from v3.model_v3 import InkTeXV3Model, load_v3_checkpoint  # noqa: E402
from v3.pack_v3 import DEFAULT_OUTPUT_V3  # noqa: E402
from v3.rerank_2backbone_v3 import RERANK_CACHE_FORMAT, _collect_dataset_2backbone  # noqa: E402
from v3.rerank_v3 import _extract_body, is_braces_balanced  # noqa: E402
from v3.tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3, safe_standardize_v3  # noqa: E402
from v3.vision_raster_v3 import select_width_bucket_v3  # noqa: E402
from v4.crohme_rules import CROHME_DATASETS, RULES_SUFFIX, apply_rules_to_predictions, rules_record  # noqa: E402
from v4.eval_latex_prior_oof import (  # noqa: E402
    BASE_MODES,
    DECISIONS,
    DEFAULT_B_VI_WEIGHT,
    DEFAULT_CASCADE_TAU,
    SPELLINGS,
    LmFusionV4,
    build_base_and_extra_features,
    decide_picks,
    load_fusion_weights,
    score_val_rows_with_prior,
)
from v4.latex_prior_v4 import LatexPriorV4, load_latex_prior_v4  # noqa: E402


DEFAULT_LM_CKPT = Path(r"E:\math-recogniser-training\inktex_v4\phase1_lm\run_v1\lm_pretrained_best.pt")
# Fitted on val candidates of v3 Tiny (`inktex_v3/stage_c/soup_top3.pt`) with raw LM spelling and per-candidate decisions. Not valid for
# any other checkpoint, so it has to be requested by name.
LM_PRESETS = {
    "v3-tiny": LmFusionV4(weights=(0.1303, 0.0463, 0.0864), hysteresis=0.0, lm_spelling="raw", decision="candidate", l2=80.0),
}
LM_PRESET_CHECKPOINTS = {
    "v3-tiny": {
        "primary_checkpoint": r"E:\math-recogniser-training\inktex_v3\stage_c\soup_top3.pt",
        "primary_sha256": "0ca2fbd8ff586e84a95548c57a9b9e04330ebf12f07a72a73f2b98e1f0f1b5a5",
        "lm_checkpoint": str(DEFAULT_LM_CKPT),
    },
}
REFIT_HELP = """LM fusion weights must be fitted on the evaluated checkpoint's own val candidates. Refit with:
  python -m v3.rerank_2backbone_v3 build-val-cache --tiny-checkpoint <evaluated checkpoint> --base-checkpoint <other.pt> --output <cache.pt>
  python -m v4.eval_latex_prior_oof --val-cache <cache.pt> --lm-ckpt <lm.pt> --out-json <oof.json> --weights-json <weights.json>
then pass --weights-json <weights.json>. Alternatives: --lm-weights SUM MEAN MIN, --lm-preset v3-tiny, or --no-lm for the B5c baseline."""


# --------------------------------------------------------------------------- Fusion rule selection


def resolve_fusion(args: argparse.Namespace) -> tuple[LmFusionV4 | None, dict[str, Any] | None, str]:
    """Pick the fusion rule named on the command line -> `(fusion or None for --no-lm, fitted_on, description)`."""
    base_mode = args.base_mode or ("2bb_cascade_vi" if args.base_checkpoint else "tiny_b5c")
    if (base_mode == "2bb_cascade_vi") != (args.base_checkpoint is not None):
        raise ValueError("--base-checkpoint and --base-mode 2bb_cascade_vi only work together")
    sources = [args.weights_json is not None, args.lm_weights is not None, args.lm_preset is not None, args.no_lm]
    if sum(sources) != 1:
        raise ValueError(("Choose only one of --weights-json, --lm-weights, --lm-preset, --no-lm.\n" if any(sources) else "") + REFIT_HELP)
    rule_flags = {
        "hysteresis": args.lm_hyst, "lm_spelling": args.lm_spelling, "decision": args.decision,
        "b_vi_weight": args.b_vi_weight, "cascade_tau": args.cascade_tau, "b_vi_hysteresis": args.b_vi_hyst,
    }
    given = {k: v for k, v in rule_flags.items() if v is not None}
    if args.lm_weights is not None:
        # Defaults match how bare --lm-weights always behaved: raw spelling, best single candidate
        kw = {"hysteresis": 0.0, "lm_spelling": "raw", "decision": "candidate", **given}
        return LmFusionV4(weights=tuple(args.lm_weights), base_mode=base_mode, **kw), None, "command line"
    if args.no_lm:
        if any(v is not None for v in (args.lm_hyst, args.lm_spelling, args.decision)):
            raise ValueError("--lm-hyst, --lm-spelling and --decision have no effect with --no-lm")
        return None, None, "none"
    if given:
        raise ValueError(f"{sorted(given)} are part of the fitted rule; they can only be set together with --lm-weights")
    if args.weights_json is not None:
        fusion, fitted_on = load_fusion_weights(args.weights_json, base_mode)
        return fusion, fitted_on, str(args.weights_json.resolve())
    fusion = LM_PRESETS[args.lm_preset]
    if fusion.base_mode != base_mode:
        raise ValueError(f"--lm-preset {args.lm_preset} was fitted for {fusion.base_mode}, not {base_mode}")
    return fusion, LM_PRESET_CHECKPOINTS[args.lm_preset], f"preset {args.lm_preset}"


def check_fitted_on(fitted_on: dict[str, Any], evaluated: dict[str, tuple[Path, str]], *, allow_mismatch: bool = False) -> None:
    """Refuse weights fitted on other files than the ones evaluated (`evaluated`: slot -> `(path, sha256)`)."""
    problems = []
    for slot, (path, sha) in evaluated.items():
        want_sha, want_path = fitted_on.get(f"{slot}_sha256"), fitted_on.get(f"{slot}_checkpoint")
        if want_sha:
            same = want_sha == sha
        elif fitted_on.get(f"{slot}_changed_since_cache"):
            same = False  # same path, but the file was overwritten after the val cache was built
        elif want_path:
            same = Path(want_path).resolve() == path.resolve()
            if same:
                print(f"[eval_b5c_lm] WARNING: weights record no hash for the {slot} checkpoint; only its path matches", flush=True)
        else:
            print(f"[eval_b5c_lm] WARNING: weights do not record which {slot} checkpoint they were fitted on", flush=True)
            same = True
        if not same:
            problems.append(f"{slot}: fitted on {want_path} (sha256 {str(want_sha)[:12]}), evaluating {path} (sha256 {sha[:12]})")
    if problems and not allow_mismatch:
        raise ValueError("Fusion weights belong to other checkpoints:\n  " + "\n  ".join(problems) + "\n" + REFIT_HELP
                         + "\nTo evaluate anyway, add --allow-checkpoint-mismatch.")
    for prob in problems:
        print(f"[eval_b5c_lm] WARNING: checkpoint mismatch allowed: {prob}", flush=True)


# --------------------------------------------------------------------------- Decisions on cached candidates


def predict_from_cache_rows(
    raw_rows: list[dict[str, Any]],
    lm_scores: list[dict[str, np.ndarray]] | None,
    fusion: LmFusionV4 | None,
    *,
    base_mode: str = "tiny_b5c",
    b_vi_weight: float = DEFAULT_B_VI_WEIGHT,
    cascade_tau: float = DEFAULT_CASCADE_TAU,
    b_vi_hysteresis: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Decide rerank-cache rows with the features and decision code the weights were fitted with -> predictions per mode.

    ``fusion`` overrides the base-rule arguments, which only matter for a run without LM.
    """
    if (fusion is None) != (lm_scores is None):
        raise ValueError("lm_scores and fusion must be given together")
    if fusion is not None:
        base_mode, b_vi_weight = fusion.base_mode, fusion.b_vi_weight
        cascade_tau, b_vi_hysteresis = fusion.cascade_tau, fusion.b_vi_hysteresis
    items = build_base_and_extra_features(
        raw_rows, lm_scores, None, base_mode=base_mode, feature_set="lm_only",
        b_vi_weight=b_vi_weight, cascade_tau=cascade_tau, b_vi_hysteresis=b_vi_hysteresis,
    )

    def _ranked(scores: np.ndarray, pick: int) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        return [pick, *(int(k) for k in order if k != pick)]

    ranked = {"b5c_union": [_ranked(it["tiny_scores"], it["tiny_pick"]) for it in items]}
    if base_mode != "tiny_b5c":
        ranked[base_mode] = [_ranked(it["X"][:, 0], it["base_pick"]) for it in items]
    if fusion is not None:
        ranked[lm_mode_name(base_mode)] = decide_picks(items, fusion.w, fusion.hysteresis, fusion.decision)[1]

    out: dict[str, list[dict[str, Any]]] = {}
    for mode, orders in ranked.items():
        out[mode] = []
        for row, it, order in zip(raw_rows, items, orders):
            ordered = [row["candidates"][it["idxs"][k]] for k in order]
            out[mode].append({
                "id": row["id"],
                "target": row["target"],
                "prediction": ordered[0]["text"],
                "l2r_prediction": row["candidates"][it["anchor_idx"]]["text"],
                "beam_predictions": [c["text"] for c in ordered],
                "terminated": bool(ordered[0]["terminated"]),
            })
    return out


def lm_mode_name(base_mode: str) -> str:
    return "b5c_union_lm" if base_mode == "tiny_b5c" else f"{base_mode}_lm"


def _score_modes(preds: dict[str, list[dict[str, Any]]], is_mathwriting: bool) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mname, final in preds.items():
        metrics = score_predictions_v3(final, is_mathwriting=is_mathwriting)
        metrics["unterminated_rate"] = sum(not p["terminated"] for p in final) / max(len(final), 1)
        out[mname] = {"examples": len(final), "metrics": metrics, "predictions": final}
    return out


@torch.inference_mode()
def evaluate_b5c_and_lm_rows(
    model: InkTeXV3Model,
    tok: LatexTokenizerV3,
    lm_model: LatexPriorV4 | None,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    lm_weights: tuple[float, float, float] | None = None,
    lm_hyst: float = 0.0,
    fusion: LmFusionV4 | None = None,
    batch_size: int = 16,
    max_tokens: int = MAX_SEQ_TOKENS_V3,
    is_mathwriting: bool = False,
    keep_cache: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]] | None]:
    """Evaluate one backbone. ``fusion`` names the fitted rule; bare ``lm_weights``/``lm_hyst`` mean raw spelling + per-candidate."""
    if lm_model is None:
        fusion = None
    elif fusion is None:
        if lm_weights is None:
            raise ValueError(REFIT_HELP)
        fusion = LmFusionV4(weights=tuple(lm_weights), hysteresis=lm_hyst, lm_spelling="raw", decision="candidate")
    if fusion is not None and fusion.base_mode != "tiny_b5c":
        raise ValueError(f"{fusion.base_mode} needs a second backbone: use evaluate_2backbone_lm_rows")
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
    for g in groups.values():
        g.sort(key=lambda i: work[i]["_w"])  # similar widths together -> fewer padded ink chunks and beam steps; results stay in row order
    batches = [
        idxs[s : s + batch_size]
        for b in sorted(groups)
        for idxs in (groups[b],)
        for s in range(0, len(idxs), batch_size)
    ]

    preds_map: dict[str, list[dict[str, Any] | None]] = defaultdict(lambda: [None] * len(rows))
    cache_rows: list[dict[str, Any] | None] | None = ([None] * len(rows)) if keep_cache else None

    for idxs in batches:
        batch = featurize_eval_rows([work[i] for i in idxs], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
        inputs = {
            k: (batch[k].to(device) if batch[k] is not None else None)
            for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
        }
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem_bi, mask_bi, aux = model.encode(**inputs, modality_mode="auto")
            mem_vi, mask_vi = aux["vision_mem"], aux["vision_mask"]
            mem_st, mask_st = aux["stroke_mem"], aux["stroke_mask"]

            kv_bi, bias_bi = model.decoder._prepare_memory(mem_bi, mask_bi)
            kv_vi, bias_vi = model.decoder._prepare_memory(mem_vi, mask_vi)
            kv_st, bias_st = model.decoder._prepare_memory(mem_st, mask_st)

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
            batch_cands: list[tuple[int, int, list[dict[str, Any]]]] = []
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

                # The val cache takes its anchor pool from the beam-8 result, so a separate beam-5 decode would change the anchor
                _add(out_bi8["beam_tokens"][lb][:5], "t_bi5")
                _add(out_bi8["beam_tokens"][lb], "t_bi8")
                _add(out_vi5["beam_tokens"][lb], "t_vi5")
                _add(out_r2l3["beam_tokens"][lb], "t_r2l3")

                cands = list(cmap.values())
                s = len(hyps)
                for c in cands:
                    hyps.append(c["body_ids"])
                    b_idx.append(lb)
                batch_cands.append((gi, s, cands))

            for hname, mkv, mbias in (("bi", kv_bi, bias_bi), ("vi", kv_vi, bias_vi), ("st", kv_st, bias_st)):
                for d in ("l2r", "r2l"):
                    lps, _ = model.decoder.score_sequences_cached(hyps, b_idx, mkv, mbias, direction=d, max_chunk=96)
                    fkey = f"t_{hname}_{d}"
                    for _, s, cands in batch_cands:
                        for ci in range(len(cands)):
                            cands[ci]["scores"][fkey] = lps[s + ci]

        raw_rows = [
            {
                "id": rows[gi]["id"],
                "target": rows[gi]["target"],
                "target_v3": safe_standardize_v3(rows[gi]["target"]),
                "writer_id": rows[gi].get("writer_id"),
                "ink_hash": rows[gi].get("ink_hash"),
                "candidates": cands,
            }
            for gi, _, cands in batch_cands
        ]
        lm_scores = None
        if fusion is not None:
            lm_scores = score_val_rows_with_prior(lm_model, raw_rows, device, tok=tok, spelling=fusion.lm_spelling)
        for mname, preds in predict_from_cache_rows(raw_rows, lm_scores, fusion).items():
            for (gi, _, _), pred in zip(batch_cands, preds):
                preds_map[mname][gi] = pred
        if cache_rows is not None:
            for (gi, _, _), raw in zip(batch_cands, raw_rows):
                cache_rows[gi] = raw

    final = {mname: [p for p in preds if p is not None] for mname, preds in preds_map.items()}
    return _score_modes(final, is_mathwriting), ([r for r in cache_rows if r is not None] if cache_rows is not None else None)


def evaluate_2backbone_lm_rows(
    model: InkTeXV3Model,
    base_model: InkTeXV3Model,
    tok: LatexTokenizerV3,
    lm_model: LatexPriorV4 | None,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    fusion: LmFusionV4 | None = None,
    base_rule: dict[str, float] | None = None,
    batch_size: int = 12,
    max_tokens: int = MAX_SEQ_TOKENS_V3,
    is_mathwriting: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """2-backbone candidates (same collector as `build-val-cache`) -> LM scores -> fitted `2bb_cascade_vi` decision."""
    if lm_model is None:
        fusion = None
    elif fusion is None or fusion.base_mode != "2bb_cascade_vi":
        raise ValueError("The 2-backbone path needs a rule fitted for 2bb_cascade_vi.\n" + REFIT_HELP)
    raw_rows = _collect_dataset_2backbone(model, base_model, tok, rows, device, batch_size=batch_size, max_tokens=max_tokens)
    lm_scores = score_val_rows_with_prior(lm_model, raw_rows, device, tok=tok, spelling=fusion.lm_spelling) if fusion is not None else None
    preds = predict_from_cache_rows(raw_rows, lm_scores, fusion, base_mode="2bb_cascade_vi", **(base_rule or {}))
    return _score_modes(preds, is_mathwriting), raw_rows


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--base-checkpoint", type=Path, default=None, help="second backbone: evaluate 2bb_cascade_vi instead of B5c alone")
    p.add_argument("--base-mode", choices=BASE_MODES, default=None, help="default: 2bb_cascade_vi with --base-checkpoint, else tiny_b5c")
    p.add_argument("--lm-ckpt", type=Path, default=DEFAULT_LM_CKPT)
    p.add_argument("--weights-json", type=Path, default=None, help="fitted rule written by v4/eval_latex_prior_oof.py --weights-json")
    p.add_argument("--lm-preset", choices=sorted(LM_PRESETS), default=None, help="old weights, only for the named checkpoint")
    p.add_argument("--lm-weights", type=float, nargs=3, default=None, metavar=("SUM", "MEAN", "MIN"))
    p.add_argument("--no-lm", action="store_true", help="base decision only (with --save-cache: writes a val cache)")
    p.add_argument("--lm-hyst", type=float, default=None, help="with --lm-weights (default 0)")
    p.add_argument("--lm-spelling", choices=SPELLINGS, default=None, help="with --lm-weights (default raw)")
    p.add_argument("--decision", choices=DECISIONS, default=None, help="with --lm-weights (default candidate)")
    # 2bb_cascade_vi rule, only with --lm-weights or --no-lm (a weights JSON records its own values)
    p.add_argument("--b-vi-weight", type=float, default=None, help=f"weight of the second vision score (default {DEFAULT_B_VI_WEIGHT})")
    p.add_argument("--cascade-tau", type=float, default=None, help=f"B5c margin above which it is skipped (default {DEFAULT_CASCADE_TAU})")
    p.add_argument("--b-vi-hyst", type=float, default=None, help="score gain needed to leave the B5c pick (default 0)")
    p.add_argument("--allow-checkpoint-mismatch", action="store_true", help="use weights fitted on another checkpoint or LM")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tag", type=str, default="inktex_v4")
    p.add_argument("--datasets", nargs="+", default=["crohme2019", "crohme2023", "mathwriting"], choices=DATASET_CHOICES)
    p.add_argument("--crohme-rules", action="store_true", help="also write each mode with the frozen CROHME output rules (CROHME sets only)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--save-cache", action="store_true", help="write <tag>_rerank_cache.pt in the format eval_latex_prior_oof.py reads")
    p.add_argument("--crohme-dir", type=Path, default=DEFAULT_CROHME)
    p.add_argument("--mathwriting-dir", type=Path, default=DEFAULT_MATHWRITING)
    p.add_argument("--shards-dir", type=Path, default=DEFAULT_OUTPUT_V3)
    p.add_argument("--native-path", type=Path, default=DEFAULT_NATIVE)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    if args.crohme_rules and not any("crohme" in name for name in args.datasets):
        p.error("--crohme-rules needs a CROHME dataset")
    try:
        fusion, fitted_on, weights_source = resolve_fusion(args)
        if fusion is not None and not args.lm_ckpt.is_file():
            raise ValueError(f"LM checkpoint not found: {args.lm_ckpt} (use --no-lm for the baseline)")
        sha = sha256_file(args.checkpoint)
        base_sha = sha256_file(args.base_checkpoint) if args.base_checkpoint else None
        lm_sha = sha256_file(args.lm_ckpt) if fusion is not None else None
        if fitted_on is not None:
            evaluated = {"primary": (args.checkpoint, sha), "lm": (args.lm_ckpt, lm_sha)}
            if base_sha is not None:
                evaluated["base"] = (args.base_checkpoint, base_sha)
            check_fitted_on(fitted_on, evaluated, allow_mismatch=args.allow_checkpoint_mismatch)
    except ValueError as e:
        p.error(str(e))
    print(f"[eval_b5c_lm] fusion from {weights_source}: {fusion.to_dict() if fusion is not None else 'B5c only'}", flush=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tok, ckpt = load_v3_checkpoint(args.checkpoint, device, use_ema=True)
    base_model = None
    if args.base_checkpoint is not None:
        base_model, tok_b, _ = load_v3_checkpoint(args.base_checkpoint, device, use_ema=True)
        if tok.to_dict() != tok_b.to_dict():
            raise ValueError("Tokenizer mismatch between --checkpoint and --base-checkpoint")
    lm_model = load_latex_prior_v4(args.lm_ckpt, device)[0] if fusion is not None else None
    base_rule = {
        k: v for k, v in (("b_vi_weight", args.b_vi_weight), ("cascade_tau", args.cascade_tau), ("b_vi_hysteresis", args.b_vi_hyst))
        if v is not None
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)

    crohme = _load_crohme_test(args.crohme_dir) if {"crohme2019", "crohme2023"} & set(args.datasets) else None
    base_mode = "2bb_cascade_vi" if base_model is not None else "tiny_b5c"
    mode_names = ["b5c_union"] + (["2bb_cascade_vi"] if base_model is not None else [])
    if lm_model is not None:
        mode_names.append(lm_mode_name(base_mode))
    payloads: dict[str, dict[str, Any]] = {}
    for mname in mode_names:
        payloads[mname] = {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha,
            "checkpoint_step": ckpt.get("global_step"),
            "checkpoint_format": ckpt.get("format"),
            "base_checkpoint": str(args.base_checkpoint.resolve()) if (base_model is not None and mname != "b5c_union") else None,
            "base_sha256": base_sha if mname != "b5c_union" else None,
            "base_rule": base_rule if (mname == "2bb_cascade_vi" and fusion is None) else None,
            "lm_checkpoint": str(args.lm_ckpt.resolve()) if mname.endswith("_lm") else None,
            "lm_sha256": lm_sha if mname.endswith("_lm") else None,
            "lm_weights": list(fusion.weights) if mname.endswith("_lm") else None,
            "lm_fusion": fusion.to_dict() if (fusion is not None and mname != "b5c_union") else None,
            "lm_weights_source": weights_source if mname.endswith("_lm") else None,
            "split": "test",
            "mode": "bimodal",
            "decode": "beam_r2l",
            "beam_size": 5,
            "r2l_alpha": 0.4,
            "length_penalty": 0.6,
            "rerank_preset": mname,
            "standardizers": ["ink-standard-v2", "ink-standard-v3"],
            "datasets": {},
        }

    if args.crohme_rules:
        for mname in mode_names:
            payloads[mname + RULES_SUFFIX] = {
                **payloads[mname], "rerank_preset": mname + RULES_SUFFIX, "crohme_rules": rules_record(), "datasets": {},
            }

    all_cache: dict[str, Any] = {}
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
        if base_model is not None:
            res_map, cache_rows = evaluate_2backbone_lm_rows(
                model, base_model, tok, lm_model, rows, device,
                fusion=fusion, base_rule=base_rule, batch_size=args.batch_size, is_mathwriting=is_mw,
            )
        else:
            res_map, cache_rows = evaluate_b5c_and_lm_rows(
                model,
                tok,
                lm_model,
                rows,
                device,
                fusion=fusion,
                batch_size=args.batch_size,
                is_mathwriting=is_mw,
                keep_cache=args.save_cache,
            )
        dt = time.perf_counter() - t0
        if args.save_cache and cache_rows is not None:
            all_cache[key] = cache_rows
        if args.crohme_rules and key in CROHME_DATASETS:
            ruled = {m + RULES_SUFFIX: apply_rules_to_predictions(res["predictions"], key) for m, res in res_map.items()}
            res_map = {**res_map, **_score_modes(ruled, is_mw)}
        for mname, res in res_map.items():
            payloads[mname]["datasets"][key] = res
            m = res["metrics"]
            print(
                f"[eval_b5c_lm:{mname}] {key} n={len(rows)} std_v2={m['std_v2_exact']:.2%} std_v3={m['std_v3_exact']:.2%} "
                f"oracle={m['oracle_k_std_v3_exact']:.2%} cer_v3={m['std_v3_token_cer']:.4f}"
                + (f" ref_cer={m['reference_token_cer']:.4f}" if "reference_token_cer" in m else "")
                + f" ({dt:.1f}s)",
                flush=True,
            )

    for mname, payload in payloads.items():
        out_path = args.output_dir / f"{args.tag}_{mname}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary = {k: v for k, v in payload.items() if k != "datasets"}
        summary["datasets"] = {k: v["metrics"] for k, v in payload["datasets"].items()}
        out_path.with_name(out_path.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.save_cache and all_cache:
        cache_meta = {"format": RERANK_CACHE_FORMAT, "tiny_checkpoint": str(args.checkpoint.resolve()), "tiny_sha256": sha}
        if base_model is not None:
            cache_meta.update(base_checkpoint=str(args.base_checkpoint.resolve()), base_sha256=base_sha)
        torch.save({**cache_meta, **all_cache}, args.output_dir / f"{args.tag}_rerank_cache.pt")
    print(f"[eval_b5c_lm] Saved results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
