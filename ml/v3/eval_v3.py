"""InkTeX v3 official evaluator.

Datasets: ``CROHME2019_test``, ``CROHME2023_test``, ``mathwriting`` (official test, 7,644), locked
``val_crohme`` / ``val_mw`` (v3 shards), and ``native``.

Every dataset is scored twice:
  - Standardizer v2 (``std_v2_*``, via ``v2.eval_v2.score_predictions``) for apples-to-apples comparison
    with every InkTeX v2 number (and v1-under-v2 rescoring),
  - Standardizer v3 (``std_v3_*``), which keeps ``\\cdots`` / ``\\Longrightarrow`` distinct,
plus Google's reference-token CER on raw MathWriting labels, Oracle@K, seen/unseen (v3 train labels),
``long40`` and ``greek`` slices.

The output JSON (``datasets.<name>.predictions[*] = {id, target, prediction, terminated, ...}`` plus the
top-level ``mode/decode/beam_size/r2l_alpha/length_penalty/split`` settings) is directly consumable by
``v2.paired_eval_v2``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tarfile
import time
from typing import Any, Sequence

import numpy as np
import torch

from tokenizer.latex_tokenizer import tokenize_latex
from training.benchmark_metrics import reference_token_cer
from training.metrics import edit_distance
from v2.eval_v2 import (
    DEFAULT_NATIVE,
    _load_crohme_test,
    _load_mathwriting_test,
    _load_native_snapshot,
    score_predictions as score_predictions_v2,
    sha256_file,
)
from v2.ink_preprocess import InkPreprocessV2Config, chunk_ink_v2
from v2.pack_v2 import DEFAULT_CROHME, DEFAULT_MATHWRITING
from v2.paired_eval_v2 import GREEK_COMMANDS

from .model_v3 import InkTeXV3Model, load_v3_checkpoint
from .pack_v3 import DEFAULT_OUTPUT_V3
from .shards_v3 import InkTeXV3EvalDataset, collate_v3_batch, resolve_v3_shards
from .tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3, safe_standardize_v3
from .vision_raster_v3 import render_strokes_to_strip_v3, select_width_bucket_v3, strip_to_array

DATASET_CHOICES = ("crohme2019", "crohme2023", "mathwriting", "val_crohme", "val_mw", "native")


# --------------------------------------------------------------------------- Rows & featurization


def load_locked_val_v3(
    shards_dir: Path, split: str, tok: LatexTokenizerV3, *, need_vision: bool, need_strokes: bool,
) -> list[dict[str, Any]]:
    ds = InkTeXV3EvalDataset(shards_dir, split, tok, need_vision=need_vision, need_strokes=need_strokes)
    # writer_id / ink_hash feed build_grouped_folds: without them grouped CV leaks writers across folds.
    return [{"id": s["id"], "target": str(s.get("latex") or s["normalized_latex"]), "precomputed": s,
             "writer_id": m.get("writer_id"), "ink_hash": m.get("ink_hash")}
            for s, m in ((ds[i], ds.metas[i]) for i in range(len(ds)))]


def build_seen_train_labels_v3(
    shards_dir: Path,
    splits: Sequence[str] = ("train_online_human", "train_online_mw_synth", "train_offline", "train_realink"),
) -> set[str]:
    seen: set[str] = set()
    for split in splits:
        try:
            paths = resolve_v3_shards(shards_dir, split)
        except (KeyError, FileNotFoundError):
            continue
        for tar_path in paths:
            with tarfile.open(tar_path, "r|") as tf:
                for member in tf:
                    if member.name.endswith(".json"):
                        f = tf.extractfile(member)
                        if f is not None:
                            lab = json.loads(f.read().decode("utf-8")).get("normalized_latex")
                            if lab:
                                seen.add(lab)
    if not seen:
        raise ValueError(f"seen-check found 0 training labels under {shards_dir}")
    return seen


def _row_vision(row: dict[str, Any]) -> tuple[torch.Tensor, int]:
    pre = row.get("precomputed")
    if pre is not None and pre.get("image") is not None:
        return pre["image"], int(pre["image_width"])
    strip = render_strokes_to_strip_v3(row["strokes"])
    return torch.from_numpy(strip_to_array(strip)), int(strip.image_width)


def featurize_eval_rows(
    rows: Sequence[dict[str, Any]], *, use_vision: bool, use_strokes: bool, pad_id: int = 0,
) -> dict[str, Any]:
    """Featurize raw rows through the exact training path (chunk_ink_v2 + v3 raster + collate_v3_batch)."""
    ink_cfg = InkPreprocessV2Config()
    dummy = torch.zeros((2,), dtype=torch.long)
    samples = []
    for r in rows:
        pre = r.get("precomputed")
        if pre is not None:
            s = dict(pre)
            if not use_vision:
                s.update(image=None, image_width=None)
            if not use_strokes:
                s.update(chunk_points=None, chunk_point_mask=None, chunk_meta=None, chunk_mask=None)
            samples.append(s)
            continue
        s = {"id": r["id"], "source": "eval", "writer_id": None, "latex": r["target"], "normalized_latex": r["target"],
             "synthetic": False, "coarsened": False, "chunk_points": None, "chunk_point_mask": None,
             "chunk_meta": None, "chunk_mask": None, "image": None, "image_width": None,
             "l2r_tokens": dummy, "r2l_tokens": dummy}
        if use_strokes:
            ch = chunk_ink_v2(r["strokes"], r.get("times"), ink_cfg)
            v = max(ch.valid_chunks, 1)
            s.update(chunk_points=torch.from_numpy(ch.chunk_points[:v].copy()),
                     chunk_point_mask=torch.from_numpy(ch.chunk_point_mask[:v].copy()),
                     chunk_meta=torch.from_numpy(ch.chunk_meta[:v].copy()),
                     chunk_mask=torch.from_numpy(ch.chunk_mask[:v].copy()), coarsened=ch.coarsened)
        if use_vision:
            img, w = (r["_img"], r["_w"]) if "_img" in r else _row_vision(r)
            s.update(image=img, image_width=w)
        samples.append(s)
    return collate_v3_batch(samples, pad_id=pad_id, static_buckets=True)


# --------------------------------------------------------------------------- Scoring


def score_predictions_v3(
    predictions: Sequence[dict[str, Any]],
    *,
    is_mathwriting: bool = False,
    seen_labels: set[str] | None = None,
) -> dict[str, Any]:
    """v2-standard metrics (unchanged v2 scorer) + v3-standard metrics + slices."""
    n = len(predictions)
    if n == 0:
        return {"examples": 0}
    metrics = score_predictions_v2(predictions, is_mathwriting=is_mathwriting, seen_labels=None)
    exact = l2r_exact = oracle = ed_sum = ref_len = 0
    slices: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    wrong_in_train = wrong = 0
    for row in predictions:
        t_std = safe_standardize_v3(str(row["target"]))
        t_toks = tokenize_latex(t_std)
        p_std = safe_standardize_v3(str(row["prediction"]))
        ok = tokenize_latex(p_std) == t_toks
        exact += ok
        ed_sum += edit_distance(tokenize_latex(p_std), t_toks)
        ref_len += max(len(t_toks), 1)
        l2r_exact += (tokenize_latex(safe_standardize_v3(str(row["l2r_prediction"]))) == t_toks) if "l2r_prediction" in row else ok
        hyps = row.get("beam_predictions")
        oracle += any(tokenize_latex(safe_standardize_v3(str(h))) == t_toks for h in hyps) if hyps else ok
        tags = []
        if len(t_toks) >= 40:
            tags.append("long40")
        if any(t in GREEK_COMMANDS for t in t_toks):
            tags.append("greek")
        if seen_labels is not None:
            tags.append("seen" if t_std in seen_labels else "unseen")
            if not ok:
                wrong += 1
                wrong_in_train += p_std in seen_labels
        for tag in tags:
            slices[tag][0] += 1
            slices[tag][1] += ok
    metrics.update({
        "std_v3_exact": exact / n,
        "l2r_top1_std_v3_exact": l2r_exact / n,
        "oracle_k_std_v3_exact": oracle / n,
        "std_v3_token_cer": ed_sum / max(ref_len, 1),
    })
    for tag in ("long40", "greek", "seen", "unseen"):
        if tag in ("seen", "unseen") and seen_labels is None:
            continue
        cnt, hits = slices.get(tag, [0, 0])
        metrics[f"{tag}_examples"] = cnt
        metrics[f"{tag}_std_v3_exact"] = (hits / cnt) if cnt else None
    if seen_labels is not None:
        metrics["wrong_pred_in_train_rate"] = (wrong_in_train / wrong) if wrong else 0.0
    if is_mathwriting:
        preds = [str(r["prediction"]) for r in predictions]
        targets = [str(r["target"]) for r in predictions]
        metrics["reference_token_cer"] = reference_token_cer(preds, targets)
        metrics["reference_token_cer_std_v3_floor"] = reference_token_cer([safe_standardize_v3(t) for t in targets], targets)
    return metrics


# --------------------------------------------------------------------------- Evaluation


@torch.inference_mode()
def evaluate_rows_v3(
    model: InkTeXV3Model,
    tok: LatexTokenizerV3,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    mode: str,
    decode: str = "beam_r2l",
    beam_size: int = 5,
    r2l_alpha: float = 0.4,
    length_penalty: float = 0.6,
    batch_size: int = 16,
    max_tokens: int = MAX_SEQ_TOKENS_V3,
    is_mathwriting: bool = False,
    seen_labels: set[str] | None = None,
) -> dict[str, Any]:
    if mode not in ("stroke", "vision", "bimodal"):
        raise ValueError(f"Unknown eval mode: {mode}")
    model.eval()
    use_vision = mode in ("vision", "bimodal")
    use_strokes = mode in ("stroke", "bimodal")
    modality = {"stroke": "stroke", "vision": "vision", "bimodal": "auto"}[mode]
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    work = list(rows)
    if use_vision:  # batch by each strip's own width bucket -> batch-composition-invariant GRN padding
        groups: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            img, w = _row_vision(r)
            work[i] = {**r, "_img": img, "_w": w}
            groups[select_width_bucket_v3(w)].append(i)
        batches = [idxs[s:s + batch_size] for b in sorted(groups) for idxs in (groups[b],)
                   for s in range(0, len(idxs), batch_size)]
    else:
        batches = [list(range(s, min(s + batch_size, len(rows)))) for s in range(0, len(rows), batch_size)]

    preds: list[dict[str, Any] | None] = [None] * len(rows)
    gpu_ms = 0.0
    for idxs in batches:
        batch = featurize_eval_rows([work[i] for i in idxs], use_vision=use_vision, use_strokes=use_strokes, pad_id=tok.pad_id)
        inputs = {k: (batch[k].to(device) if batch[k] is not None else None)
                  for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")}
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem, mem_mask, _ = model.encode(**inputs, modality_mode=modality)
            if decode == "greedy":
                ids = model.decoder.decode_greedy_cached(mem, mem_mask, bos_id=tok.bos_l2r_id, eos_id=tok.eos_id,
                                                         pad_id=tok.pad_id, max_tokens=max_tokens).cpu().tolist()
                out = {"best_tokens": ids, "beam_tokens": [[x] for x in ids], "l2r_top1_tokens": ids,
                       "best_terminated": [tok.eos_id in x for x in ids]}
            else:
                out = model.decoder.decode_beam_cached(
                    mem, mem_mask, beam_size=beam_size, max_tokens=max_tokens, length_penalty=length_penalty,
                    r2l_alpha=r2l_alpha if decode == "beam_r2l" else 0.0,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms += (time.perf_counter() - t0) * 1000.0
        for i, best, l2r, hyps, term in zip(idxs, out["best_tokens"], out["l2r_top1_tokens"], out["beam_tokens"],
                                            out["best_terminated"]):
            rec: dict[str, Any] = {"id": rows[i]["id"], "target": rows[i]["target"], "prediction": tok.decode(best),
                                   "terminated": bool(term)}
            if decode != "greedy":
                rec["l2r_prediction"] = tok.decode(l2r)
                rec["beam_predictions"] = [tok.decode(h) for h in hyps]
            preds[i] = rec
    final = [p for p in preds if p is not None]
    metrics = score_predictions_v3(final, is_mathwriting=is_mathwriting, seen_labels=seen_labels)
    metrics["gpu_ms_per_sample"] = gpu_ms / max(len(rows), 1)
    metrics["unterminated_rate"] = sum(not p["terminated"] for p in final) / max(len(final), 1)
    return {"examples": len(rows), "metrics": metrics, "predictions": final}


def rescore_predictions_json_v3(path: Path, seen_labels: set[str] | None = None) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "source_file": str(path.resolve()),
        "checkpoint": data.get("checkpoint"),
        "datasets": {
            name: score_predictions_v3(ds.get("predictions", []), is_mathwriting=name in ("mathwriting", "val_mw"),
                                       seen_labels=seen_labels)
            for name, ds in data.get("datasets", {}).items()
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="InkTeX v3 official evaluator (std v2 + std v3 metrics)")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("stroke", "vision", "bimodal"), default="bimodal")
    p.add_argument("--decode", choices=("greedy", "beam", "beam_r2l"), default="beam_r2l")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--r2l-alpha", type=float, default=0.4)
    p.add_argument("--length-penalty", type=float, default=0.6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=MAX_SEQ_TOKENS_V3)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--datasets", nargs="+", default=["crohme2019", "crohme2023", "mathwriting"], choices=DATASET_CHOICES)
    p.add_argument("--crohme-dir", type=Path, default=DEFAULT_CROHME)
    p.add_argument("--mathwriting-dir", type=Path, default=DEFAULT_MATHWRITING)
    p.add_argument("--shards-dir", type=Path, default=DEFAULT_OUTPUT_V3)
    p.add_argument("--native-path", type=Path, default=DEFAULT_NATIVE)
    p.add_argument("--seen-check", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--rescore-json", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    seen = build_seen_train_labels_v3(args.shards_dir) if args.seen_check else None
    if args.rescore_json is not None:
        res = rescore_predictions_json_v3(args.rescore_json, seen)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required unless --rescore-json is given")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tok, ckpt = load_v3_checkpoint(args.checkpoint, device, use_ema=not args.no_ema)
    print(f"[eval_v3] {args.checkpoint} step={ckpt.get('global_step')} mode={args.mode} decode={args.decode}", flush=True)
    result: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_step": ckpt.get("global_step"),
        "checkpoint_format": ckpt.get("format"),
        "split": "test_limited" if args.limit > 0 else "test",
        "mode": args.mode,
        "decode": args.decode,
        "beam_size": args.beam_size if args.decode != "greedy" else 1,
        "r2l_alpha": args.r2l_alpha if args.decode == "beam_r2l" else 0.0,
        "length_penalty": args.length_penalty,
        "standardizers": ["ink-standard-v2", "ink-standard-v3"],
        "datasets": {},
    }
    crohme = _load_crohme_test(args.crohme_dir) if {"crohme2019", "crohme2023"} & set(args.datasets) else None
    for name in args.datasets:
        is_mw = name in ("mathwriting", "val_mw")
        if name == "crohme2019":
            key, rows = "CROHME2019_test", crohme["CROHME2019_test"]
        elif name == "crohme2023":
            key, rows = "CROHME2023_test", crohme["CROHME2023_test"]
        elif name == "mathwriting":
            key, rows = "mathwriting", _load_mathwriting_test(args.mathwriting_dir)
        elif name in ("val_crohme", "val_mw"):
            key, rows = name, load_locked_val_v3(args.shards_dir, name, tok, need_vision=args.mode != "stroke",
                                                 need_strokes=args.mode != "vision")
        else:
            key, rows = "native", _load_native_snapshot(args.native_path)
        if args.limit > 0:
            rows = rows[: args.limit]
        t0 = time.perf_counter()
        res = evaluate_rows_v3(model, tok, rows, device, mode=args.mode, decode=args.decode, beam_size=args.beam_size,
                               r2l_alpha=args.r2l_alpha, length_penalty=args.length_penalty,
                               batch_size=args.batch_size, max_tokens=args.max_tokens, is_mathwriting=is_mw,
                               seen_labels=seen)
        m = res["metrics"]
        print(f"[eval_v3] {key} n={len(rows)} std_v2={m['std_v2_exact']:.2%} std_v3={m['std_v3_exact']:.2%} "
              f"oracle={m['oracle_k_std_v3_exact']:.2%} cer_v3={m['std_v3_token_cer']:.4f}"
              + (f" ref_cer={m['reference_token_cer']:.4f}" if "reference_token_cer" in m else "")
              + f" ({time.perf_counter() - t0:.1f}s)", flush=True)
        result["datasets"][key] = res
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "datasets"}
    summary["datasets"] = {k: v["metrics"] for k, v in result["datasets"].items()}
    args.output.with_name(args.output.stem + "_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
