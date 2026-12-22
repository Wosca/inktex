"""Item #1 GPU Pre-Scorer: Score InkForge synthetic JSONL shards with InkTeX v3 (`soup_top3.pt`).

Partitions InkForge synthetic rollouts into two resumable queues:
  1. `--out-disagree`: rows where InkTeX v3 (`soup_top3`) disagrees with target (substantively)
     -> Priority #1 input for Meta Muse Ember 1.1 blind audit to harvest:
        - Adversarial Gold (`Muse == target` AND `InkTeX v3 != target`) for InkTeX v4
        - Confirmed InkForge Defects (`Muse != target`) for InkForge DPO losers
  2. `--out-agree`: rows where InkTeX v3 agrees with target
     -> Priority #2 input for bulk Muse Ember 1.1 Stage B0 vision-pretraining confirmation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.ink_prep import InkPrepPool, precomputed_sample, prepare_score_row  # noqa: E402
from inkforge.verify_openrouter import (  # noqa: E402
    _normalize_for_vlm_compare,
    record_strokes_to_arrays,
)
from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v3.eval_v3 import _row_vision, featurize_eval_rows  # noqa: E402
from v3.model_v3 import load_v3_checkpoint  # noqa: E402
from v3.tokenizer_v3 import MAX_SEQ_TOKENS_V3, safe_standardize_v3  # noqa: E402
from v3.vision_raster_v3 import select_width_bucket_v3  # noqa: E402


def _extract_times(rec: dict[str, Any]) -> list[np.ndarray] | None:
    times: list[np.ndarray] = []
    for st in rec.get("strokes", []):
        pts = st.get("points", []) if isinstance(st, dict) else st
        key = next((k for k in ("time", "t") if pts and isinstance(pts[0], dict) and k in pts[0]), None)
        if key is not None:
            times.append(np.asarray([float(pt[key]) for pt in pts], dtype=np.float64))
        else:
            return None
    return times if times else None


def _iter_chunks(
    inputs: list[Path],
    done_ids: set[str],
    chunk_size: int,
    max_samples: int = 0,
) -> Iterator[list[dict[str, Any]]]:
    buf: list[dict[str, Any]] = []
    yielded = 0
    for inp in inputs:
        with inp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id", ""))
                if rid in done_ids:
                    continue
                done_ids.add(rid)
                rec.setdefault("metadata", {})["source_shard_file"] = inp.name
                buf.append(rec)
                yielded += 1
                if len(buf) >= chunk_size:
                    yield buf
                    buf = []
                if max_samples > 0 and yielded >= max_samples:
                    break
        if max_samples > 0 and yielded >= max_samples:
            break
    if buf:
        yield buf


@torch.inference_mode()
def score_chunk(
    recs: list[dict[str, Any]],
    model: Any,
    tok: Any,
    device: torch.device,
    *,
    batch_size: int = 32,
    max_tokens: int = MAX_SEQ_TOKENS_V3,
    prep_pool: InkPrepPool | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    work: list[dict[str, Any]] = []
    groups: dict[int, list[int]] = defaultdict(list)
    prepared = None
    if prep_pool is not None and prep_pool.use_for(len(recs)):
        prepared = prep_pool.map(prepare_score_row, [(record_strokes_to_arrays(rec), _extract_times(rec)) for rec in recs])
    for i, rec in enumerate(recs):
        target = str(rec.get("latexNormalized") or rec.get("latex") or "")
        if prepared is not None:
            sample = precomputed_sample(str(rec.get("id", i)), target, next(prepared))
            work.append({"target": target, "precomputed": sample})
            groups[select_width_bucket_v3(sample["image_width"])].append(i)
            continue
        strokes = record_strokes_to_arrays(rec)
        times = _extract_times(rec)
        row: dict[str, Any] = {"id": str(rec.get("id", i)), "target": target, "strokes": strokes, "times": times}
        img, w = _row_vision(row)
        row["_img"] = img
        row["_w"] = w
        work.append(row)
        groups[select_width_bucket_v3(w)].append(i)

    batches = [
        idxs[s : s + batch_size]
        for b in sorted(groups)
        for idxs in (groups[b],)
        for s in range(0, len(idxs), batch_size)
    ]

    preds: list[dict[str, Any] | None] = [None] * len(recs)
    for idxs in batches:
        batch = featurize_eval_rows([work[i] for i in idxs], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
        inputs = {
            k: (batch[k].to(device, non_blocking=True) if batch[k] is not None else None)
            for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
        }
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem, mem_mask, _ = model.encode(**inputs, modality_mode="auto")
            ids = model.decoder.decode_greedy_cached(
                mem,
                mem_mask,
                bos_id=tok.bos_l2r_id,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
                max_tokens=max_tokens,
            ).cpu().tolist()
        for i, seq in zip(idxs, ids):
            pred_tex = tok.decode(seq)
            tgt_tex = work[i]["target"]
            std_exact = tokenize_latex(safe_standardize_v3(pred_tex)) == tokenize_latex(safe_standardize_v3(tgt_tex))
            vlm_exact = _normalize_for_vlm_compare(pred_tex) == _normalize_for_vlm_compare(tgt_tex)
            preds[i] = {
                "pred": pred_tex,
                "std_v3_exact": bool(std_exact),
                "vlm_norm_exact": bool(vlm_exact),
                "terminated": bool(tok.eos_id in seq),
            }

    return [(recs[i], preds[i] or {"pred": "", "std_v3_exact": False, "vlm_norm_exact": False, "terminated": False}) for i in range(len(recs))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score InkForge synthetic JSONLs with InkTeX v3 soup_top3.pt")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--v3-ckpt", type=Path, required=True)
    parser.add_argument("--out-disagree", type=Path, required=True)
    parser.add_argument("--out-agree", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--prep-workers", type=int, default=4, help="CPU processes for raster + stroke chunks (0 = in-process)")
    args = parser.parse_args()

    args.out_disagree.parent.mkdir(parents=True, exist_ok=True)
    args.out_agree.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    for p in (args.out_disagree, args.out_agree):
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        done_ids.add(str(json.loads(line).get("id", "")))
                    except Exception:
                        continue

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v3-prescore] Loading {args.v3_ckpt} on {device} (resuming past {len(done_ids):,} done)...", flush=True)
    model, tok, _ = load_v3_checkpoint(args.v3_ckpt, device=device)
    model.eval()

    n_agree = 0
    n_disagree = 0
    n_std_exact = 0
    t0 = time.perf_counter()

    with (
        args.out_disagree.open("a", encoding="utf-8") as fd,
        args.out_agree.open("a", encoding="utf-8") as fa,
        InkPrepPool(args.prep_workers) as prep_pool,
    ):
        for chunk in _iter_chunks(args.inputs, done_ids, args.chunk_size, max_samples=args.max_samples):
            scored = score_chunk(chunk, model, tok, device, batch_size=args.batch_size, prep_pool=prep_pool)
            for rec, info in scored:
                rec.setdefault("metadata", {})["inktex_v3_score"] = info
                if info["std_v3_exact"]:
                    n_std_exact += 1
                if info["vlm_norm_exact"]:
                    fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_agree += 1
                else:
                    fd.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_disagree += 1
            fd.flush()
            fa.flush()
            tot = n_agree + n_disagree
            elapsed = max(1e-6, time.perf_counter() - t0)
            print(
                f"[v3-prescore] {tot:,} scored | agree={n_agree:,} ({100*n_agree/max(1,tot):.1f}%) | "
                f"disagree={n_disagree:,} ({100*n_disagree/max(1,tot):.1f}%) | "
                f"std_v3={100*n_std_exact/max(1,tot):.1f}% | {tot/elapsed:.1f} eq/s",
                flush=True,
            )

    tot = n_agree + n_disagree
    elapsed = max(1e-6, time.perf_counter() - t0)
    print(
        f"[v3-prescore] DONE {tot:,} rows in {elapsed/60:.1f}m | agree={n_agree:,} | disagree={n_disagree:,} | "
        f"std_v3={100*n_std_exact/max(1,tot):.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
