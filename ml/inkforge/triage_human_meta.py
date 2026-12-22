"""Item #3A: Blind Meta Muse Ember 1.1 Human Disagreement Triage (Train Splits ONLY).

Cross-checks high-loss / InkTeX-disagreement human training rows from
`v3-shards/train_online_human` (e.g. `mined_hard_negs.jsonl`) using blind
Meta Muse Ember 1.1 transcription to separate:
  1. `quarantine_likely_mislabeled`: Muse == InkTeX != GT  (likely bad human GT label)
  2. `confirmed_hard_clean`:         Muse == GT != InkTeX  (genuine hard clean example)
  3. `ambiguous_illegible`:          Muse != GT and Muse != InkTeX

STRICT GUARDRAIL: Only operates on `train_online_human` shards; refuses val/test splits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import threading
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.verify_openrouter import (  # noqa: E402
    DEFAULT_META_MODELS,
    _RateLimiter,
    _extract_verdict_dict,
    _normalize_for_vlm_compare,
    call_openrouter_audit_grid,
)
from v3.tokenizer_v3 import LatexTokenizerV3  # noqa: E402

ALLOWED_TRAIN_SOURCES = frozenset({"mathwriting_train", "crohme_train", "hwrt_train"})


def raster_png_to_rgb_tile(png_bytes: bytes, label: str, *, tile_w: int = 900, tile_h: int = 240) -> Image.Image:
    """Convert an InkTeX v3 LA/L raster PNG (ink=high on dark bg) into crisp black-on-white RGB tile."""
    img = Image.open(io.BytesIO(png_bytes))
    arr = np.asarray(img)
    if arr.ndim == 3:
        ink = arr[:, :, 0]
    else:
        ink = arr
    # InkTeX v3 rasters store white ink (255) on black bg (0); invert when mean < 128
    if float(ink.mean()) < 128.0:
        gray = 255 - ink
    else:
        gray = ink

    # Tight crop around ink with padding so small symbols are crisp & readable
    ys, xs = np.where(gray < 245)
    if len(xs) > 0 and len(ys) > 0:
        pad_px = 6
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(gray.shape[1], int(xs.max()) + pad_px + 1)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(gray.shape[0], int(ys.max()) + pad_px + 1)
        crop = Image.fromarray(gray[y0:y1, x0:x1], mode="L")
    else:
        crop = Image.fromarray(gray, mode="L")

    header_h = 26
    margin = 12
    avail_w = tile_w - 2 * margin
    avail_h = tile_h - header_h - 2 * margin
    cw, ch = max(1, crop.width), max(1, crop.height)
    scale = min(avail_w / cw, avail_h / ch, 2.2)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.BICUBIC)

    tile = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
    draw = ImageDraw.Draw(tile)
    draw.rectangle([(0, 0), (tile_w - 1, tile_h - 1)], outline=(190, 198, 210), width=1)
    draw.rectangle([(0, 0), (tile_w - 1, header_h)], fill=(240, 243, 248))
    draw.text((10, 6), label, fill=(25, 35, 55))
    paste_x = margin + (avail_w - nw) // 2
    paste_y = header_h + margin + (avail_h - nh) // 2
    tile.paste(resized.convert("RGB"), (paste_x, paste_y))
    return tile


def render_png_grid(png_list: Sequence[bytes], *, tile_w: int = 900, tile_h: int = 240) -> bytes:
    n = len(png_list)
    cols = 1 if n <= 3 else (2 if n <= 6 else 3)
    rows = max(1, (n + cols - 1) // cols)
    pad = 8
    canvas = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + pad) + pad), (232, 235, 240))
    for idx, pb in enumerate(png_list):
        r, c = divmod(idx, cols)
        tile = raster_png_to_rgb_tile(pb, f"#{idx + 1}", tile_w=tile_w, tile_h=tile_h)
        canvas.paste(tile, (pad + c * (tile_w + pad), pad + r * (tile_h + pad)))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def classify_triage(muse_latex: str, gt_latex: str, inktex_latex: str) -> tuple[str, bool, bool]:
    m_toks = _normalize_for_vlm_compare(muse_latex)
    g_toks = _normalize_for_vlm_compare(gt_latex)
    i_toks = _normalize_for_vlm_compare(inktex_latex)
    if bool(g_toks) and (g_toks == i_toks):
        return "case_or_alias_only", (m_toks == g_toks), (m_toks == i_toks)
    eq_gt = bool(g_toks) and (m_toks == g_toks)
    eq_inktex = bool(i_toks) and (m_toks == i_toks)
    if eq_gt:
        return "confirmed_hard_clean", True, False
    if eq_inktex:
        return "quarantine_likely_mislabeled", False, True
    return "ambiguous_illegible", False, False


def _assert_train_only_dir(shards_dir: Path) -> None:
    low = str(shards_dir).lower()
    if "val" in low or "test" in low or "train_online_human" not in low:
        raise ValueError(f"Refusing non-train_online_human shards dir: {shards_dir}")


def _load_disagreement_rows(
    mined_jsonl: Path,
    tok: LatexTokenizerV3,
    done_ids: set[str],
    *,
    include_gold_not_in_beam: bool = True,
    max_samples: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with mined_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            src = str(rec.get("source", ""))
            if src not in ALLOWED_TRAIN_SOURCES:
                raise ValueError(f"Blocked disallowed source in triage: {src!r}")
            cands = rec.get("cands", [])
            top1_wrong = bool(cands) and (not bool(cands[0].get("is_gold", False)))
            gold_missing = not bool(rec.get("gold_in_beam", True))
            if not (top1_wrong or (include_gold_not_in_beam and gold_missing)):
                continue
            rid = str(rec["id"])
            if rid in done_ids:
                continue
            gt_latex = tok.decode(rec["gold_ids"])
            inktex_latex = tok.decode(cands[0]["ids"]) if cands else ""
            rows.append(
                {
                    "id": rid,
                    "shard": str(rec["shard"]),
                    "key": str(rec["key"]),
                    "source": src,
                    "writer_id": rec.get("writer_id"),
                    "gt_latex": gt_latex,
                    "inktex_latex": inktex_latex,
                    "gold_in_beam": bool(rec.get("gold_in_beam", False)),
                    "gold_bi_l2r": rec.get("gold_bi_l2r"),
                    "top1_bi_l2r": cands[0].get("bi_l2r") if cands else None,
                    "top1_ed": cands[0].get("ed") if cands else None,
                }
            )
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def _extract_pngs_for_rows(shards_dir: Path, rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], bytes]]:
    by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_shard[r["shard"]].append(r)

    extracted: list[tuple[dict[str, Any], bytes]] = []
    for shard_name in sorted(by_shard.keys()):
        tar_path = shards_dir / shard_name
        wanted = {r["key"]: r for r in by_shard[shard_name]}
        with tarfile.open(tar_path, "r") as tf:
            for key, r in wanted.items():
                try:
                    png_b = tf.extractfile(f"{key}.png").read()
                    # Also pull original unstandardized latex if present
                    meta_f = tf.extractfile(f"{key}.json")
                    if meta_f is not None:
                        meta = json.loads(meta_f.read().decode("utf-8"))
                        r["raw_latex"] = str(meta.get("latex", ""))
                        r["ink_hash"] = meta.get("ink_hash")
                    extracted.append((r, png_b))
                except KeyError:
                    continue
    return extracted


def _process_batch(
    batch: list[tuple[dict[str, Any], bytes]],
    *,
    api_key: str,
    models: Sequence[str],
    reasoning_effort: str,
    recheck_non_match: bool,
    rate_limiter: _RateLimiter,
) -> tuple[list[dict[str, Any]], int]:
    pngs = [pb for _, pb in batch]
    targets = [r["gt_latex"] for r, _ in batch]
    grid_bytes = render_png_grid(pngs)
    verdicts, used_model = call_openrouter_audit_grid(
        grid_bytes,
        targets,
        api_key,
        models=models,
        provider="meta",
        mode="blind",
        reasoning_effort=reasoning_effort,
        rate_limiter=rate_limiter,
    )
    calls = 1
    out: list[dict[str, Any]] = []
    for idx, (rec, pb) in enumerate(batch, start=1):
        v = verdicts.get(idx, _extract_verdict_dict({"ok": False, "latex": ""}))
        muse_tex = str(v.get("latex", ""))
        cat, eq_gt, eq_ink = classify_triage(muse_tex, rec["gt_latex"], rec["inktex_latex"])
        recheck_info: dict[str, Any] | None = None

        # High-res single recheck whenever Pass-1 disagrees with GT (both quarantine & ambiguous)
        if recheck_non_match and not eq_gt:
            try:
                single_png = render_png_grid([pb], tile_w=960, tile_h=320)
                rv_map, r_model = call_openrouter_audit_grid(
                    single_png,
                    [rec["gt_latex"]],
                    api_key,
                    models=models,
                    provider="meta",
                    mode="blind",
                    reasoning_effort=reasoning_effort,
                    rate_limiter=rate_limiter,
                )
                calls += 1
                rv = rv_map[1]
                r_tex = str(rv.get("latex", ""))
                if rv.get("missing") or not r_tex.strip():
                    raise RuntimeError("recheck returned no reading; keeping the pass-1 result")
                r_cat, r_eq_gt, r_eq_ink = classify_triage(r_tex, rec["gt_latex"], rec["inktex_latex"])
                recheck_info = {
                    "model": r_model,
                    "latex": r_tex,
                    "category": r_cat,
                    "eq_gt": r_eq_gt,
                    "eq_inktex": r_eq_ink,
                    "legibility": rv.get("legibility"),
                    "naturalness": rv.get("naturalness"),
                    "overlap_or_clipping": bool(rv.get("overlap_or_clipping", False)),
                    "baseline_drift": bool(rv.get("baseline_drift", False)),
                    "style": str(rv.get("style", "")),
                    "reason": str(rv.get("reason", "")),
                }
                # Trust high-res isolated single-tile view as final verdict
                muse_tex = r_tex
                cat, eq_gt, eq_ink = r_cat, r_eq_gt, r_eq_ink
                v = {
                    **v,
                    "legibility": rv.get("legibility") if rv.get("legibility") is not None else v.get("legibility"),
                    "naturalness": rv.get("naturalness") if rv.get("naturalness") is not None else v.get("naturalness"),
                    "overlap_or_clipping": bool(rv.get("overlap_or_clipping", v.get("overlap_or_clipping", False))),
                    "baseline_drift": bool(rv.get("baseline_drift", v.get("baseline_drift", False))),
                    "style": rv.get("style") or v.get("style", ""),
                }
            except Exception as e:
                recheck_info = {"error": str(e)}

        if v.get("missing") and (recheck_info is None or "error" in recheck_info):
            continue  # neither pass judged it: not written, so the next resume retries it
        out.append(
            {
                **rec,
                "triage": {
                    "model": used_model,
                    "category": cat,
                    "muse_latex": muse_tex,
                    "muse_eq_gt": eq_gt,
                    "muse_eq_inktex": eq_ink,
                    "legibility": v.get("legibility"),
                    "naturalness": v.get("naturalness"),
                    "overlap_or_clipping": bool(v.get("overlap_or_clipping", False)),
                    "baseline_drift": bool(v.get("baseline_drift", False)),
                    "style": str(v.get("style", "")),
                    **({"recheck": recheck_info} if recheck_info is not None else {}),
                },
            }
        )
    return out, calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage train_online_human disagreements via blind Meta Muse Ember 1.1")
    parser.add_argument("--mined-jsonl", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--v3-ckpt", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--tiles-per-call", type=int, default=3)
    parser.add_argument("--rpm", type=float, default=70.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--no-recheck", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    _assert_train_only_dir(args.shards_dir)
    api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit("Empty API key file.")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if args.out_jsonl.is_file():
        with args.out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(str(json.loads(line).get("id", "")))
                except Exception:
                    continue

    ckpt = torch.load(args.v3_ckpt, map_location="cpu", weights_only=False)
    tok = LatexTokenizerV3.from_dict(ckpt["tokenizer"])
    del ckpt

    rows = _load_disagreement_rows(args.mined_jsonl, tok, done_ids, max_samples=args.max_samples)
    if not rows:
        print(f"[human-triage] Nothing left to triage (done={len(done_ids)}).")
        return

    # Locally record case/alias-only disagreements without spending VLM calls
    local_alias_rows: list[dict[str, Any]] = []
    substantive_rows: list[dict[str, Any]] = []
    for r in rows:
        if _normalize_for_vlm_compare(r["gt_latex"]) == _normalize_for_vlm_compare(r["inktex_latex"]):
            local_alias_rows.append(r)
        else:
            substantive_rows.append(r)

    if local_alias_rows:
        with args.out_jsonl.open("a", encoding="utf-8") as fout:
            for r in local_alias_rows:
                fout.write(
                    json.dumps(
                        {
                            **r,
                            "triage": {
                                "model": "local_norm",
                                "category": "case_or_alias_only",
                                "muse_latex": "",
                                "muse_eq_gt": False,
                                "muse_eq_inktex": False,
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"[human-triage] Tagged {len(local_alias_rows):,} case_or_alias_only rows locally (0 API calls).", flush=True)

    rows = substantive_rows
    if not rows:
        print("[human-triage] No substantive disagreements remaining.")
        return

    print(f"[human-triage] Extracting {len(rows):,} PNGs from {args.shards_dir}...", flush=True)
    items = _extract_pngs_for_rows(args.shards_dir, rows)
    print(f"[human-triage] Extracted {len(items):,} items. Starting Meta muse-ember-1.1 (rpm={args.rpm}, workers={args.workers})...", flush=True)

    rate_limiter = _RateLimiter(rpm=args.rpm)
    batches = [items[i : i + args.tiles_per_call] for i in range(0, len(items), args.tiles_per_call)]
    counts = Counter()
    total_calls = 0
    t0 = time.perf_counter()
    lock = threading.Lock()

    with args.out_jsonl.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            in_flight: set[Future[tuple[list[dict[str, Any]], int]]] = set()
            max_in_flight = max(2, args.workers * 2)
            for b in batches:
                fut = pool.submit(
                    _process_batch,
                    b,
                    api_key=api_key,
                    models=DEFAULT_META_MODELS,
                    reasoning_effort=args.reasoning_effort,
                    recheck_non_match=(not args.no_recheck),
                    rate_limiter=rate_limiter,
                )
                in_flight.add(fut)
                if len(in_flight) >= max_in_flight:
                    done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for df in done_futs:
                        try:
                            res_list, calls = df.result()
                        except Exception as e:
                            print(f"[human-triage] WARNING batch failed (will retry on resume): {e}", flush=True)
                            continue
                        with lock:
                            for r in res_list:
                                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                                counts[r["triage"]["category"]] += 1
                            fout.flush()
                            total_calls += calls
                            done_n = sum(counts.values())
                            mins = max(1e-6, (time.perf_counter() - t0) / 60.0)
                            if done_n % 30 < args.tiles_per_call or done_n == len(items):
                                print(
                                    f"[human-triage] {done_n}/{len(items)} | "
                                    f"quarantine={counts['quarantine_likely_mislabeled']} "
                                    f"hard_clean={counts['confirmed_hard_clean']} "
                                    f"ambig={counts['ambiguous_illegible']} | "
                                    f"{done_n/mins:.0f} eq/min ({total_calls/mins:.1f} RPM)",
                                    flush=True,
                                )
            while in_flight:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for df in done_futs:
                    try:
                        res_list, calls = df.result()
                    except Exception as e:
                        print(f"[human-triage] WARNING batch failed (will retry on resume): {e}", flush=True)
                        continue
                    with lock:
                        for r in res_list:
                            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                            counts[r["triage"]["category"]] += 1
                        fout.flush()
                        total_calls += calls

    mins = max(1e-6, (time.perf_counter() - t0) / 60.0)
    print(
        f"[human-triage] DONE {sum(counts.values())}/{len(items)} in {mins:.1f}m | "
        f"quarantine={counts['quarantine_likely_mislabeled']} "
        f"hard_clean={counts['confirmed_hard_clean']} "
        f"ambig={counts['ambiguous_illegible']} | calls={total_calls}",
        flush=True,
    )


if __name__ == "__main__":
    main()
