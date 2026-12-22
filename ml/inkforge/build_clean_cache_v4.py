"""Phase 3 Data Prep: Build clean `inkforge_data_v4_clean_v2` cache (688,140 clean rows + 10-axis DNA vectors).

Filters `inkforge_data_v3_spelled/train` strictly via `keep_clean_v3_indices.jsonl`: the Sonnet-calibrated
`keep_clean_v2` list (drops 250,535 scribbled/corrupted rows, especially 28.8% of `mw_synthetic` and 25.1% of `mathwriting`)
minus 1,470 composed rows with stretched dots (`drop_stretched_dots.py`). Refuses to write into an existing cache. It
copies `val/` and `tokenizer.json` untouched, and attaches compact 10-axis disentangled identity/neatness
conditioning arrays from `handwriting_dna_60k.jsonl` (100% drop-in compatible with `InkForgeDataset`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.tokenizer import InkForgeTokenizer  # noqa: E402

ASPECT_MAP = {"condensed": -1.0, "normal": 0.0, "wide": 1.0}
FLOURISH_MAP = {"plain_print": 0, "cursive_math": 1, "hooked_serif": 2}
SPACING_MAP = {"cramped": -1.0, "balanced": 0.0, "airy": 1.0}

# 10-axis disentangled vector layout (12 float32 dims):
#   Identity axes [0..5]: slant/2, (angularity-3)/2, aspect (-1..1), flourish one-hot (3 dims)
#   Quality/Neatness axes [6..11]: (baseline_straightness-3)/2, spacing (-1..1),
#                                  (script_clarity-3)/2, (fraction_neatness-3)/2,
#                                  (aesthetic_neatness-3)/2, has_distinctive_glyphs (0/1)
DNA_DIM = 12


def encode_dna_row(r: dict[str, Any]) -> np.ndarray:
    v = np.zeros(DNA_DIM, dtype=np.float32)
    v[0] = float(r.get("slant", 0)) / 2.0
    v[1] = (float(r.get("angularity", 3)) - 3.0) / 2.0
    v[2] = ASPECT_MAP.get(str(r.get("aspect_ratio", "normal")), 0.0)
    fl = FLOURISH_MAP.get(str(r.get("flourish_style", "plain_print")), 0)
    v[3 + fl] = 1.0
    v[6] = (float(r.get("baseline_straightness", 3)) - 3.0) / 2.0
    v[7] = SPACING_MAP.get(str(r.get("spacing_balance", "balanced")), 0.0)
    v[8] = (float(r.get("script_clarity", 3)) - 3.0) / 2.0
    v[9] = (float(r.get("fraction_neatness", 3)) - 3.0) / 2.0
    v[10] = (float(r.get("aesthetic_neatness", 3)) - 3.0) / 2.0
    glyphs = r.get("distinctive_glyphs") or []
    v[11] = 1.0 if (glyphs and glyphs != ["none"]) else 0.0
    return v


class CacheAlignmentError(RuntimeError):
    """The audit rows describe other samples than the ones stored at their `sample_idx` in the source cache."""


def validate_audit_alignment(
    src_cache: Path,
    jsonl_paths: Sequence[Path],
    *,
    label_samples: int = 50_000,
    max_examples: int = 5,
) -> dict[str, dict[str, int]]:
    """Check that `sample_idx` in the audit files still points at the audited cache rows; raise `CacheAlignmentError` if any row differs.

    `source`, `writer_id` and `n_points` are compared for every row that has them, the decoded label for ~`label_samples` evenly spaced rows
    per file. Files without any of these fields only get an index range check and a warning.
    """
    tr = src_cache / "train"
    sources = list(json.loads((src_cache / "meta.json").read_text(encoding="utf-8"))["sources"])
    src_ids = np.load(tr / "source_ids.npy").tolist()
    w_ids = np.load(tr / "writer_ids.npy").tolist()
    n_points = np.diff(np.load(tr / "pt_offsets.npy")).tolist()
    toks = np.load(tr / "tokens.npy", mmap_mode="r")
    tok_off = np.load(tr / "tok_offsets.npy")
    tok = InkForgeTokenizer.load(src_cache / "tokenizer.json")
    n_rows = len(src_ids)
    n_meta = int(json.loads((src_cache / "meta.json").read_text(encoding="utf-8"))["train_samples"])
    if n_rows != n_meta:
        raise CacheAlignmentError(f"{src_cache}: meta.json says {n_meta:,} train rows, the arrays hold {n_rows:,}.")

    report: dict[str, dict[str, int]] = {}
    examples: list[str] = []
    n_bad = 0
    for path in jsonl_paths:
        with path.open("rb") as f:
            n_lines = sum(1 for _ in f)
        stride = max(1, n_lines // max(1, label_samples))
        checked = Counter()
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                r = json.loads(line)
                idx = int(r["sample_idx"])
                checked["rows"] += 1
                if not 0 <= idx < n_rows:
                    diffs = [f"index outside the cache ({n_rows:,} rows)"]
                else:
                    pairs = []
                    if "source" in r:
                        pairs.append(("source", r["source"], sources[src_ids[idx]]))
                    if "writer_id" in r:
                        pairs.append(("writer_id", int(r["writer_id"]), w_ids[idx]))
                    if "n_points" in r:
                        pairs.append(("n_points", int(r["n_points"]), n_points[idx]))
                    if "latex" in r and i % stride == 0:
                        pairs.append(("latex", r["latex"], tok.decode(toks[int(tok_off[idx]) : int(tok_off[idx + 1])].tolist())))
                    checked.update(name for name, _, _ in pairs)
                    diffs = [f"{name}: audit={a!r} cache={c!r}" for name, a, c in pairs if a != c]
                if diffs:
                    n_bad += 1
                    if len(examples) < max_examples:
                        examples.append(f"{path.name} sample_idx={idx}: " + "; ".join(diffs))
        report[path.name] = dict(checked)
        if checked["rows"] and set(checked) == {"rows"}:
            print(f"[cache-v4] WARNING: {path.name} has no identity fields; only its index range was checked.", flush=True)
    if n_bad:
        raise CacheAlignmentError(
            f"{n_bad:,} audit rows do not match {src_cache} (was the cache rebuilt after the audit?). Nothing was written. Examples:\n  "
            + "\n  ".join(examples)
        )
    return report


def audit_files_of(keep_jsonl: Path) -> list[Path]:
    """The audit files named by `audit_file` in the keep list: they carry the identity fields the keep list itself lacks."""
    names: set[str] = set()
    with keep_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                names.add(str(json.loads(line).get("audit_file") or ""))
    paths = [keep_jsonl.with_name(n) for n in sorted(names - {""})]
    for p in paths:
        if not p.is_file():
            print(f"[cache-v4] WARNING: audit file {p} not found; its rows are checked by source only.", flush=True)
    return [p for p in paths if p.is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean InkForge v4 cache + 10-axis DNA conditioning arrays")
    parser.add_argument("--src-cache", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_data_v3_spelled"))
    parser.add_argument(
        "--keep-jsonl",
        type=Path,
        default=Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data\human_cache_audit\keep_clean_v3_indices.jsonl"),
    )
    parser.add_argument(
        "--dna-jsonl",
        type=Path,
        default=Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data\personalization_dna\handwriting_dna_60k.jsonl"),
    )
    parser.add_argument("--out-cache", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_data_v4_clean_v2"))
    parser.add_argument("--dry-run", action="store_true", help="Validate the audit against the cache and print the kept counts; write nothing")
    args = parser.parse_args()
    if args.out_cache.resolve() == args.src_cache.resolve():
        raise SystemExit("--out-cache must differ from --src-cache.")
    if not args.dry_run and (args.out_cache / "meta.json").exists():
        raise SystemExit(f"{args.out_cache} already holds a cache; refusing to overwrite it. Pass a new --out-cache.")

    t0 = time.perf_counter()
    # 1. Validate the audit and pick the kept rows before anything is written
    dna_paths = [args.dna_jsonl] if args.dna_jsonl.is_file() else []
    checked = validate_audit_alignment(args.src_cache, [args.keep_jsonl, *audit_files_of(args.keep_jsonl), *dna_paths])
    print(f"[cache-v4] Audit rows match the cache: {checked}", flush=True)

    meta = json.loads((args.src_cache / "meta.json").read_text(encoding="utf-8"))
    sources = list(meta["sources"])
    n_orig = int(meta["train_samples"])
    print(f"[cache-v4] Source cache: {n_orig:,} train rows | loading {args.keep_jsonl.name}...", flush=True)

    keep_mask = np.zeros(n_orig, dtype=bool)
    audited_mask = np.zeros(n_orig, dtype=bool)
    with args.keep_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            idx = int(r["sample_idx"])
            audited_mask[idx] = True
            keep_mask[idx] = r.get("keep_clean_v2") is True  # the latest verdict wins
    # Keep unaudited tail rows (tiny ~144 rows) conservatively only if any exist? Better: strictly audited keep_clean_v2!
    kept_indices = np.flatnonzero(keep_mask)
    n_kept = len(kept_indices)
    print(
        f"[cache-v4] Audited={int(audited_mask.sum()):,}/{n_orig:,} | Kept={n_kept:,} ({100*n_kept/n_orig:.1f}%) | Dropped={n_orig-n_kept:,}",
        flush=True,
    )
    if args.dry_run:
        return

    args.out_cache.mkdir(parents=True, exist_ok=True)
    out_tr = args.out_cache / "train"
    out_tr.mkdir(parents=True, exist_ok=True)

    # Copy untouched val/ and tokenizer.json
    shutil.copy2(args.src_cache / "tokenizer.json", args.out_cache / "tokenizer.json")
    if (args.out_cache / "val").exists():
        shutil.rmtree(args.out_cache / "val")
    shutil.copytree(args.src_cache / "val", args.out_cache / "val")

    # 2. Load 10-axis handwriting DNA profiles
    sample_dna: dict[int, np.ndarray] = {}
    writer_dna_acc: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    if args.dna_jsonl.is_file():
        with args.dna_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                idx = int(r["sample_idx"])
                vec = encode_dna_row(r)
                sample_dna[idx] = vec
                wid = int(r.get("writer_id", 0))
                if wid > 0:
                    writer_dna_acc[(str(r.get("source", "")), wid)].append(vec[:6])
    writer_id_mean = {k: np.mean(vs, axis=0).astype(np.float32) for k, vs in writer_dna_acc.items()}
    print(f"[cache-v4] Loaded {len(sample_dna):,} per-sample DNA vectors + {len(writer_id_mean):,} writer identity profiles", flush=True)

    # 3. Slice & pack clean train arrays
    tr = args.src_cache / "train"
    xy = np.load(tr / "points_xy.npy", mmap_mode="r")
    pen = np.load(tr / "points_pen.npy", mmap_mode="r")
    pt_off = np.load(tr / "pt_offsets.npy")
    toks = np.load(tr / "tokens.npy", mmap_mode="r")
    tok_off = np.load(tr / "tok_offsets.npy")
    src_ids = np.load(tr / "source_ids.npy")
    w_ids = np.load(tr / "writer_ids.npy")
    row_tags = np.load(tr / "row_tags.npy") if (tr / "row_tags.npy").is_file() else None
    if (tr / "writer_names.json").is_file():
        shutil.copy2(tr / "writer_names.json", out_tr / "writer_names.json")

    pt_lens = (pt_off[kept_indices + 1] - pt_off[kept_indices]).astype(np.int64)
    tok_lens = (tok_off[kept_indices + 1] - tok_off[kept_indices]).astype(np.int64)
    new_pt_off = np.zeros(n_kept + 1, dtype=np.int64)
    np.cumsum(pt_lens, out=new_pt_off[1:])
    new_tok_off = np.zeros(n_kept + 1, dtype=np.int64)
    np.cumsum(tok_lens, out=new_tok_off[1:])

    new_xy = np.empty((int(new_pt_off[-1]), 2), dtype=xy.dtype)
    new_pen = np.empty((int(new_pt_off[-1]),), dtype=pen.dtype)
    new_toks = np.empty((int(new_tok_off[-1]),), dtype=toks.dtype)
    dna_feats = np.zeros((n_kept, DNA_DIM), dtype=np.float32)
    dna_full_mask = np.zeros(n_kept, dtype=np.uint8)
    dna_id_mask = np.zeros(n_kept, dtype=np.uint8)

    new_src_counts = Counter()
    for new_i, old_i_np in enumerate(kept_indices):
        old_i = int(old_i_np)
        p0, p1 = int(pt_off[old_i]), int(pt_off[old_i + 1])
        np0, np1 = int(new_pt_off[new_i]), int(new_pt_off[new_i + 1])
        new_xy[np0:np1] = xy[p0:p1]
        new_pen[np0:np1] = pen[p0:p1]

        t0_i, t1_i = int(tok_off[old_i]), int(tok_off[old_i + 1])
        nt0, nt1 = int(new_tok_off[new_i]), int(new_tok_off[new_i + 1])
        new_toks[nt0:nt1] = toks[t0_i:t1_i]

        sname = sources[int(src_ids[old_i])]
        new_src_counts[sname] += 1

        if old_i in sample_dna:
            dna_feats[new_i] = sample_dna[old_i]
            dna_full_mask[new_i] = 1
            dna_id_mask[new_i] = 1
        else:
            wid = int(w_ids[old_i])
            w_vec = writer_id_mean.get((sname, wid))
            if w_vec is not None:
                dna_feats[new_i, :6] = w_vec
                dna_id_mask[new_i] = 1

    np.save(out_tr / "points_xy.npy", new_xy)
    np.save(out_tr / "points_pen.npy", new_pen)
    np.save(out_tr / "pt_offsets.npy", new_pt_off)
    np.save(out_tr / "tokens.npy", new_toks)
    np.save(out_tr / "tok_offsets.npy", new_tok_off)
    np.save(out_tr / "source_ids.npy", src_ids[kept_indices])
    np.save(out_tr / "writer_ids.npy", w_ids[kept_indices])
    if row_tags is not None:
        np.save(out_tr / "row_tags.npy", row_tags[kept_indices])
    np.save(out_tr / "dna_features.npy", dna_feats)
    np.save(out_tr / "dna_full_mask.npy", dna_full_mask)
    np.save(out_tr / "dna_id_mask.npy", dna_id_mask)
    np.save(out_tr / "orig_sample_indices.npy", kept_indices.astype(np.int64))

    new_meta = {
        **meta,
        "format": "inkforge-cache-v4-clean",
        "train_samples": n_kept,
        "orig_train_samples": n_orig,
        "dropped_junk_samples": n_orig - n_kept,
        "train_source_counts": dict(new_src_counts),
        "dna_dim": DNA_DIM,
        "dna_full_labeled": int(dna_full_mask.sum()),
        "dna_identity_labeled": int(dna_id_mask.sum()),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (args.out_cache / "meta.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")
    print(
        f"[cache-v4] DONE in {time.perf_counter()-t0:.1f}s -> {args.out_cache} | "
        f"kept={n_kept:,} | dna_full={int(dna_full_mask.sum()):,} dna_id={int(dna_id_mask.sum()):,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
