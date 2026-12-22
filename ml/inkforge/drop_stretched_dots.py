"""Derive a keep list without the composed rows whose dots were stretched to letter height.

Both composers scaled a donor `\\cdot` / `\\ldots` glyph up to the height of a letter, so the ink shows a long line, a box or two far-apart
dots, and a diagonal scatter instead of an ellipsis. Measured on all 1,470 rows with these four labels in `keep_clean_v2`, no row was
intact, while the other composed formulas with dots looked fine. So the label identifies the defect.

`redraw_small_marks.py` repairs these rows instead of dropping them and is the better choice.

The input files are not changed. Feed the output to `build_clean_cache_v4.py --keep-jsonl` with a new `--out-cache`. Write it next to the
audit files: the builder looks for them there.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from typing import Sequence

DEFAULT_KEEP = Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data\human_cache_audit\keep_clean_v2_indices.jsonl")
STRETCHED = {
    ("composed", r"\vec{u}\cdot\vec{v}=0"), ("composed", r"\vec{a}\cdot\vec{b}=0"),
    ("composed_v3", r"lim_{x\rightarrow\infty}\ldots"), ("composed_v3", r"lim_{u\rightarrow\infty}\ldots"),
}


def main(argv: Sequence[str] | None = None) -> dict[tuple[str, str], int]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep-jsonl", type=Path, default=DEFAULT_KEEP)
    p.add_argument("--out-jsonl", type=Path, required=True)
    args = p.parse_args(argv)
    if args.out_jsonl.exists():
        raise SystemExit(f"{args.out_jsonl} already exists; refusing to overwrite it.")

    with args.keep_jsonl.open("r", encoding="utf-8") as f:
        keep = [json.loads(line) for line in f if line.strip()]
    bad: dict[tuple[str, int], tuple[str, str]] = {}
    for name in sorted({str(r["audit_file"]) for r in keep}):
        with args.keep_jsonl.with_name(name).open("r", encoding="utf-8") as f:
            for line in f:
                if "composed" in line:
                    r = json.loads(line)
                    if (r["source"], r["latex"]) in STRETCHED:
                        bad[name, int(r["sample_idx"])] = (r["source"], r["latex"])

    dropped: Counter[tuple[str, str]] = Counter()
    kept = 0
    tmp = args.out_jsonl.with_name(args.out_jsonl.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in keep:
            if r.get("keep_clean_v2") is True:
                key = bad.get((r["audit_file"], int(r["sample_idx"])))
                if key:
                    dropped[key] += 1
                    r = {**r, "keep_clean_v2": False, "drop_reason": "stretched_dot"}
                else:
                    kept += 1
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, args.out_jsonl)
    for (src, latex), n in sorted(dropped.items()):
        print(f"[stretched-dots] {src:12s} {latex:36s} -{n:,}", flush=True)
    print(f"[stretched-dots] kept {kept + dropped.total():,} -> {kept:,} (-{dropped.total():,}) -> {args.out_jsonl}", flush=True)
    return dict(dropped)


if __name__ == "__main__":
    main()
