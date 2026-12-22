"""CROHME training equations (human ink, train split only) in page-array format: one equation per "page".

    python -m v4.coordinator.import_crohme --out E:/math-recogniser-training/inktex_v4/phase6_coordinator/data/crohme
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.schema import CLASS_ID, STROKE_COLUMNS  # noqa: E402

SRC = Path(r"E:\math-recogniser-datasets\canonical\crohme23\train.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-strokes", type=int, default=90)
    args = ap.parse_args()
    points, lens, counts, writers, docs = [], [], [], [], []
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train" or r.get("synthetic"):
                raise ValueError(f"unexpected row {r['id']}: only human training ink belongs here")
            st = [np.array([(p["x"], p["y"], 0.0) for p in s["points"]], dtype=np.float32) for s in r["strokes"] if s["points"]]
            if not 1 <= len(st) <= args.max_strokes:
                continue
            points += st
            lens += [len(s) for s in st]
            counts.append(len(st))
            writers.append(r.get("writerId") or "")
            docs.append(r["id"])
    n = sum(counts)
    meta = np.full((n, len(STROKE_COLUMNS)), -1, dtype=np.int32)
    meta[:, 0], meta[:, 1] = CLASS_ID["math"], 0
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "train.npz", points=np.concatenate(points), stroke_lens=np.array(lens, np.int32),
             page_strokes=np.array(counts, np.int32), meta=meta, columns=np.array(STROKE_COLUMNS), docs=np.array(docs), writers=np.array(writers))
    known = [w for w in writers if w]
    print(f"[crohme] equations={len(counts):,} strokes={n:,} with_writer={len(known):,} writers={len(set(known))}")


if __name__ == "__main__":
    main()
