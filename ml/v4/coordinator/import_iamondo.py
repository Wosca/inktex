"""Convert raw IAMonDo pages (all region types, not only text) into coordinator page arrays.

Official subsets: 0+1 train, 2 val, 3+4 test. Writers are checked to be disjoint across splits.

    python -m v4.coordinator.import_iamondo --out E:/math-recogniser-training/inktex_v4/phase6_coordinator/data/iamondo
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from data.importers.iamondo import XML_ID, decode_trace  # noqa: E402
from v4.coordinator.schema import CLASS_ID, CLASSES, STROKE_COLUMNS  # noqa: E402

RAW = Path(r"E:\math-recogniser-datasets\iamondo\raw\IAMonDo-db-1.0")
SPLIT_OF = {0: "train", 1: "train", 2: "val", 3: "test", 4: "test"}
CONNECTORS = {"Arrow", "Marking_Connection"}
CONTAINERS = {"Structure", "Marking_Encircling"}
MARKS = {"Marking_Bracket", "Marking_Underline", "Marking_Sideline", "Marking_Angle"}
SCRATCH = {"Correction", "Garbage"}
BLOCKS = {"Textblock", "List", "Table", "Marking"}


def view_type(view: ET.Element) -> str | None:
    return next((a.text for a in view.findall("annotation") if a.get("type") == "type"), None)


def classify(path: tuple[tuple[str, int], ...]) -> tuple[str, int]:
    """(class, index into path of the node that defines the group). The most specific meaningful node wins."""
    names = [t for t, _ in path]
    for i in range(len(names) - 1, -1, -1):
        t = names[i]
        if t in SCRATCH:
            return "scratch", i
        if t in CONNECTORS:
            return "connector", i
        if t in CONTAINERS:
            return "container", i
        if t in MARKS:
            return "mark", i
        if t == "Formula":
            return ("math_label" if "Diagram" in names[:i] else "math"), i
        if t == "Drawing":
            return "drawing", i
        if t == "Textline":
            return "prose", i
    for i in range(len(names) - 1, -1, -1):  # stroke attached directly to a region
        if names[i] == "Diagram":
            return "drawing", i
        if names[i] in BLOCKS:
            return ("mark" if names[i] == "Marking" else "prose"), i
    return "scratch", len(names) - 1


def parse_page(args: tuple[str, int]) -> dict:
    name, subset = args
    root = ET.parse(RAW / name).getroot()
    for e in root.iter():
        e.tag = e.tag.rsplit("}", 1)[-1]
    writer = next((a.text for a in root.findall("annotation") if a.get("type") == "authorId"), None)
    if not writer:
        raise ValueError(f"{name} has no writer id")
    m = root.find(".//canvasTransform/mapping/matrix")
    matrix = np.eye(4, 5) if m is None else np.asarray([[float(v) for v in r.split()] for r in m.text.split(",") if r.strip()])
    traces = {t.get(XML_ID) or t.get("id"): decode_trace(t.text or "") for t in root.findall("trace")}
    labels: dict[str, tuple[int, int, int, int]] = {}
    counter = 0

    def walk(view: ET.Element, path: tuple[tuple[str, int], ...]) -> None:
        nonlocal counter
        t = view_type(view)
        if t:
            path = path + ((t, counter),)
            counter += 1
        ref = view.get("traceDataRef")
        if ref:
            cls, gi = classify(path)
            block = next((i for n, i in path if n in BLOCKS), -1)
            parent = next((i for n, i in path if n == "Diagram"), -1)
            labels[ref.lstrip("#")] = (CLASS_ID[cls], path[gi][1], block, parent)
        for k in view.findall("traceView"):
            walk(k, path)

    for v in root.findall("traceView"):
        walk(v, ())
    missing = set(traces) - set(labels)
    if missing:
        raise ValueError(f"{name}: {len(missing)} unlabelled strokes")
    pts, meta = [], []
    for tid, raw in traces.items():
        xyt = (np.c_[raw, np.ones(len(raw))] @ matrix.T)[:, :3]
        pts.append(xyt)
        meta.append(labels[tid])
    order = np.argsort([p[0, 2] for p in pts], kind="stable")  # writing order
    pts, meta = [pts[i] for i in order], np.asarray([meta[i] for i in order], dtype=np.int32)
    allp = np.concatenate(pts)
    allp[:, :2] -= allp[:, :2].min(0)
    allp[:, 2] -= allp[:, 2].min()
    return {"doc": Path(name).stem, "writer": writer, "split": SPLIT_OF[subset], "points": allp.astype(np.float32),
            "lens": np.asarray([len(p) for p in pts], dtype=np.int32), "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = [(n, s) for s in range(5) for n in (RAW / f"{s}.set").read_text().split() if (RAW / n).exists()]
    with ProcessPoolExecutor(args.workers) as ex:
        pages = list(ex.map(parse_page, jobs, chunksize=16))
    writers = {s: {p["writer"] for p in pages if p["split"] == s} for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if writers[a] & writers[b]:
            raise ValueError(f"writers shared between {a} and {b}: {writers[a] & writers[b]}")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "val", "test"):
        ps = [p for p in pages if p["split"] == split]
        meta = np.concatenate([p["meta"] for p in ps])
        np.savez(args.out / f"{split}.npz",
                 points=np.concatenate([p["points"] for p in ps]),
                 stroke_lens=np.concatenate([p["lens"] for p in ps]),
                 page_strokes=np.asarray([len(p["lens"]) for p in ps], dtype=np.int32),
                 meta=meta, columns=np.asarray(STROKE_COLUMNS),
                 docs=np.asarray([p["doc"] for p in ps]), writers=np.asarray([p["writer"] for p in ps]))
        groups = Counter(CLASSES[c] for p in ps for c, _ in {(int(r[0]), int(r[1])) for r in p["meta"]})
        summary[split] = {"pages": len(ps), "writers": len(writers[split]), "strokes": int(len(meta)),
                          "strokes_by_class": {CLASSES[c]: int((meta[:, 0] == c).sum()) for c in range(len(CLASSES))},
                          "groups_by_class": dict(groups)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
