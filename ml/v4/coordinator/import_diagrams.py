"""Convert Bresler's online finite automata (FA 1.1) and flowcharts (FC 1.0) into coordinator page arrays with relations.

Both are free to download but carry no licence: evaluation only, do not train a released model on them.
Official splits by writer. The two sets share people, but always within the same split.

    states, process/data/decision/terminator boxes, joining circles -> container
    arrows -> connector
    automaton labels, texts that are only a formula                 -> math_label
    other texts                                                     -> prose, one group per line

A text such as "Output $X$" is one annotation, while our schema would separate the formula, so its kind is "mixed" and it is
scored on its own.

    python -m v4.coordinator.import_diagrams --out E:/math-recogniser-training/inktex_v4/phase6_coordinator/data/diagrams
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.pagegen import REL_ID  # noqa: E402
from v4.coordinator.schema import CLASS_ID, CLASSES, STROKE_COLUMNS  # noqa: E402

RAW = Path(r"E:\math-recogniser-datasets\external")
SOURCES = {"fa": RAW / "bresler_fa/FA_database_1.1/FA_1.1", "fc": RAW / "bresler_fc/FC_database_1.0/FC_1.0"}
SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}
BOXES = {"state", "final state", "process", "data", "decision", "terminator", "connection"}


def text_kind(truth: str, meaning: str) -> str:
    if truth == "label":  # a few automata have the word "Start" on the entry arrow; I, II, III are state names
        return "plain" if re.fullmatch(r"[A-Za-z]{3,}", meaning) and not re.fullmatch(r"[IVX]+", meaning) else "math"
    if re.fullmatch(r"\$[^$]*\$\??", meaning):
        return "math"
    return "mixed" if "$" in meaning else "plain"


def split_lines(strokes: list[np.ndarray], k: int) -> np.ndarray | None:
    """Line number per stroke for a text known to have k lines, or None if the lines are not clearly apart.

    Lines are normally written one after the other. Some writers go back to an earlier line, so a split by height is tried too.
    """
    n = len(strokes)
    if n < k:
        return None
    mid = np.array([(s[:, 1].min() + s[:, 1].max()) / 2 for s in strokes])
    found = []
    for order in (np.arange(n), np.argsort(mid, kind="stable")):
        y = mid[order]
        c, c2 = np.r_[0, np.cumsum(y)], np.r_[0, np.cumsum(y * y)]
        best, cut = np.full((k + 1, n + 1), np.inf), np.zeros((k + 1, n + 1), dtype=int)
        best[0, 0] = 0
        for q in range(1, k + 1):
            for b in range(q, n + 1):
                a = np.arange(q - 1, b)
                opts = best[q - 1, a] + c2[b] - c2[a] - (c[b] - c[a]) ** 2 / (b - a)
                cut[q, b], best[q, b] = a[opts.argmin()], opts.min()
        line, b = np.empty(n, dtype=int), n
        for q in range(k, 0, -1):
            line[order[cut[q, b]:b]] = q - 1
            b = cut[q, b]
        y_of = [np.concatenate([s for s, i in zip(strokes, line) if i == q])[:, 1] for q in range(k)]
        if (np.diff([np.median(mid[line == q]) for q in range(k)]) <= 0.5 * np.median([np.ptp(v) for v in y_of])).any():
            continue
        found.append((max((np.percentile(a, 95) - np.percentile(b, 5)) / max(1e-6, min(np.ptp(a), np.ptp(b))) for a, b in zip(y_of, y_of[1:])), line))
    if not found:
        return None
    overlap, line = found[0] if found[0][0] < 0.2 else min(found, key=lambda f: f[0])
    return line if overlap < 0.45 else None


def parse(path: Path) -> dict:
    root = ET.parse(path).getroot()
    for e in root.iter():
        e.tag = e.tag.rsplit("}", 1)[-1]
    ink = {t.get("id"): np.array([[float(v) for v in p.split()[:3]] for p in t.text.strip().split(",")]) for t in root.iter("trace")}
    ink = dict(sorted(ink.items(), key=lambda kv: kv[1][0, 2]))  # writing order
    label: dict[str, tuple[str, int]] = {}
    of: dict[str, list[int]] = {}  # annotation id -> our group ids (several when a text has several lines)
    texts, kinds, unsplit = {}, {}, 0
    for g in root.iter("traceGroup"):
        a = {x.get("type"): x.text or "" for x in g.findall("annotation")}
        ref = {v.get("traceDataRef") for v in g.findall("traceView")}
        if not ref:
            continue
        ref, truth = [t for t in ink if t in ref], a["truth"]
        if truth in BOXES or truth == "arrow":
            cls, lines = ("connector" if truth == "arrow" else "container"), [(ref, None)]
        elif truth in ("text", "label"):
            cls, parts = None, a["textMeaning"].split("\\\\")
            at = split_lines([ink[t] for t in ref], len(parts)) if len(parts) > 1 else None
            if len(parts) > 1 and at is None:
                unsplit += 1
            lines = [([t for t, i in zip(ref, at) if i == q], p) for q, p in enumerate(parts)] if at is not None else [(ref, a["textMeaning"])]
        else:
            raise ValueError(f"{path.name}: unknown symbol {truth}")
        of[g.get("id")] = []
        for strokes, meaning in lines:
            i = len(kinds)
            of[g.get("id")].append(i)
            if meaning is None:
                kinds[i], c = truth, cls
            else:
                kinds[i] = text_kind(truth, meaning) if "\\\\" not in meaning else "unsplit"
                texts[i] = meaning
                c = "math_label" if kinds[i] == "math" else "prose"
            for t in strokes:
                if t in label:
                    raise ValueError(f"{path.name}: stroke {t} is in two symbols")
                label[t] = (c, i)
    for t in ink:  # 15 strokes over both sets belong to no symbol
        if t not in label:
            label[t] = ("scratch", len(kinds))
            kinds[len(kinds)] = "stray"
    rel = []
    for s in root.iter("symbolGroup"):
        kind = next(x.text for x in s.findall("annotation") if x.get("type") == "truth")
        ids = [of[v.get("symbolDataRef")] for v in s.findall("symbolView")]
        if kind == "arrow_connection":
            rel += [(ids[0][0], ids[1][0], "points_from"), (ids[0][0], ids[2][0], "points_to")]
        elif kind == "arrow_in":
            rel.append((ids[0][0], ids[1][0], "points_to"))
        elif kind == "text_inside":  # the generator also gives a symbol inside a node a `labels` relation
            rel += [(ids[1][0], t, "encloses") for t in ids[0]] + [(t, ids[1][0], "labels") for t in ids[0] if kinds[t] == "math"]
        elif kind == "arrow_label":
            rel += [(t, ids[1][0], "labels") for t in ids[0]]
        else:
            raise ValueError(f"{path.name}: unknown relation {kind}")
    pts = np.concatenate(list(ink.values()))
    pts -= pts.min(0)
    return {"doc": path.stem, "writer": path.name[6:9], "points": pts.astype(np.float32), "lens": [len(s) for s in ink.values()],
            "meta": np.array([(CLASS_ID[label[t][0]], label[t][1], -1, len(kinds)) for t in ink], dtype=np.int32),  # one figure per page
            "relations": np.array([(a, b, REL_ID[r]) for a, b, r in rel], dtype=np.int32).reshape(-1, 3),
            "info": json.dumps({"kinds": kinds, "texts": texts}), "unsplit": unsplit}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for src, raw in SOURCES.items():
            seen: dict[str, str] = {}
            for split, name in SPLITS.items():
                files = (raw / f"{src.upper()}_{name}.txt").read_text().split()
                ps = list(ex.map(parse, [raw / f for f in files], chunksize=8))
                for w in {p["writer"] for p in ps}:
                    if seen.setdefault(w, split) != split:
                        raise ValueError(f"{src}: writer {w} is in {seen[w]} and {split}")
                np.savez(args.out / f"{src}_{split}.npz", points=np.concatenate([p["points"] for p in ps]),
                         stroke_lens=np.concatenate([p["lens"] for p in ps]).astype(np.int32),
                         page_strokes=np.array([len(p["lens"]) for p in ps], dtype=np.int32),
                         meta=np.concatenate([p["meta"] for p in ps]), columns=np.asarray(STROKE_COLUMNS),
                         relations=np.concatenate([p["relations"] for p in ps]),
                         page_relations=np.array([len(p["relations"]) for p in ps], dtype=np.int32),
                         info=np.array([p["info"] for p in ps]), docs=np.array([p["doc"] for p in ps]), writers=np.array([p["writer"] for p in ps]))
                kinds = Counter(k for p in ps for k in json.loads(p["info"])["kinds"].values())
                summary[f"{src}_{split}"] = {"pages": len(ps), "writers": len({p["writer"] for p in ps}), "kinds": dict(kinds),
                                             "groups_by_class": dict(Counter(CLASSES[c] for p in ps for c, _ in {(int(r[0]), int(r[1])) for r in p["meta"]})),
                                             "multi_line_texts_left_whole": sum(p["unsplit"] for p in ps)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
