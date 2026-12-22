"""Convert Google's DiDi diagrams (CC BY 4.0, may be used for training) into coordinator page arrays with relations.

DiDi has no per-stroke labels, but people traced a displayed graph whose layout is published. Each stroke goes to the prompt
element it lies on (box outline, box text, arrow, arrow text). A drawing is kept only if every stroke fits an element and every
element was drawn, so drawings made off to one side, half finished or with stray marks are dropped rather than guessed.

The published splits do not say who drew what, so train and validation may share people.

    python -m v4.coordinator.import_didi --out E:/math-recogniser-training/inktex_v4/phase6_coordinator/data/didi
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import sys

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.pagegen import REL_ID  # noqa: E402
from v4.coordinator.pages import N_INK, resample  # noqa: E402
from v4.coordinator.schema import CLASS_ID, CLASSES, STROKE_COLUMNS  # noqa: E402

RAW = Path(r"E:\math-recogniser-datasets\external\didi")
SPLITS = {"train": "train", "valid": "val", "test": "test"}
CHAR, LINE = 7.0, 14.0  # approximate size of the prompt's 14 pt text, in points
HEAD = 10.0  # arrowhead length
OUTLINES = {"box": [(-1, -1), (1, -1), (1, 1), (-1, 1)], "diamond": [(0, -1), (1, 0), (0, 1), (-1, 0)],
            "parallelogram": [(-1, -1), (0.6, -1), (1, 1), (-0.6, 1)],
            "octagon": [(-0.41, -1), (0.41, -1), (1, -0.41), (1, 0.41), (0.41, 1), (-0.41, 1), (-1, 0.41), (-1, -0.41)],
            "oval": [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]}


def dense(p: np.ndarray, step: float = 2.0) -> np.ndarray:
    n = int(np.hypot(*np.diff(p, axis=0).T).sum() / step) + 2
    return resample(p, n)


def bezier(p: np.ndarray) -> np.ndarray:
    t = np.linspace(0, 1, 12)[:, None]
    return np.concatenate([(1 - t) ** 3 * p[i] + 3 * t * (1 - t) ** 2 * p[i + 1] + 3 * t * t * (1 - t) * p[i + 2] + t ** 3 * p[i + 3]
                           for i in range(0, len(p) - 3, 3)])


def read_prompt(text: str) -> tuple[np.ndarray, list[dict]]:
    """Prompt size and its elements, y up, in points. Elements: outline / text / arrow, with `of` = the box or arrow a text belongs to."""
    text = re.sub(r"\\\r?\n", "", text)
    size = np.array(re.search(r'bb="[-\d.]+,[-\d.]+,([\d.]+),([\d.]+)"', text).groups(), dtype=float)
    items, boxes, edges = [], {}, []
    for name, body in re.findall(r"\n\t(\S+(?: -> \S+)?)\t \[(.*?)\];", text, re.S):
        a = {k: v.strip('"') for k, v in re.findall(r'(\w+)=("(?:[^"\\]|\\.)*"|[^,\s\]]+)', body)}
        label = a.get("label", "").strip()
        if "->" in name:
            edges.append((name.split(" -> "), a, label))
            continue
        c, half = np.array(a["pos"].split(","), dtype=float), np.array([float(a["width"]), float(a["height"])]) * 36
        p = np.array(OUTLINES[a["shape"]], dtype=float) * half + c
        boxes[name] = len(items)
        items.append({"kind": a["shape"], "line": dense(np.r_[p, p[:1]])})
        if label:
            items.append({"kind": "plain", "text": label, "of": boxes[name], "at": c, "room": 10})  # boxes have 20 pt or more of space beside the text
    for (a, b), d, label in edges:
        pos = d["pos"].split()
        end = np.array(pos[0].split(",")[1:], dtype=float)
        line = np.r_[bezier(np.array([p.split(",") for p in pos[1:]], dtype=float)), end[None]]
        i = len(items)
        items.append({"kind": "arrow", "line": dense(line), "tip": end, "from": boxes[a], "to": boxes[b]})
        if label:
            items.append({"kind": "plain", "text": label, "of": i, "at": np.array(d["lp"].split(","), dtype=float), "room": 3})
    return size, items


def to_line(p: np.ndarray, line: np.ndarray) -> np.ndarray:
    return np.hypot(*(p[:, None] - line[None]).transpose(2, 0, 1)).min(1)


def cost(p: np.ndarray, e: dict) -> float:
    """Mean distance of a stroke to an element."""
    if "at" in e:
        half = np.array([len(e["text"]) * CHAR / 2 + e["room"], LINE / 2 + 2])
        return float(np.hypot(*np.maximum(0, np.abs(p - e["at"]) - half).T).mean())
    d = float(to_line(p, e["line"]).mean())
    if "tip" in e:  # the strokes of the head lie beside the line, close to its end
        d = min(d, float(np.maximum(0, np.hypot(*(p - e["tip"]).T) - HEAD * 1.3).mean()) + 0.5)
    return d


def align(strokes: list[np.ndarray], items: list[dict], max_cost: float = 6.0) -> tuple[np.ndarray | None, str]:
    """Element index per stroke, or (None, reason)."""
    pts = [resample(s, 16) for s in strokes]
    c = np.array([[cost(p, e) for e in items] for p in pts])
    at = c.argmin(1)
    if (c.min(1) > max_cost).any():
        return None, "stroke far from every element"
    for i, e in enumerate(items):
        own = np.flatnonzero(at == i)
        if not len(own):
            return None, "element not drawn"
        if "line" in e:
            ink = np.concatenate([dense(strokes[j]) for j in own])
            if (to_line(e["line"], ink) < 9).mean() < 0.85:
                return None, "outline or arrow incomplete"
        elif np.ptp(np.concatenate([pts[j] for j in own])[:, 0]) < 0.35 * len(e["text"]) * CHAR:
            return None, "text incomplete"
    return at, ""


def convert(line: str, max_strokes: int = 400) -> dict | str:
    d = json.loads(line)
    split = SPLITS[d["split"]]
    size, items = read_prompt((RAW / f"prompts/xdot/{d['label_id']}.xdot").read_text(encoding="utf-8"))
    guide = np.array([d["writing_guide"]["width"], d["writing_guide"]["height"]], dtype=float)
    k = (guide / size).min()  # the prompt was shown as large as fits, centred
    raw = [np.array([s[0], s[1]], dtype=float).T for s in d["drawing"] if len(s[0])]
    if not 3 <= len(raw) <= max_strokes:
        return "too few or many strokes"
    flip = [((s - (guide - size * k) / 2) / k) * [1, -1] + [0, size[1]] for s in raw]
    at, why = align(flip, items)
    if at is None:
        return why
    flip = [resample(s, N_INK) for s in flip]  # DiDi records very densely; this is all the coordinator uses
    pts = np.concatenate(flip) * [1, -1]
    pts = np.round((pts - pts.min(0)) * 32) / 32
    cls = [CLASS_ID["prose" if "at" in e else "connector" if "tip" in e else "container"] for e in items]
    rel = []
    for i, e in enumerate(items):
        if "tip" in e:
            rel += [(i, e["from"], "points_from"), (i, e["to"], "points_to")]
        elif "at" in e:
            rel.append((i, e["of"], "labels") if "tip" in items[e["of"]] else (e["of"], i, "encloses"))
    return {"split": split, "doc": f"didi-{d['key']}", "prompt": d["label_id"], "points": pts.astype(np.float32),
            "lens": [len(s) for s in flip], "meta": np.array([(cls[i], i, -1, len(items)) for i in at], dtype=np.int32),
            "relations": np.array([(a, b, REL_ID[r]) for a, b, r in rel], dtype=np.int32).reshape(-1, 3),
            "info": json.dumps({"kinds": {i: e["kind"] for i, e in enumerate(items)}, "texts": {i: e["text"] for i, e in enumerate(items) if "at" in e}})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="only the first N drawings")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    with (RAW / "diagrams_20200131.ndjson").open(encoding="utf-8") as f:
        lines = [x for _, x in zip(range(args.limit or 10**9), f)]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(partial(convert), lines, chunksize=64))
    kept = [r for r in res if isinstance(r, dict)]
    summary = {"drawings": len(res), "kept": len(kept), "dropped": dict(Counter(r for r in res if isinstance(r, str)))}
    args.out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS.values():
        ps = [p for p in kept if p["split"] == split]
        if not ps:
            continue
        np.savez(args.out / f"didi_{split}.npz", points=np.concatenate([p["points"] for p in ps]),
                 stroke_lens=np.concatenate([p["lens"] for p in ps]).astype(np.int32), page_strokes=np.array([len(p["lens"]) for p in ps], dtype=np.int32),
                 meta=np.concatenate([p["meta"] for p in ps]), columns=np.asarray(STROKE_COLUMNS), relations=np.concatenate([p["relations"] for p in ps]),
                 page_relations=np.array([len(p["relations"]) for p in ps], dtype=np.int32), info=np.array([p["info"] for p in ps]),
                 docs=np.array([p["doc"] for p in ps]), writers=np.array(["unknown"] * len(ps)), prompts=np.array([p["prompt"] for p in ps]))
        groups = Counter(CLASSES[c] for p in ps for c, _ in {(int(r[0]), int(r[1])) for r in p["meta"]})
        summary[split] = {"pages": len(ps), "strokes": int(sum(len(p["lens"]) for p in ps)), "groups_by_class": dict(groups)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
