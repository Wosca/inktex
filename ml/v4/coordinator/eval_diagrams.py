"""Score the coordinator on real diagrams with annotated relations (see import_diagrams.py).

groups     exact = predicted strokes equal the annotated ones, whatever the class; exact_and_class also needs the right class.
           "mixed" texts ("Output $X$") have no annotated word/formula boundary, so `clean` is the number to read there:
           every predicted group touching the text stays inside it.
relations  given_groups: the relation head is handed the annotated groups, as in training.
           end_to_end: it gets the coordinator's own groups; a relation counts only if both groups are exact and the type is right.

An arrow from a state back to itself has points_from AND points_to for the same pair, but the head gives one relation per
ordered pair, so either answer is accepted there and the number of such arrows is reported.

    python -m v4.coordinator.eval_diagrams --data .../data/diagrams/fa_val.npz --device cpu --out fa_val.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.eval_end_to_end import PHASE6, Coordinator  # noqa: E402
from v4.coordinator.grouping import Score, average_linkage, smooth_classes  # noqa: E402
from v4.coordinator.pagegen import REL_ID, RELATIONS  # noqa: E402
from v4.coordinator.pages import N_INK, collate, featurize, load_pages  # noqa: E402
from v4.coordinator.schema import CLASSES  # noqa: E402
from v4.ctx.eval_symbol_boost import bootstrap_ci  # noqa: E402

KINDS = {"plain": "text", "mixed": "text_mixed", "math": "math_label", "arrow": "arrow", "stray": None, "unsplit": None}  # the rest are boxes


def numbered(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group numbers 0..n-1 in writing order, as the relation head expects, and the original ids in that order."""
    ids, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    order = np.argsort(first)
    return np.argsort(order)[inv], ids[order]


@torch.inference_mode()
def predict(coord: Coordinator, page: dict, vision: bool = True) -> dict:
    x = featurize(page)
    b = {k: v.to(coord.device) for k, v in collate([x]).items()}
    with torch.autocast(coord.device.type, torch.bfloat16, enabled=coord.device.type == "cuda"):
        c, link, h = coord.model(b, vision)
    g = average_linkage(len(x["cls"]), x["links"], link.float().sigmoid().cpu().numpy(), coord.threshold)

    def relate(groups: np.ndarray) -> dict[tuple[int, int], int]:
        """{(group id, group id): relation id} for every pair the head calls related."""
        at, ids = numbered(groups)
        i, j = np.nonzero(~np.eye(len(ids), dtype=bool))
        if not len(i):
            return {}
        with torch.autocast(coord.device.type, torch.bfloat16, enabled=coord.device.type == "cuda"):
            r = coord.model.relate(h[0], b["box"][0], torch.from_numpy(at).to(coord.device), len(ids),
                                   torch.from_numpy(np.stack([i, j], 1)).to(coord.device)).argmax(-1).cpu().numpy()
        return {(int(ids[p]), int(ids[q])): int(k) - 1 for p, q, k in zip(i, j, r) if k}

    return {"group": g, "cls": smooth_classes(g, c[0].float().log_softmax(-1).cpu().numpy()), "relate": relate}


def score_groups(page: dict, group: np.ndarray, cls: np.ndarray) -> list[dict]:
    """One row per annotated group."""
    meta, kinds, rows = page["meta"], page["info"]["kinds"], []
    for q in np.unique(meta[:, 1]).tolist():
        kind = KINDS.get(kinds[str(q)], "box")
        if kind is None:
            continue
        own = meta[:, 1] == q
        parts = np.unique(group[own])
        exact = len(parts) == 1 and np.array_equal(group == parts[0], own)
        rows.append({"kind": kind, "exact": bool(exact), "exact_and_class": bool(exact and cls[own][0] == meta[own, 0][0]),
                     "clean": not np.isin(group[~own], parts).any(), "whole": len(parts) == 1,
                     "called": CLASSES[np.bincount(cls[own]).argmax()], "truth": CLASSES[meta[own, 0][0]]})
    return rows


def score_relations(true: list[tuple[int, int, int]], pred: dict[tuple[int, int], int], same: dict[int, int]) -> dict[str, Counter]:
    """`same` maps an annotated group to the predicted group with identical strokes; annotated groups without one are missing."""
    want: dict[tuple, set] = defaultdict(set)
    for a, b, r in true:
        want[(same.get(a, ("lost", a)), same.get(b, ("lost", b)))].add(r)
    n = {k: Counter() for k in ("true", "pred", "hit")}
    for pair, rs in want.items():
        got = pred.get(pair)
        name = got if got in rs else min(rs)
        n["true"][name] += 1
        n["hit"][name] += got in rs
    for r in pred.values():
        n["pred"][r] += 1
    return n


def f1_table(n: dict[str, Counter]) -> dict:
    out = {}
    for r, name in enumerate(RELATIONS):
        t, p, h = n["true"][r], n["pred"][r], n["hit"][r]
        if t:
            out[name] = {"annotated": t, "recall": round(100 * h / t, 1), "precision": round(100 * h / p, 1) if p else None, "f1": round(200 * h / (t + p), 1)}
        elif p:
            out[name] = {"annotated": 0, "false": p}
    return out


def evaluate(coord: Coordinator, pages: list[dict], vision: bool = True) -> dict:
    strict, rows = Score(), []
    rel = {k: {m: Counter() for m in ("true", "pred", "hit")} for k in ("given_groups", "end_to_end")}
    recall: dict[str, list[int]] = defaultdict(list)
    loops = 0
    for page in pages:
        out, meta = predict(coord, page, vision), page["meta"]
        g, cls = out["group"], out["cls"]
        strict.add(meta[:, 0], meta[:, 1], cls, g, np.zeros((0, 2), dtype=np.int64))
        if "info" not in page:
            continue
        rows += [{**r, "page": page["doc"], "writer": page["writer"]} for r in score_groups(page, g, cls)]
        true, kinds = [tuple(r) for r in page["relations"].tolist()], page["info"]["kinds"]
        loops += len({(a, b) for a, b, r in true if r == REL_ID["points_from"]} & {(a, b) for a, b, r in true if r == REL_ID["points_to"]})
        ids = np.unique(meta[:, 1]).tolist()
        same = {}
        for q in ids:
            own = meta[:, 1] == q
            if np.array_equal(g == g[own][0], own):
                same[q] = int(g[own][0])
        given = out["relate"](meta[:, 1])
        for mode, pred, m in (("given_groups", given, {q: q for q in ids}), ("end_to_end", out["relate"](g), same)):
            for k, v in score_relations(true, pred, m).items():
                rel[mode][k] += v
        for a, b, r in true:  # the generator only ever draws maths symbols as labels, so words on arrows are worth seeing apart
            if r == REL_ID["labels"]:
                kind = ("word" if kinds[str(a)] != "math" else "symbol") + (" on arrow" if kinds[str(b)] == "arrow" else " in box")
                recall[kind].append(given.get((a, b)) == r)
    res = {"pages": len(pages), "by_class": strict.result()["classes"]}
    for v in res["by_class"].values():
        v.pop("link_ceiling")
    if not rows:
        return res
    pct = lambda x: round(100 * float(np.mean(x)), 1)  # noqa: E731
    res["groups"] = {}
    for kind in ("arrow", "box", "math_label", "text", "text_mixed"):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        by = lambda key: [np.array([r["exact"] for r in sub if r[key] == v], dtype=int) for v in sorted({r[key] for r in sub})]  # noqa: E731
        w = [pct(x) for x in by("writer")]
        res["groups"][kind] = {"groups": len(sub), "exact": pct([r["exact"] for r in sub]), "ci95_pages": bootstrap_ci(by("page")), "writers_min_max": [min(w), max(w)],
                               "exact_and_class": pct([r["exact_and_class"] for r in sub]), "clean": pct([r["clean"] for r in sub]),
                               "whole": pct([r["whole"] for r in sub]), "called": dict(Counter(r["called"] for r in sub).most_common())}
    res["relations"] = {k: f1_table(v) for k, v in rel.items()}
    res["label_recall_given_groups"] = {k: {"annotated": len(v), "recall": pct(v)} for k, v in recall.items()}
    res["self_loops"] = loops
    return res


def spread(pages: list, n: int | None) -> list:
    return pages if n is None or n >= len(pages) else [pages[i] for i in np.linspace(0, len(pages) - 1, n).astype(int)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--coordinator", type=Path, default=PHASE6 / "bimodal_30m_v1/best.pt")
    ap.add_argument("--pages", type=int, help="this many, evenly spread; default all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--final-test", action="store_true", help="required for a test split; use once, on the model you intend to keep")
    args = ap.parse_args()
    if "test" in args.data.stem and not args.final_test:
        ap.error("test splits stay untouched until the final model; pass --final-test if this is it")
    res = {"data": str(args.data), "coordinator": str(args.coordinator), "vision": not args.no_vision,
           **evaluate(Coordinator(args.coordinator, torch.device(args.device)), spread(load_pages(args.data, N_INK), args.pages), not args.no_vision)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
