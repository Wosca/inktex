"""Showcase demos for the iPad app: eleven recorded inputs the app can play back, stroke by stroke.

Mistakes    six pages with wrong steps and wrongly labelled graphs, for the app's checker. The equations are written by InkForge v3 (our own
            model, trained on MathWriting; CC BY-NC-SA 4.0), one writer style per page. The strokes were picked by hand from many samples and are kept in
            `ipad_demo_ink.json`, so no GPU is needed here. The graphs are drawn by the code below.
Equations   human ink from the locked validation split of MathWriting (CC BY-NC-SA 4.0), with its recorded pen timing.
Diagrams    boxes, arrows and words from the validation split of Google's DiDi (CC BY 4.0), rearranged into a new flowchart. The stored
            DiDi arrays have no timing, so a natural pen speed is made up for them.

Nothing else may be used here: this repository is public. `expected` is always the validation label, or the LaTeX InkForge was asked to write (with its
mistakes), never a model output.
Every demo is chosen by hand because it looks good AND both models read it correctly, so the set says nothing about accuracy.

    python export_ipad_demos.py --verify --preview E:/math-recogniser-training/inktex_v4/phase6_coordinator/onnx_v2_demo_previews
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ML_ROOT = Path(__file__).resolve().parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.ink_bank import typical_side  # noqa: E402

ROOT = Path(r"E:\math-recogniser-training")
PHASE6 = ROOT / "inktex_v4/phase6_coordinator"
INK = ML_ROOT / "ipad_demo_ink.json"
OUT = ML_ROOT.parent / "apps/ipad/InkTeX/Resources/Demos"
FORMAT = "inktex-demo-v1"
GAP_MS = (60.0, 400.0)  # pen-up gaps inside one equation: long thinking pauses are cut
MOVE_MS = 450.0  # from one equation or box to the next
MAX_MS = {"equation": 11_000.0, "page": 29_000.0}  # longer demos are played faster as a whole
MW = "Equation ink: MathWriting dataset (Google), validation split, CC BY-NC-SA 4.0. Rescaled and retimed."
DIDI = "Boxes, arrows and words: DiDi dataset (Google), validation split, CC BY 4.0. Rescaled, rearranged, timing added."
INKFORGE = "Equation ink: written by InkForge v3, a model trained on the MathWriting dataset (Google), CC BY-NC-SA 4.0."
GRAPHS = "Graphs: drawn by code."

# Height above the origin, in points, as a function of the distance to the right of it.
CURVES = {"parabola": lambda x: x**2 / 62, "falling-line": lambda x: 72 - 0.95 * x, "sine": lambda x: 78 * np.sin(2 * np.pi * x / 160)}

# One item: id in the source (for `ink` the LaTeX itself, for `graph` the curve), plus either `at` (left edge, vertical centre) and `unit` (typical stroke size in points), or `box` (centre x, centre y,
# width, height; outlines are stretched to it, everything else keeps its proportions), or `ends` (tail and tip of an arrow). A graph has its `origin`, the
# reach of both axes and of the curve (`x`, `y`, `span`, in points from the origin, y up) and a `seed` for the unsteady hand. The three graphs are staggered
# because the page coordinator merges two plots that stand side by side, labels included.
DEMOS = [
    {"id": "algebra-mistakes", "title": "Spot the mistake", "subtitle": "Solving an equation, with one slip", "mode": "page", "size": (820, 1060),
     "items": [{"ink": "2(x+3)=14", "at": (110, 130), "unit": 46}, {"ink": "2x+3=14", "at": (114, 262), "unit": 46}, {"ink": "2x=11", "at": (108, 392), "unit": 46},
               {"ink": r"x=\frac{11}{2}", "at": (112, 535), "unit": 46}, {"ink": "x^{2}=9", "at": (110, 790), "unit": 46}, {"ink": "x=3", "at": (116, 920), "unit": 46}]},
    {"id": "calculus-mistakes", "title": "Check my working", "subtitle": "Expanding, simplifying and differentiating", "mode": "page", "size": (860, 1000),
     "items": [{"ink": "(x+2)^{2}=x^{2}+4", "at": (110, 150), "unit": 46}, {"ink": r"\frac{x^{2}-9}{x-3}=x+3", "at": (112, 350), "unit": 46},
               {"ink": "f(x)=x^{3}-4x", "at": (108, 620), "unit": 46}, {"ink": r"f^{\prime}(x)=3x^{2}-4x", "at": (114, 785), "unit": 46}]},
    {"id": "graph-labels", "title": "Label the graphs", "subtitle": "Which label is wrong?", "mode": "page", "size": (1000, 1100),
     "items": [{"graph": "parabola", "origin": (210, 320), "x": (-140, 150), "y": (-55, 225), "span": (-108, 112), "seed": 1}, {"ink": "y=x^{2}", "at": (345, 165), "unit": 28},
               {"graph": "falling-line", "origin": (655, 560), "x": (-130, 160), "y": (-90, 200), "span": (-95, 140), "seed": 2}, {"ink": "y=2x+1", "at": (715, 395), "unit": 28},
               {"graph": "sine", "origin": (190, 910), "x": (-45, 310), "y": (-130, 150), "span": (0, 275), "seed": 3}, {"ink": r"y=\cos x", "at": (520, 815), "unit": 28}]},
    {"id": "derivative-rules", "title": "Derivative rules", "subtitle": "Chain rule, product rule, and an integral", "mode": "page", "size": (960, 1060),
     "items": [{"ink": "y=(3x+1)^{5}", "at": (110, 130), "unit": 46}, {"ink": r"y^{\prime}=5(3x+1)^{4}", "at": (106, 270), "unit": 46},
               {"ink": "f(x)=x^{2}e^{x}", "at": (112, 500), "unit": 46}, {"ink": r"f^{\prime}(x)=2xe^{x}", "at": (108, 645), "unit": 46},
               {"ink": r"\int(2x+3)dx=x^{2}+3x", "at": (104, 890), "unit": 44}]},
    {"id": "carried-slip", "title": "One slip, carried on", "subtitle": "Right steps after a wrong one, and a lost solution", "mode": "page", "size": (820, 1090),
     "items": [{"ink": "3(x-2)=2x+5", "at": (108, 120), "unit": 46}, {"ink": "3x-2=2x+5", "at": (112, 250), "unit": 46}, {"ink": "x-2=5", "at": (110, 380), "unit": 46},
               {"ink": "x=7", "at": (114, 510), "unit": 46}, {"ink": "x^{2}=4x", "at": (108, 790), "unit": 46}, {"ink": "x=4", "at": (112, 930), "unit": 46}]},
    {"id": "fractions-logs", "title": "Rules that do not exist", "subtitle": "Fractions, logarithms, powers, an inequality", "mode": "page", "size": (900, 1100),
     "items": [{"ink": r"\frac{1}{2}+\frac{1}{3}=\frac{2}{5}", "at": (110, 150), "unit": 42}, {"ink": r"\ln(xy)=\ln x\cdot\ln y", "at": (106, 375), "unit": 46},
               {"ink": r"x^{2}\cdot x^{3}=x^{6}", "at": (112, 580), "unit": 46}, {"ink": "-2x>6", "at": (110, 830), "unit": 46}, {"ink": "x>-3", "at": (114, 970), "unit": 46}]},
    {"id": "nested-fractions", "title": "Nested fractions", "subtitle": "Fractions inside fractions, simplified", "mode": "equation", "size": (900, 420),
     "items": [{"mw": "5ab163930ace66a7", "box": (450, 210, 780, 310)}]},
    {"id": "fourier-integral", "title": "Integral with limits", "subtitle": "Orthogonality of complex exponentials", "mode": "equation", "size": (900, 340),
     "items": [{"mw": "5989b5b1e647f5f3", "box": (450, 170, 800, 240)}]},
    {"id": "matrix", "title": "3 by 3 matrix", "subtitle": "An elementary row operation", "mode": "equation", "size": (640, 420),
     "items": [{"mw": "0f784669779f8f1c", "box": (320, 210, 540, 320)}]},
    {"id": "relativity-notes", "title": "Page of working", "subtitle": "Special relativity, five steps", "mode": "page", "size": (820, 1060),
     "items": [{"mw": "dcd4c0c1ad8bc501", "at": (110, 145), "unit": 43}, {"mw": "eb05c50d9755c263", "at": (110, 345), "unit": 40},
               {"mw": "6b4cb52da10a2776", "at": (110, 540), "unit": 58}, {"mw": "40ee8cec9b5df0cb", "at": (110, 750), "unit": 48},
               {"mw": "ee0a68064ee6d304", "at": (110, 945), "unit": 54}]},
    {"id": "integral-flowchart", "title": "Flowchart", "subtitle": "Does an elementary antiderivative exist?", "mode": "page", "size": (1000, 1100),
     "items": [{"didi": "didi-e3f062cb0f45c482", "group": 2, "box": (500, 200, 580, 330)}, {"mw": "2538cee5f3076bcd", "box": (495, 200, 330, 110)},
               {"didi": "didi-8ef52eb2be3615b3", "group": 10, "ends": ((352, 312), (255, 440))}, {"didi": "didi-da0537f28369a5ee", "group": 5, "box": (222, 350, 90, 55)},
               {"didi": "didi-3aa1ff33e4dc25d9", "group": 2, "box": (245, 550, 410, 170)}, {"mw": "e90edc9c04fabfef", "box": (245, 550, 320, 105)},
               {"didi": "didi-0dcbecc11e931370", "group": 4, "ends": ((245, 655), (245, 800))},
               {"didi": "didi-2514f8c20683e57f", "group": 2, "box": (250, 925, 430, 210)}, {"mw": "48d315741a2f07fc", "box": (250, 925, 290, 120)},
               {"didi": "didi-f9dac2fe41c693d2", "group": 6, "ends": ((655, 306), (752, 440))}, {"didi": "didi-33f09178c50d02a4", "group": 18, "box": (772, 350, 75, 50)},
               {"didi": "didi-9ec6a60df79641b7", "group": 0, "box": (755, 550, 370, 170)}, {"mw": "769ca4850c4c9731", "box": (755, 550, 260, 115)},
               {"didi": "didi-ad3997f39c7a558f", "group": 17, "ends": ((755, 655), (755, 800))},
               {"didi": "didi-3b74d84d3a2cb5ce", "group": 2, "box": (740, 925, 470, 210)}, {"mw": "3224f086b456e697", "box": (740, 925, 200, 130)}]},
]
# True relations as (from, to) positions in the item lists above. As in the training data (`import_diagrams.py`), an equation inside a box also labels it.
INSIDE = [(0, 1), (4, 5), (7, 8), (11, 12), (14, 15)]
RELATIONS = {"relativity-notes": {"next_step": [(i, i + 1) for i in range(4)]},
             "integral-flowchart": {"points_from": [(2, 0), (6, 4), (9, 0), (13, 11)], "points_to": [(2, 4), (6, 7), (9, 11), (13, 14)],
                               "encloses": INSIDE, "labels": [(3, 2), (10, 9), *((eq, box) for box, eq in INSIDE)]}}

# --------------------------------------------------------------------------- Sources


def load_mathwriting(shards: Path, ids: set[str]) -> dict[str, dict]:
    """id -> label, strokes and per-stroke times (ms) from the locked validation split only."""
    out: dict[str, dict] = {}
    for tar in sorted((shards / "val_mw").glob("*.tar")):
        meta = None
        with tarfile.open(tar, "r|") as tf:
            for m in tf:
                if m.name.endswith(".json"):
                    meta = json.loads(tf.extractfile(m).read())
                elif m.name.endswith(".npz") and meta and (key := meta["id"].removeprefix("mathwriting:")) in ids:
                    if meta["split"] != "val" or meta["synthetic"]:
                        raise ValueError(f"{key} is not human validation ink")
                    z = np.load(io.BytesIO(tf.extractfile(m).read()))
                    cut = z["stroke_starts"][1:]
                    out[key] = {"latex": meta["normalized_latex"], "strokes": np.split(z["xy"].astype(np.float64), cut), "times": np.split(z["times"].astype(np.float64), cut)}
    if missing := ids - out.keys():
        raise KeyError(f"not in val_mw: {sorted(missing)}")
    return out


def load_ink(path: Path) -> dict[str, dict[str, dict]]:
    """demo -> LaTeX -> strokes and per-stroke times (ms) of the chosen InkForge samples."""
    pages = json.loads(path.read_text(encoding="utf-8"))["pages"]
    out: dict[str, dict[str, dict]] = {}
    for demo, page in pages.items():
        for latex, strokes in page["equations"].items():
            ink = [np.asarray(s, dtype=np.float64) for s in strokes]
            out.setdefault(demo, {})[latex] = {"latex": latex, "strokes": [s[:, :2] for s in ink], "times": [s[:, 2] for s in ink]}
    return out


def load_didi(path: Path, wanted: set[tuple[str, int]]) -> dict[tuple[str, int], dict]:
    """(drawing, element) -> strokes and class of one hand-drawn box, arrow or word."""
    if path.stem != "didi_val":
        raise ValueError("only the DiDi validation split may be used")
    with np.load(path) as z:
        d = {k: z[k] for k in ("points", "stroke_lens", "page_strokes", "meta", "docs")}
    so, po, docs = np.r_[0, np.cumsum(d["stroke_lens"])], np.r_[0, np.cumsum(d["page_strokes"])], d["docs"].tolist()
    out = {}
    for doc, group in wanted:
        i = docs.index(doc)
        at = po[i] + np.flatnonzero(d["meta"][po[i]:po[i + 1], 1] == group)
        out[doc, group] = {"cls": int(d["meta"][at[0], 0]), "strokes": [d["points"][so[s]:so[s + 1]].astype(np.float64) for s in at]}
    return out


# --------------------------------------------------------------------------- Layout


def bounds(strokes: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = np.concatenate(list(strokes))[:, :2]
    return a.min(0), a.max(0)


def arrow_tail_tip(strokes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Ends of the longest stroke; the tip is the one with the arrowhead."""
    length = [np.hypot(*np.diff(s, axis=0).T).sum() for s in strokes]
    main = int(np.argmax(length))
    head = np.concatenate([s for i, s in enumerate(strokes) if i != main])
    a, b = strokes[main][0], strokes[main][-1]
    return (a, b) if np.hypot(*(head - b).T).min() <= np.hypot(*(head - a).T).min() else (b, a)


def place(strokes: list[np.ndarray], item: dict, stretch: bool) -> list[np.ndarray]:
    if "ends" in item:  # turn, scale and move as a whole, so the arrowhead keeps its shape
        (a, b), (p, q) = arrow_tail_tip(strokes), np.asarray(item["ends"], dtype=float)
        k = complex(*(q - p)) / complex(*(b - a))
        turn = np.array([[k.real, -k.imag], [k.imag, k.real]])
        return [(s - a) @ turn.T + p for s in strokes]
    lo, hi = bounds(strokes)
    if "at" in item:
        k, (x, y) = item["unit"] / typical_side(strokes), item["at"]
        return [(s - [lo[0], (lo[1] + hi[1]) / 2]) * k + [x, y] for s in strokes]
    x, y, w, h = item["box"]
    k = np.array([w, h]) / np.maximum(hi - lo, 1e-6)
    return [(s - (lo + hi) / 2) * (k if stretch else k.min()) + [x, y] for s in strokes]


# --------------------------------------------------------------------------- Graphs drawn by code


def by_hand(path: np.ndarray, rng: np.random.Generator, wobble: float) -> np.ndarray:
    """A smooth path as one pen stroke: points about 4 pt apart that wander slowly, at most about `wobble` pt off the path."""
    ds = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    s = np.linspace(0, ds[-1], max(int(ds[-1] / 4), 6))
    wave = np.array([260.0, 140.0, 75.0, 38.0])  # pt; the short ones are the small tremor of a real hand
    drift = sum(a * np.sin(2 * np.pi * s[:, None] / w + rng.uniform(0, 2 * np.pi, 2)) for w, a in zip(wave * rng.uniform(0.85, 1.15, 4), wobble * np.array([0.5, 0.3, 0.13, 0.07])))
    return np.stack([np.interp(s, ds, path[:, i]) for i in (0, 1)], axis=1) + drift


def draw_graph(item: dict) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """x axis, its arrowhead, y axis, its arrowhead, curve: five strokes and their made-up times."""
    rng, at = np.random.default_rng(item["seed"]), np.asarray(item["origin"], dtype=float)
    (left, right), (down, up), (a, b) = item["x"], item["y"], item["span"]
    tilt = rng.uniform(-0.012, 0.012, 2)  # neither axis is quite level or upright

    def axis(p: tuple[float, float], q: tuple[float, float]) -> list[np.ndarray]:
        shaft = by_hand(np.linspace(p, q, 50), rng, 1.6)
        tip, along = shaft[-1], (shaft[-1] - shaft[-8]) / np.hypot(*(shaft[-1] - shaft[-8]))
        side, size = np.array([-along[1], along[0]]), rng.uniform(11, 14, 2)
        barbs = [tip - along * k + side * k * d for k, d in zip(size, rng.uniform(0.55, 0.8, 2) * [1, -1])]
        point = tip + along * rng.uniform(0.5, 2.5) + side * rng.uniform(-1, 1)
        return [shaft, by_hand(np.concatenate([np.linspace(barbs[0], point, 8), np.linspace(point, barbs[1], 8)[1:]]), rng, 0.5)]

    x = np.linspace(a, b, 200)
    curve = np.stack([x, -CURVES[item["graph"]](x)], axis=1)
    strokes = [*axis((left, -left * tilt[0]), (right, -right * tilt[0])), *axis((down * tilt[1], -down), (up * tilt[1], -up)), by_hand(curve, rng, 2.2)]
    times, t = [], 0.0
    for s, speed in zip(strokes, (0.55, 0.25, 0.55, 0.25, 0.4)):
        times.append(t + pen_times(s, speed))
        t = times[-1][-1] + 260.0
    return [s + at for s in strokes], times


# --------------------------------------------------------------------------- Timing


def pen_times(p: np.ndarray, speed: float) -> np.ndarray:
    """Made-up times for a stroke without any: `speed` points per ms at most, slower at both ends and in sharp turns."""
    if len(p) < 2:
        return np.zeros(len(p))
    d = np.diff(p, axis=0)
    ds, angle = np.hypot(*d.T), np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs(np.diff(angle, prepend=angle[0]))
    along = (np.cumsum(ds) - ds / 2) / max(ds.sum(), 1e-6)
    v = speed * (0.35 + 0.65 * np.sqrt(np.sin(np.pi * along).clip(0))) / (1 + 2 * turn)
    return np.r_[0.0, np.cumsum(ds / v)]


def one_clock(items: list[dict], limit: float) -> list[np.ndarray]:
    """All strokes of a demo as (x, y, t) on one clock from 0. Recorded gaps are kept within GAP_MS."""
    out, now = [], 0.0
    for n, it in enumerate(items):
        end = None
        for p, t in zip(it["strokes"], it["times"]):
            if end is not None:
                now += np.clip(t[0] - end, *GAP_MS)
            elif n:
                now += MOVE_MS
            end = t[-1]
            out.append(np.c_[p, now + t - t[0]])
            now = out[-1][-1, 2]
    k, last = min(1.0, limit / max(now, 1.0)), -1.0
    if k < 1:
        print(f"  {now / 1000:.1f} s of writing, played {1 / k:.2f} times faster")
    for s in out:
        t = np.round(s[:, 2] * k)
        for i in range(len(t)):  # whole milliseconds that always increase
            t[i] = last = max(t[i], last + 1)
        s[:, 2] = t
    return out


# --------------------------------------------------------------------------- Demos


def build(demo: dict, mw: dict, didi: dict, ink: dict) -> tuple[dict, list[dict]]:
    """The JSON document, and what each item is (class name, stroke range, label)."""
    from v4.coordinator.schema import CLASS_ID, CLASSES

    items, truth, n = [], [], 0
    for item in demo["items"]:
        if "graph" in item:
            (st, times), cls, latex = draw_graph(item), "graph", None
        elif "mw" in item or "ink" in item:
            src = mw[item["mw"]] if "mw" in item else ink[demo["id"]][item["ink"]]
            st, times, cls, latex = place(src["strokes"], item, False), src["times"], "math", src["latex"]
        else:
            src = didi[item["didi"], item["group"]]
            cls, latex = CLASSES[src["cls"]], None
            st = place(src["strokes"], item, src["cls"] == CLASS_ID["container"])
            times, t = [], 0.0
            for s in st:
                times.append(t + pen_times(s, 0.45 if cls == "prose" else 1.8))
                t = times[-1][-1] + 180.0
        items.append({"strokes": st, "times": times})
        truth.append({"cls": cls, "latex": latex, "strokes": range(n, n + len(st))})
        n += len(st)
    timed = one_clock(items, MAX_MS[demo["mode"]])
    (w, h), used = demo["size"], {k for item in demo["items"] for k in ("mw", "didi", "ink", "graph") if k in item}
    doc = {"format": FORMAT, "id": demo["id"], "title": demo["title"], "subtitle": demo["subtitle"], "mode": demo["mode"], "width": w, "height": h,
           "attribution": " ".join(t for k, t in (("mw", MW), ("didi", DIDI), ("ink", INKFORGE), ("graph", GRAPHS)) if k in used), "expected": [t["latex"] for t in truth if t["latex"]],
           "strokes": [[[round(float(x), 1), round(float(y), 1), int(t)] for x, y, t in s] for s in timed]}
    return doc, truth


def attribution_text(demos: list[dict]) -> str:
    rows = [(d["id"], item["mw"]) for d in demos for item in d["items"] if "mw" in item]
    written = [(d["id"], item["ink"]) for d in demos for item in d["items"] if "ink" in item]
    parts = [(d["id"], item["didi"].removeprefix("didi-"), item["group"]) for d in demos for item in d["items"] if "didi" in item]
    return "\n".join([
        "# Demo ink: sources and licences", "",
        "The `.json` files in this folder contain real handwriting from two public datasets, handwriting written by a model, and graphs drawn by code. "
        "They are not covered by this repository's MIT License.",
        "The demos were picked by hand among samples the app reads correctly, so they do not measure its accuracy.", "",
        "## Pages with mistakes: InkForge", "",
        "- Source: written by InkForge v3, this project's handwriting model, trained on MathWriting (Google). One writer style per page; no real person's page.",
        "- Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share alike)",
        "- The mistakes in the working and in the graph labels are there on purpose, for the app's checker to find.",
        "- Graphs (axes and curves): drawn by code in `ml/export_ipad_demos.py`", "",
        "| Demo | Equation |", "|---|---|", *(f"| `{a}` | `{b}` |" for a, b in written), "",
        "## Equations: MathWriting", "",
        "- Source: MathWriting, a dataset for handwritten mathematical expression recognition (Philippe Gervais, Asya Fadeeva, Andrii Maksai; Google Research), "
        "https://arxiv.org/abs/2404.10690, validation split",
        "- Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share alike)",
        "- Changes: scaled and moved; coordinates rounded to 0.1; pen-up gaps kept between "
        f"{GAP_MS[0]:.0f} and {GAP_MS[1]:.0f} ms; whole demo sped up where it would last too long; several equations combined on the page demos", "",
        "| Demo | MathWriting sample |", "|---|---|", *(f"| `{a}` | `{b}` |" for a, b in rows), "",
        "## Boxes, arrows and words: DiDi", "",
        "- Source: The Digital Ink Diagram data (DiDi) dataset (Philippe Gervais, Thomas Deselaers, Emre Aksan, Otmar Hilliges; Google), "
        "https://arxiv.org/abs/2002.09303, validation split",
        "- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
        "- Changes: single elements taken from several drawings and arranged into a new flowchart; boxes stretched; arrows scaled and turned; "
        "resampled to 64 points per stroke; pen timing added", "",
        "| Demo | DiDi drawing | Element |", "|---|---|---|", *(f"| `{a}` | `{b}` | {c} |" for a, b, c in parts), "",
        "Because they contain MathWriting or InkForge ink, all demos as a whole, including the flowchart, may only be shared under CC BY-NC-SA 4.0.", ""])


# --------------------------------------------------------------------------- Checks


def ink_of(doc: dict) -> list[np.ndarray]:
    return [np.asarray(s, dtype=np.float64) for s in doc["strokes"]]


class Checker:
    """Reads the exported coordinates back with the models the app ships."""

    KIND = {"math": "Equation", "math_label": "Equation", "prose": "Text", "container": "Box", "connector": "Arrow", "drawing": "Drawing", "mark": "Mark", "scratch": "Mark"}

    def __init__(self, recogniser: Path, coordinator: Path) -> None:
        import torch
        from v3.export_onnx_v3 import OnnxRecognizerV3
        from v4.coordinator.eval_end_to_end import Coordinator

        self.reader = OnnxRecognizerV3(recogniser, precision="fp16", threads=6)
        self.coord = Coordinator(coordinator, torch.device("cpu"))

    def read(self, ink: list[np.ndarray], timed: bool) -> str:
        from v3.eval_v3 import featurize_eval_rows
        from v3.tokenizer_v3 import safe_standardize_v3

        row = {"id": "demo", "target": "", "strokes": [s[:, :2] for s in ink], "times": [s[:, 2] for s in ink] if timed else None}
        return safe_standardize_v3(self.reader.latex(self.reader.greedy(featurize_eval_rows([row], use_vision=True, use_strokes=True)))[0])

    def check(self, doc: dict, truth: list[dict]) -> list[str]:
        """Every difference between the models' answers and the truth, in words."""
        ink, wrong = ink_of(doc), []
        groups = [list(t["strokes"]) for t in truth]
        if doc["mode"] == "page":
            wrong += self.check_page(doc["id"], ink, truth)
        for t, g in zip(truth, groups):
            for timed in (True, False) if t["latex"] else ():
                if (got := self.read([ink[i] for i in g], timed)) != t["latex"]:
                    wrong.append(f"{'with' if timed else 'without'} times: {t['latex']} read as {got}")
        return wrong

    def check_page(self, demo: str, ink: list[np.ndarray], truth: list[dict]) -> list[str]:
        from v4.coordinator.eval_diagrams import predict
        from v4.coordinator.pagegen import RELATIONS as NAMES
        from v4.coordinator.pages import N_INK, resample
        from v4.coordinator.schema import CLASSES

        pts, wrong = np.stack([resample(s, N_INK) for s in ink]).astype(np.float32), []
        out = predict(self.coord, {"pts": pts, "meta": np.zeros((len(pts), 4), dtype=np.int32)})
        g, cls, _ = self.coord.segment(ink)
        if not (np.array_equal(g, out["group"]) and np.array_equal(cls, out["cls"])):
            wrong.append("`segment` and `predict` disagree")
        same = {}
        for i, t in enumerate(truth):
            if t["cls"] == "graph":  # the model never saw plots, so any grouping of them will do, as long as the equations stay whole
                continue
            at = np.asarray(t["strokes"])
            if np.array_equal(np.flatnonzero(g == g[at[0]]), at):
                same[int(g[at[0]])] = i
            else:
                wrong.append(f"item {i} ({t['cls']}): group is strokes {np.flatnonzero(np.isin(g, g[at])).tolist()}, not {at.tolist()}")
            if self.KIND[CLASSES[cls[at[0]]]] != self.KIND[t["cls"]]:
                wrong.append(f"item {i}: {t['cls']} seen as {CLASSES[cls[at[0]]]}")
        print(f"  {demo}: {len(truth)} true groups, {len(np.unique(g))} found")
        if demo not in RELATIONS:
            return wrong
        got = {(NAMES[r], same.get(a, "?"), same.get(b, "?")) for a, b, r in out["relate"](out["group"])}
        want = {(name, *p) for name, pairs in RELATIONS[demo].items() for p in pairs}
        wrong += [f"relation missed: {r}" for r in sorted(want - got, key=str)] + [f"relation not expected: {r}" for r in sorted(got - want, key=str)]
        print(f"  {demo}: {len(want & got)}/{len(want)} relations, {len(got - want)} extra")
        return wrong


def preview(doc: dict, path: Path) -> None:
    from PIL import Image, ImageDraw

    k = 2
    im = Image.new("RGB", (doc["width"] * k, doc["height"] * k), "white")
    d = ImageDraw.Draw(im)
    for s in ink_of(doc):
        p = [(x * k, y * k) for x, y in s[:, :2]]
        for x, y in p if len(p) < 3 else (p[0], p[-1]):
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill="black")
        d.line(p, fill="black", width=6, joint="curve")
    im.resize((doc["width"], doc["height"]), Image.LANCZOS).save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--shards", type=Path, default=ROOT / "v4-shards")
    ap.add_argument("--didi", type=Path, default=PHASE6 / "data/didi/didi_val.npz")
    ap.add_argument("--preview", type=Path, help="also draw every demo as a PNG in this folder")
    ap.add_argument("--verify", action="store_true", help="read every demo back with the models; a wrong one is an error and nothing is written")
    ap.add_argument("--recogniser", type=Path, default=ROOT / "inktex_v4/phase8_distill_mini/colab_final/onnx_winner")
    ap.add_argument("--coordinator", type=Path, default=PHASE6 / "bimodal_30m_v2/final_ema_step20000.pt")
    args = ap.parse_args()
    items = [i for d in DEMOS for i in d["items"]]
    mw = load_mathwriting(args.shards, {i["mw"] for i in items if "mw" in i})
    didi = load_didi(args.didi, {(i["didi"], i["group"]) for i in items if "didi" in i})
    ink = load_ink(INK)
    built = [build(d, mw, didi, ink) for d in DEMOS]
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        for doc, _ in built:
            preview(doc, args.preview / f"{doc['id']}.png")
    if args.verify:
        checker = Checker(args.recogniser, args.coordinator)
        wrong = {doc["id"]: w for doc, truth in built if (w := checker.check(json.loads(json.dumps(doc)), truth))}
        if wrong:
            sys.exit(f"misread, choose other samples:\n{json.dumps(wrong, indent=2)}")
        print(f"all {len(built)} demos read correctly")
    args.out.mkdir(parents=True, exist_ok=True)
    texts = {f"{doc['id']}.json": json.dumps(doc, separators=(",", ":"), ensure_ascii=False) for doc, _ in built}
    texts |= {"index.json": json.dumps([f"{doc['id']}.json" for doc, _ in built], indent=2), "ATTRIBUTION.md": attribution_text(DEMOS)}
    for name, text in texts.items():
        (args.out / name).write_text(text, encoding="utf-8", newline="\n")
    for doc, _ in built:
        lo, hi = bounds(ink_of(doc))
        print(f"{doc['id']:18s} {len(doc['strokes']):3d} strokes  {sum(map(len, doc['strokes'])):5d} points  {doc['strokes'][-1][-1][2] / 1000:5.1f} s  "
              f"{len(texts[doc['id'] + '.json']) / 1000:6.1f} kB  ink {lo.round().astype(int).tolist()}..{hi.round().astype(int).tolist()} on {doc['width']}x{doc['height']}")


if __name__ == "__main__":
    main()
