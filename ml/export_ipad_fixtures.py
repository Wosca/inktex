"""Parity fixtures for the iPad app's unit tests: real inputs with every intermediate result the Swift port has to reproduce.

  recognizer_fixtures.json  three equations: strokes -> strip, ink chunks -> greedy, beam, R2L and LM scores -> chosen LaTeX (v4-Mini, FP32 ONNX)
  raster_cases.json         made-up strokes that are hard to draw the way Pillow does, or that reach rare steps of the ink chunking (all have both blocks)
  page_fixture.json         one flowchart: strokes -> page features -> coordinator outputs -> groups, classes, relations (FP32 ONNX)
  linkage_cases.json        small merging problems, many with exact ties

Equations are human ink from the locked validation split of MathWriting (CC BY-NC-SA 4.0), the flowchart is from the validation split of Google's
DiDi (CC BY 4.0). Nothing else may be used here: this repository is public. The samples were picked by hand among correctly read ones whose decisions
have a clear margin, so that rounding (FP16, CoreML) does not flip them. They say nothing about accuracy.

Tensors are `{"dtype", "shape", "data"}`, `data` being base64 of raw DEFLATE of the little-endian bytes. Token lists end with EOS, LM `bodies` hold
neither BOS nor EOS. Token log-probabilities and LM scores are rounded to 6 digits before the app's decision rule reads them.

    python export_ipad_fixtures.py --verify    # also decodes with the PyTorch checkpoints; any difference is an error and nothing is written
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
from typing import Any, Sequence
import zlib

import numpy as np

ML_ROOT = Path(__file__).resolve().parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from export_ipad_demos import PHASE6, ROOT, load_mathwriting, place  # noqa: E402
from v2.ink_preprocess import chunk_ink_v2  # noqa: E402
from v3.export_onnx_v3 import LM_OUTPUTS, OnnxRecognizerV3, trim  # noqa: E402
from v3.vision_raster_v3 import render_strokes_to_strip_v3, strip_to_array  # noqa: E402
from v4.app_rerank import BEAM_SIZE, LENGTH_PENALTY, R2L_ALPHA, app_rerank, rule_for  # noqa: E402
from v4.coordinator.eval_diagrams import numbered  # noqa: E402
from v4.coordinator.export_onnx_coordinator import OnnxCoordinator, has_tied_shafts, ordered_pairs, relation_set, sigmoid  # noqa: E402
from v4.coordinator.grouping import average_linkage  # noqa: E402
from v4.coordinator.pagegen import REL_ID, RELATIONS  # noqa: E402
from v4.coordinator.schema import CLASSES  # noqa: E402

OUT = ML_ROOT.parent / "apps/ipad/InkTeXTests/Fixtures"
NAMES = ("recognizer_fixtures.json", "raster_cases.json", "page_fixture.json", "linkage_cases.json", "ATTRIBUTION.md")
RECOGNISER = ROOT / "inktex_v4/phase8_distill_mini/colab_final/onnx_winner"
COORDINATOR = PHASE6 / "onnx_v2"

# `times: False` leaves the recorded timing out, as for ink from a source without any.
EXPRESSIONS = [
    {"id": "short-no-times", "mw": "80aec72d69f19ac8", "times": False},
    {"id": "product-with-limit", "mw": "dcecb058b8cb0de3", "times": True},
    {"id": "long", "mw": "ee85047718693402", "times": True},
]
# A whole DiDi drawing. The words in two of its boxes are replaced by equations: box element -> MathWriting sample.
PAGE = {"didi": "didi-aa12b87f1c1d3f7a", "equations": {0: "62962a60b5563d0c", 4: "f04a953c756e3578"}, "fill": 0.66}

CAP_DOTS = {"1.8": 732, "2.5": 741, "3.5": 750, "5.0": 753, "7.5": 759}  # coarsening factor: dots in the case `cap-*`

MIN_LEAD = 2e-3  # every decision must be at least this clear (log-probability, logit or handwriting units), 100 times the FP32 rounding differences

KINDS = {"math": "equation", "math_label": "equation", "prose": "text", "container": "box", "connector": "arrow",
         "drawing": "drawing", "mark": "mark", "scratch": "mark"}
DTYPES = {"f32": "<f4", "f64": "<f8", "u8": "|u1", "bool": "|b1", "i64": "<i8"}

# --------------------------------------------------------------------------- Encoding


def encode(a: np.ndarray, dtype: str) -> dict[str, Any]:
    """The array must already have this type: a silent conversion would hide a wrong dtype step."""
    if a.dtype != np.dtype(DTYPES[dtype]):
        raise TypeError(f"expected {dtype}, got {a.dtype}")
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    return {"dtype": dtype, "shape": list(a.shape), "data": base64.b64encode(z.compress(np.ascontiguousarray(a).tobytes()) + z.flush()).decode()}


def decode(t: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(t["data"]), wbits=-15), DTYPES[t["dtype"]]).reshape(t["shape"]).copy()


def rounded(x: Any) -> Any:
    return [rounded(v) for v in x] if isinstance(x, (list, tuple, np.ndarray)) else round(float(x), 6)


def stroke_json(strokes: Sequence[np.ndarray], times: Sequence[np.ndarray] | None) -> list:
    return [[[float(x), float(y), None if times is None else float(times[i][j])] for j, (x, y) in enumerate(s)] for i, s in enumerate(strokes)]


def stroke_arrays(strokes: list) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Inverse of `stroke_json`."""
    xy = [np.array([p[:2] for p in s], np.float64) for s in strokes]
    return xy, None if strokes[0][0][2] is None else [np.array([p[2] for p in s], np.float64) for s in strokes]


# --------------------------------------------------------------------------- Recogniser


def raster_block(strokes: Sequence[np.ndarray]) -> dict[str, Any]:
    r = render_strokes_to_strip_v3(strokes)
    return {"image_width": r.image_width, "bucket_width": r.bucket_width, "scale": r.scale, "tensor": encode(strip_to_array(r), "u8")}


def ink_block(strokes: Sequence[np.ndarray], times: Sequence[np.ndarray] | None) -> dict[str, Any]:
    c = chunk_ink_v2(strokes, times)
    return {"valid_chunks": c.valid_chunks, "bucket": c.bucket, "coarsened": c.coarsened, "glyph_scale": c.glyph_scale,
            "chunk_points": encode(c.chunk_points, "f32"), "chunk_point_mask": encode(c.chunk_point_mask, "bool"),
            "chunk_meta": encode(c.chunk_meta, "f32"), "chunk_mask": encode(c.chunk_mask, "bool")}


def model_batch(raster: dict[str, Any], ink: dict[str, Any]) -> dict[str, np.ndarray]:
    """Encoder inputs for one equation, from its fixture blocks alone. Pixels become FP32 / 255."""
    return {"images": decode(raster["tensor"])[None].astype(np.float32) / np.float32(255), "image_widths": np.array([raster["image_width"]]),
            **{k: decode(ink[k])[None] for k in ("chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")}}


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def top(x: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-x, kind="stable")[:k]


def beam_search(rec: OnnxRecognizerV3, enc: dict[str, np.ndarray], beam: int = BEAM_SIZE,
                lp: float = LENGTH_PENALTY) -> tuple[list[list[int]], np.ndarray, float]:
    """`decode_beam_cached` for one equation on the ONNX decoder, before R2L rescoring. Returns token lists (with EOS), length-normalised scores, and the
    smallest lead of the last kept candidate over the first dropped one: rounding below it cannot change the beams."""
    c = rec.cfg
    banned = [c["pad_id"], c["bos_l2r_id"], c["bos_r2l_id"], c["unk_id"]]
    logits, cache = rec.step(np.array([[c["bos_l2r_id"]]]), 0, rec.empty_cache(1), enc)
    logp = log_softmax(logits[0, -1])
    logp[banned] = -1e9
    order = top(logp, beam + 1)
    lead = float(logp[order[-2]] - logp[order[-1]])
    score, rows, finished = logp[order[:beam]], [[int(t)] for t in order[:beam]], order[:beam] == c["eos_id"]
    lens = np.ones(beam, np.int64)
    cache = {k: np.repeat(v, beam, 0) for k, v in cache.items()}
    for pos in range(1, c["max_tokens"] - 1):
        if finished.all():
            break
        cur = np.where(finished, c["pad_id"], [r[-1] for r in rows])[:, None]
        logits, cache = rec.step(cur, pos, cache, enc)
        logp = log_softmax(logits[:, -1])
        logp[:, banned] = -1e9
        logp[finished] = -1e9
        logp[finished, c["pad_id"]] = 0.0  # a finished beam competes once, with its score unchanged
        raw, new_lens = score[:, None] + logp, lens + ~finished
        rank = (raw / new_lens[:, None] ** lp).ravel()
        order = top(rank, beam + 1)
        lead = min(lead, float(rank[order[-2]] - rank[order[-1]]))
        parent, token = np.divmod(order[:beam], logp.shape[1])
        score, lens = raw.ravel()[order[:beam]], new_lens[parent]
        rows = [rows[p] + [int(t)] for p, t in zip(parent, token)]
        finished = finished[parent] | (token == c["eos_id"])
        cache = {k: v[parent] for k, v in cache.items()}
    if not finished.all():
        raise ValueError("a beam ran into the token limit")
    return [trim(r, c["eos_id"]) for r in rows], score / lens**lp, lead


def token_logps(rec: OnnxRecognizerV3, enc: dict[str, np.ndarray], bodies: Sequence[Sequence[int]], direction: str) -> list[list[float]]:
    """`score_sequences_cached`: log-probability of every body token and then of EOS, in L2R order also for `r2l`. All beams run in one decoder call."""
    c, n = rec.cfg, max(map(len, bodies)) + 1
    seqs = [list(b) if direction == "l2r" else list(b)[::-1] for b in bodies]
    ids = np.array([[c[f"bos_{direction}_id"], *s] + [c["pad_id"]] * (n - 1 - len(s)) for s in seqs])
    logp = log_softmax(rec.step(ids, 0, rec.empty_cache(len(ids)), enc)[0])
    out = []
    for row, s in zip(logp, seqs):
        lps = row[np.arange(len(s) + 1), [*s, c["eos_id"]]].tolist()
        out.append(lps if direction == "l2r" else lps[:-1][::-1] + lps[-1:])
    return out


def lm_block(rec: OnnxRecognizerV3, bodies: list[list[int]]) -> dict[str, Any]:
    from v4.latex_prior_v4 import pack_l2r_r2l_batch

    return {"bodies": bodies, **{d: {k: rounded(v) for k, v in rec.lm_scores(ids).items()} for d, ids in zip(("l2r", "r2l"), pack_l2r_r2l_batch(bodies))}}


def expression(rec: OnnxRecognizerV3, spec: dict[str, Any], sample: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    """One `expressions` entry, and how clearly each decision was made."""
    src = rec.manifest["source"]
    strokes = stroke_json(sample["strokes"], sample["times"] if spec["times"] else None)
    xy, times = stroke_arrays(strokes)
    raster, ink = raster_block(xy), ink_block(xy, times)
    batch = model_batch(raster, ink)
    trace: dict[str, Any] = {}
    greedy = rec.greedy(batch, trace=trace)[0]
    lead = lambda x: float(np.diff(np.sort(np.asarray(x, np.float64).ravel())[-2:])[0])  # noqa: E731
    enc = rec.encode(batch)
    rows, l2r_norm, beam_lead = beam_search(rec, enc)
    r2l_sum = np.array([sum(x) for x in token_logps(rec, enc, [r[:-1] for r in rows], "r2l")])
    final = (1 - R2L_ALPHA) * l2r_norm + R2L_ALPHA * r2l_sum / np.array([len(r) for r in rows]) ** LENGTH_PENALTY
    order = top(final, len(final))
    rows = [rows[i] for i in order]
    bodies = [r[:-1] for r in rows]
    l2r, r2l = (rounded(token_logps(rec, enc, bodies, d)) for d in ("l2r", "r2l"))
    lm = lm_block(rec, bodies)
    rule = rule_for(src["checkpoint"]["sha256"], src["lm_checkpoint"]["sha256"])
    if rule is None:
        raise ValueError("the bundle has no LM fusion constants")
    scores, winner = app_rerank(l2r, r2l, lm["l2r"], lm["r2l"], rule)
    first = trace["logits"][0][0]
    best = top(first, 5)
    out = {"id": spec["id"], "source": f"mathwriting:{spec['mw']}", "latex": sample["latex"], "strokes": strokes, "raster": raster, "ink": ink,
           "greedy_ids": greedy, "greedy_first_step_top5": {"ids": best.tolist(), "logits": rounded(first[best])},
           "beam": {"beam_size": BEAM_SIZE, "length_penalty": LENGTH_PENALTY, "r2l_alpha": R2L_ALPHA, "ids": rows, "scores": rounded(final[order])},
           "l2r_token_logps": l2r, "r2l_token_logps": r2l, "lm": lm,
           "app_rerank": {"scores": scores, "winner": winner}, "final_latex": rec.latex([rows[winner]])[0]}
    return out, {"greedy": min(lead(x) for x in trace["logits"]), "beam": beam_lead, "order": float(-np.diff(final[order]).max()), "rerank": lead(scores)}


def recogniser_source(rec: OnnxRecognizerV3) -> dict[str, Any]:
    src = rec.manifest["source"]
    return {"checkpoint_sha256": src["checkpoint"]["sha256"], "lm_checkpoint_sha256": src["lm_checkpoint"]["sha256"], "precision": "fp32",
            "graphs_sha256": {g: m["sha256"] for g, m in rec.manifest["files"]["fp32"].items()}}


# --------------------------------------------------------------------------- Drawing and chunking cases


def raster_inputs() -> dict[str, list[np.ndarray]]:
    """Stroke sets for the drawing port. The strip is drawn three times too large in whole pixels, so slopes, rounding of ends and overlaps matter."""
    a = lambda *p: np.array(p, np.float64)  # noqa: E731
    turn = np.linspace(0, 2 * np.pi, 25)[:-1] + 0.05
    t = np.linspace(0, 1, 60)
    return {
        "single-dot": [a((3, 4))],
        "dots-and-a-bar": [a((0, 0)), a((0, 12)), a((-6, 6), (6, 6)), a((9.5, 11.75), (9.5, 11.75))],
        "horizontal": [a((0, 0), (40, 0)), a((3, 7.3), (31, 7.3), (12, 7.3))],
        "vertical": [a((0, 0), (0, 30)), a((8.4, 28), (8.4, 2))],
        "diagonal": [a((0, 0), (20, 20)), a((20, 0), (0, 20)), a((25, 0), (45, 20), (65, 0))],
        "steep": [a((0, 0), (2, 37)), a((7, 36), (6, 1)), a((10, 0), (13.3, 18), (12.1, 36))],
        "shallow": [a((0, 0), (37, 2)), a((1, 12), (38, 10.5)), a((0, 20), (18, 21.7), (37, 20.4))],
        "zero-length-segments": [a((0, 0), (0, 0), (10, 5), (10, 5), (10, 5), (20, 0), (20, 0)),
                                 a((5, 10), (5, 10), (5, 10)), a((15, 9), (15, 9.0001), (15, 14))],
        "fractional": [a((0.3331, 0.1249), (7.7177, 3.9181), (13.0909, 0.5003)), a((2.25, 6.6667), (2.7501, 9.1113)), a((9.9999, 6.0001), (10.0001, 9.9999))],
        "all-directions": [a((30 * np.cos(x) * 0.2, 30 * np.sin(x) * 0.2), (30 * np.cos(x), 30 * np.sin(x))) for x in turn],
        "dense-curve": [np.stack([20 * t + 6 * np.sin(9 * t), 8 * np.cos(7 * t)], 1), np.stack([3 + 0.02 * np.arange(200), 12 + 0.013 * np.arange(200)], 1)],
        "crossing-order": [a((0, 0), (24, 16)), a((0, 16), (24, 0)), a((12, -2), (12, 18)), a((-2, 8), (26, 8)),
                           a((11, 7), (13, 7), (13, 9), (11, 9), (11, 7))],
        "tall": [a((0, 14.0 * i), (6, 14.0 * i + 9), (12.5, 14.0 * i + 1)) for i in range(11)],  # height limits the scale
        "very-wide": [a((23.7 * i, 0), (23.7 * i + 8, 9 + i % 3), (23.7 * i + 15, 0.4 * i)) for i in range(28)],  # capped at 1536 pixels
        "far-from-origin": [a((-10250.5, 99871.25), (-10240.125, 99880.75)), a((-10236, 99871), (-10236, 99881), (-10228.75, 99876.5))],
    }


def ink_inputs() -> dict[str, list[np.ndarray]]:
    """Stroke sets for steps of `chunk_ink_v2` that the three equations never reach. Strokes with a third column have times.

    `cap-*`: zigzags and as many dots as make exactly 768 chunks (the most allowed) at that coarsening factor, so the factor before it is still too fine."""
    a = lambda *p: np.array(p, np.float64)  # noqa: E731
    zigzags = lambda n: [a(*((11 * i + 2.3 * j, 8 * (j % 2) + 0.7 * (i % 3)) for j in range(12))) for i in range(n)]  # noqa: E731
    dots = lambda n: [a((3 * (i % 40), -6 - 3 * (i // 40))) for i in range(n)]  # noqa: E731
    bars = [a((4 * i, 0), (4 * i + 1.5, 10)) for i in range(8)]  # they set the glyph height to 10
    i = np.arange(120)
    return {
        "dot-limits": [*bars, a((40, 5), (42.1, 5)), a((44, 5), (46.3, 5)), a((50, 5), (51.4, 5), (50, 5.1)), a((54, 5), (55.6, 5), (54, 5.1))],
        # Steps below 0.001 glyph heights: a point goes if it is too close to the last one kept. Times also run backwards, between strokes and within one.
        "close-points": [a((0, 0, 0), (0, 10, 180)), np.stack([5 + 0.004 * i, 3 + 0.004 * (i % 2), 400 + 7.5 * i + 3 * (i % 4)], 1),
                         a((9, 0, 1200), (9.002, 0.002, 1250), (9.004, 0, 1290), (9.006, 0.002, 1330), (12, 9, 1500)),
                         a((14, 0, 5200), (14, 4, 5100), (14, 9, 5400))],
        "tiny-strokes-far-apart": [a((3 * (k % 5), 25 * (k // 5)), (3 * (k % 5) + 1, 25 * (k // 5) + 1)) for k in range(20)],  # smallest glyph height
        "dots-128": dots(128),  # exactly the first bucket
        "bucket-512": zigzags(6) + dots(320),
        "coarsened": zigzags(37),  # by the first factor, 1.35
        **{f"cap-{f}": zigzags(3) + dots(n) for f, n in CAP_DOTS.items()},
        "too-many-chunks": zigzags(1) + dots(761) + zigzags(3),  # even the coarsest spacing does not fit: cut inside a stroke, the rest is dropped
    }


def synthetic_case(name: str, strokes: Sequence[np.ndarray]) -> dict[str, Any]:
    xy, times = [s[:, :2] for s in strokes], [s[:, 2] for s in strokes] if strokes[0].shape[1] == 3 else None
    return {"id": name, "strokes": stroke_json(xy, times), "raster": raster_block(xy), "ink": ink_block(xy, times)}


def raster_cases() -> dict[str, Any]:
    return {"format": "inktex-raster-cases-v1", "cases": [synthetic_case(k, s) for k, s in {**raster_inputs(), **ink_inputs()}.items()]}


# --------------------------------------------------------------------------- Page

# Every dtype step from strokes to coordinator inputs, as `eval_end_to_end.Coordinator.segment` runs it (numpy 2 and torch keep FP32 when an FP32 array
# meets a plain number, and the number is rounded to FP32 first). F64 = Double, F32 = Float.
# The order of FP32 sums and the last digit of hypot and log1p are free, so compare with a tolerance of about 1e-5. Links and canvas must be equal.
#
#  1  strokes              F64
#  2  resample to 64       F64  s = [0, running sum of hypot(dx, dy)]; t[k] = k * (total / 63), t[63] = total. x and y by linear interpolation: j = last index
#                               with s[j] <= t; exact value when s[j] == t or j is the last point, else (p[j+1]-p[j]) / (s[j+1]-s[j]) * (t-s[j]) + p[j].
#                               One point, or total 0: the first point 64 times.
#  3  pts                  F32  rounded once, here. Nothing below is F64 except the marked index weights and what follows the network.
#  4  unit (page_scale)    F32  side = larger of width and height per stroke; median (mean of the middle two) over the sides above
#                               0.15 * median(side), at least 1e-3
#  5  pts = pts / unit     F32
#  6  ink                  F32  pts - (smallest x, smallest y of the page). Page image, sampling points and relation graph use this.
#  7  thin 64 -> 24        F64  at[k] = k * (63 / 23), at[23] = 63; i = min(floor(at), 62); weight f = at - i, then rounded to F32
#                          F32  p[k] = pts[i] * (1 - f) + pts[i+1] * f    -> everything in 8 to 11 uses these 24 points, NOT `ink`: `box` has no origin shift
#  8  box                  F32  [min x, min y, max x, max y]; ctr = (lo + hi) / 2; size = hi - lo; big = max(larger size, 0.05)
#  9  shape                F32  [(p - ctr) / big, difference to the previous such point (first: 0)]
# 10  geom                 F32  [(ctr - page's smallest lo) / 20, log1p(size), log1p(sum of hypot steps), log1p(larger size / 0.05), (last p - first p) / big]
# 11  links                F32  distance = hypot(gap x, gap y) + 0.05 * hypot(centre difference); each stroke's 12 nearest (fewer on small pages) and its 3 next
#                               strokes in writing order, as pairs i < j, without repeats, sorted by i and then j (I64)
# 12  px_per_unit (k)      F32  per canvas min(w / (max ink x + 2), h / (max ink y + 2), 10); the first canvas with the largest k is used
# 13  image                F32  every segment of `ink` is drawn at a + (b - a) * 0/8 ... 7/8, computed as a * (1 - t) + b * t (a stroke's last point adds
#                               nothing). q = (point + 1) * k, clamped to [0, w - 1.001] and [0, h - 1.001]; each adds its four bilinear weights; clamp to 1;
#                               3x3 blur, zero outside, [1/4, 1/2, 1/4] in both directions times 1.8; clamp to 1
# 14  points               F32  (ink[0, 9, 18, ..., 63] + 1) * k / (w, h) * 2 - 1
#     network              F32
# 15  link probability     F32  sigmoid of the logit, then widened to F64: `average_linkage` adds, divides and compares F64 (strictly above 0.5)
# 16  class of a group     F64  largest sum of its strokes' log-softmax class scores (`Coordinator` sums them in F32; the winner is the same)
# 17  relations            F32  sigmoid(logit) > 0.8 for every ordered pair of groups, numbered by first stroke


def load_drawing(path: Path, doc: str) -> dict[str, Any]:
    """One whole DiDi drawing: strokes in writing order, (class, element) per stroke, annotated relations and texts."""
    if path.stem != "didi_val":
        raise ValueError("only the DiDi validation split may be used")
    with np.load(path) as z:
        d = {k: z[k] for k in ("points", "stroke_lens", "page_strokes", "page_relations", "meta", "docs", "relations", "info")}
    so, po, ro = (np.r_[0, np.cumsum(d[k])] for k in ("stroke_lens", "page_strokes", "page_relations"))
    i = d["docs"].tolist().index(doc)
    return {"strokes": [d["points"][so[s]:so[s + 1]].astype(np.float64) for s in range(po[i], po[i + 1])], "meta": d["meta"][po[i]:po[i + 1], :2],
            "relations": d["relations"][ro[i]:ro[i + 1]].tolist(), "texts": json.loads(d["info"][i])["texts"]}


def build_page(drawing: dict[str, Any], mw: dict[str, dict]) -> tuple[list[np.ndarray], list[dict[str, Any]], set[tuple[int, int, int]]]:
    """Strokes of the page, what each object is, and its true relations between object numbers (by first stroke)."""
    inside = {box: word for box, word, r in drawing["relations"] if r == REL_ID["encloses"]}
    new = {inside[int(box)]: (int(box), sample) for box, sample in PAGE["equations"].items()}
    strokes, objects, number = [], [], {}
    for s, (cls, q) in zip(drawing["strokes"], drawing["meta"].tolist()):
        if q not in number:
            number[q] = len(objects)
            objects.append({"kind": "equation" if q in new else KINDS[CLASSES[cls]], "text": drawing["texts"].get(str(q)), "strokes": []})
            if q in new:
                box = np.concatenate([p for p, (_, e) in zip(drawing["strokes"], drawing["meta"].tolist()) if e == new[q][0]])
                lo, hi = box.min(0), box.max(0)
                ink = place(mw[new[q][1]]["strokes"], {"box": (*((lo + hi) / 2), *(PAGE["fill"] * (hi - lo)))}, False)
                objects[-1] |= {"text": mw[new[q][1]]["latex"], "strokes": list(range(len(strokes), len(strokes) + len(ink)))}
                strokes += ink
        if q not in new:
            objects[number[q]]["strokes"].append(len(strokes))
            strokes.append(s)
    labels = {(word, box, REL_ID["labels"]) for word, (box, _) in new.items()}  # as in training, an equation inside a box also labels it
    truth = {(number[a], number[b], r) for a, b, r in {tuple(r) for r in drawing["relations"]} | labels}
    return [np.round(s, 2) for s in strokes], objects, truth


def page_features(coord: OnnxCoordinator, strokes: Sequence[np.ndarray]) -> dict[str, Any]:
    """The `features` block, one row per stroke (the graphs want an extra leading 1 for all but `ink`, `links` and the relation graph's `box`)."""
    from v4.coordinator.pages import N_INK, page_scale, resample

    x = coord.features(strokes)
    pts = np.stack([resample(s, N_INK) for s in strokes]).astype(np.float32)
    h, w = x["image"].shape[2:]
    size = x["ink"].max((0, 1)) + np.float32(2)
    k = min(np.float32(w) / size[0], np.float32(h) / size[1], np.float32(coord.pre["px_per_unit"]))
    return {"pts": encode(pts, "f32"), "page_scale": page_scale(pts), **{k: encode(x[k], "f32") for k in ("ink", "shape", "geom", "box")},
            "links": encode(x["links"], "i64"), "image": encode(x["image"], "f32"), "canvas": [h, w], "px_per_unit_used": float(k),
            "points": encode(x["points"][0], "f32")}


def page_outputs(coord: OnnxCoordinator, strokes: Sequence[np.ndarray]) -> tuple[dict[str, Any], dict[str, float]]:
    """The `outputs` block, and how far every decision is from its threshold (in logits)."""
    raw, classes = coord.segment(strokes)
    page, t = coord.page, coord.thresholds
    groups, ids = numbered(raw)
    pairs = ordered_pairs(len(ids))
    logits = coord.relation_logits(page, groups, pairs)
    relations = relation_set(logits, pairs, np.arange(len(ids)), t["relation"])
    by_class = np.sort(page["class_logits"], 1)
    logit = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
    margin = {"class": float((by_class[:, -1] - by_class[:, -2]).min()), "link": float(np.abs(page["link_logits"] - logit(t["link"])).min()),
              "relation": float(np.abs(logits - logit(t["relation"])).min())}
    return {**{k: encode(page[k], "f32") for k in ("class_logits", "link_logits", "states")}, "link_probs": encode(sigmoid(page["link_logits"]), "f32"),
            "linkage_groups": encode(raw, "i64"), "groups": encode(groups.astype(np.int64), "i64"), "classes": encode(classes, "i64"),
            "pairs": encode(pairs, "i64"), "relation_logits": encode(logits, "f32"), "relations": sorted(map(list, relations))}, margin


def canvas_cases(pre: dict[str, Any]) -> list[dict[str, Any]]:
    """Canvas and scale for pages whose ink reaches (x, y) handwriting units. The page above needs no shrinking; these cover every canvas, with and without."""
    import torch
    from v4.coordinator.bimodal import draw

    out = []
    for x, y in ((0, 0), (62, 62), (62.5, 30), (30, 62.5), (60, 80), (75, 53), (53, 75),
                 (74, 52), (91, 43), (43, 91), (200, 90), (90, 200), (120, 110), (500, 20), (20, 500)):
        image, k = draw(torch.tensor([[[[0, 0], [x, y]]]], dtype=torch.float32), torch.ones(1, 1, dtype=torch.bool), pre["canvases"], pre["px_per_unit"])
        out.append({"extent": [x, y], "canvas": list(image.shape[1:]), "px_per_unit_used": k.item()})
    return out


def nearest_link_lead(box: np.ndarray, k: int) -> float:
    """Smallest difference between a stroke's k-th and next nearest stroke. Equal distances would leave the choice of links to the sorting routine."""
    gap = [np.maximum(0, np.maximum(box[:, None, a] - box[None, :, a + 2], box[None, :, a] - box[:, None, a + 2])) for a in (0, 1)]
    ctr = (box[:, :2] + box[:, 2:]) / 2
    d = np.sort(np.hypot(*gap) + 0.05 * np.hypot(*(ctr[:, None] - ctr[None]).transpose(2, 0, 1)) + np.diag(np.full(len(box), np.inf)), 1)
    return float((d[:, k] - d[:, k - 1]).min()) if len(box) > k + 1 else float("inf")


def page_fixture(coord: OnnxCoordinator, drawing: dict[str, Any], mw: dict[str, dict]) -> tuple[dict[str, Any], dict[str, float]]:
    strokes, objects, truth = build_page(drawing, mw)
    features = page_features(coord, strokes)
    outputs, margin = page_outputs(coord, strokes)
    margin["nearest_links"] = nearest_link_lead(coord.page["box"], coord.pre["links"]["k_space"])
    groups, classes = decode(outputs["groups"]), decode(outputs["classes"])
    want = np.empty(len(strokes), np.int64)
    for i, o in enumerate(objects):
        want[o["strokes"]] = i
    if not np.array_equal(groups, want) or any(KINDS[CLASSES[classes[o["strokes"][0]]]] != o["kind"] for o in objects):
        raise ValueError("the coordinator does not find the true objects, choose another page")
    if {tuple(r) for r in outputs["relations"]} != truth:
        raise ValueError("the coordinator does not find the true relations, choose another page")
    if has_tied_shafts(coord.page["ink"], groups):
        raise ValueError("two strokes of a group are equally long, so the relation logits depend on rounding")
    m = coord.manifest
    return {"format": "inktex-page-fixture-v1",
            "source": {"checkpoint_sha256": m["source"]["checkpoint"]["sha256"], "precision": "fp32",
                       "graphs_sha256": {g: f["sha256"] for g, f in m["files"]["fp32"].items()}},
            "meta": {"didi": PAGE["didi"], "mathwriting": list(PAGE["equations"].values()), "classes": list(CLASSES), "relations": list(RELATIONS),
                     "thresholds": m["thresholds"], "objects": objects},
            "strokes": [s.tolist() for s in strokes], "features": features, "outputs": outputs, "canvas_cases": canvas_cases(coord.pre)}, margin


# --------------------------------------------------------------------------- Merging cases


def partition(groups: np.ndarray) -> set[frozenset]:
    return {frozenset(np.flatnonzero(groups == g).tolist()) for g in np.unique(groups)}


def order_matters(n: int, links: np.ndarray, prob: np.ndarray, threshold: float) -> bool:
    """Does numbering the strokes backwards give other groups? Only exact ties can do that."""
    back = average_linkage(n, np.sort(n - 1 - links, 1), prob, threshold)[::-1]
    return partition(back) != partition(average_linkage(n, links, prob, threshold))


def linkage_cases(count: int = 24) -> dict[str, Any]:
    """`groups` are the ids `average_linkage` returns (a stroke of the group, depending on merge order), `groups_numbered` count from 0 by first stroke."""
    rng, cases = np.random.default_rng(20261224), []

    def add(kind: str, n: int, links: np.ndarray, prob: np.ndarray, threshold: float) -> None:
        g = average_linkage(n, links, prob, threshold)
        cases.append({"id": f"{len(cases):02d}-{kind}", "n": n, "links": encode(links, "i64"), "prob": encode(prob, "f64"), "threshold": threshold,
                      "groups": encode(g, "i64"), "groups_numbered": encode(numbered(g)[0].astype(np.int64), "i64")})

    add("one-stroke", 1, np.zeros((0, 2), np.int64), np.zeros(0), 0.5)
    add("no-links", 4, np.zeros((0, 2), np.int64), np.zeros(0), 0.5)
    add("exactly-at-threshold", 3, np.array([[0, 1], [1, 2]]), np.array([0.5, 0.5]), 0.5)  # must be above, not equal
    add("all-equal", 6, np.array([[i, j] for i in range(6) for j in range(i + 1, 6) if j - i < 3]), np.full(9, 0.75), 0.5)
    while len(cases) < count:
        ties = len(cases) % 3 != 0
        n = int(rng.integers(4, 15))
        every = np.array([[i, j] for i in range(n) for j in range(i + 1, n)])
        links = every[rng.random(len(every)) < rng.uniform(0.35, 1)]
        # Eighths and their small sums are exact in F64, so equal means are exactly equal. The others are F32 probabilities, as from the network.
        prob = rng.integers(1, 9, len(links)) / 8 if ties else rng.random(len(links)).astype(np.float32).astype(np.float64)
        threshold = float(rng.choice([0.375, 0.5, 0.625]))
        merged = len(links) and 1 < len(partition(average_linkage(n, links, prob, threshold))) < n - 1
        if merged and (not ties or order_matters(n, links, prob, threshold)):
            add("ties" if ties else "random", n, links, prob, threshold)
    return {"format": "inktex-linkage-cases-v1", "cases": cases}


# --------------------------------------------------------------------------- PyTorch check


def verify_expressions(doc: dict[str, Any], checkpoint: Path, lm_checkpoint: Path | None) -> dict[str, float]:
    """The PyTorch checkpoint must give the same tokens, and scores within 1e-4 (LM 1e-3). Returns the largest differences."""
    import hashlib
    import torch
    from v3.model_v3 import load_v3_checkpoint

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != doc["source"]["checkpoint_sha256"]:
        raise ValueError(f"{checkpoint} is not the checkpoint of the ONNX bundle")
    model, tok, _ = load_v3_checkpoint(checkpoint, "cpu")
    dec, worst = model.eval().decoder, {"beam_score": 0.0, "l2r_token_logp": 0.0, "r2l_token_logp": 0.0}
    for e in doc["expressions"]:
        with torch.inference_mode():
            memory, mask, _ = model.encode(**{k: torch.from_numpy(v) for k, v in model_batch(e["raster"], e["ink"]).items()})
            greedy = dec.decode_greedy_cached(memory, mask, bos_id=tok.bos_l2r_id, eos_id=tok.eos_id, pad_id=tok.pad_id)[0].tolist()
            beam = dec.decode_beam_cached(memory, mask, beam_size=BEAM_SIZE, length_penalty=LENGTH_PENALTY, r2l_alpha=R2L_ALPHA)
            kv, bias = dec._prepare_memory(memory, mask)
            logps = {d: dec.score_sequences_cached(e["lm"]["bodies"], [0] * BEAM_SIZE, kv, bias, direction=d)[0] for d in ("l2r", "r2l")}
        if greedy != e["greedy_ids"] or [trim(r, tok.eos_id) for r in beam["beam_tokens"][0]] != e["beam"]["ids"]:
            raise AssertionError(f"{e['id']}: PyTorch and onnxruntime decode different tokens")
        worst["beam_score"] = max(worst["beam_score"], float(np.abs(np.subtract(beam["beam_scores"][0], e["beam"]["scores"])).max()))
        for d, rows in logps.items():
            diffs = [float(np.abs(np.subtract(a, b)).max()) for a, b in zip(rows, e[f"{d}_token_logps"], strict=True)]
            worst[f"{d}_token_logp"] = max(worst[f"{d}_token_logp"], *diffs)
    if max(worst.values()) > 1e-4:
        raise AssertionError(f"PyTorch and onnxruntime scores differ: {worst}")
    if lm_checkpoint:
        from v4.latex_prior_v4 import load_latex_prior_v4, pack_l2r_r2l_batch

        lm, _ = load_latex_prior_v4(lm_checkpoint, torch.device("cpu"))
        worst["lm"] = 0.0
        for e in doc["expressions"]:
            for d, ids in zip(("l2r", "r2l"), pack_l2r_r2l_batch(e["lm"]["bodies"])):
                with torch.inference_mode():
                    ref = lm.eval().encode_and_score_sequences(ids)
                worst["lm"] = max(worst["lm"], *(float(np.abs(ref[k].numpy() - e["lm"][d][k]).max()) for k in LM_OUTPUTS))
        if worst["lm"] > 1e-3:
            raise AssertionError(f"PyTorch and onnxruntime LM scores differ: {worst}")
    return worst


def verify_page(doc: dict[str, Any], checkpoint: Path) -> dict[str, float]:
    """`eval_end_to_end.Coordinator.segment` and `eval_diagrams.predict` must give the same groups, classes and relations, and the network the same logits."""
    import torch
    from v4.coordinator.eval_diagrams import predict
    from v4.coordinator.eval_end_to_end import Coordinator
    from v4.coordinator.export_onnx_coordinator import torch_network, torch_relation_logits

    strokes = [np.array(s) for s in doc["strokes"]]
    f, o = ({k: decode(v) if isinstance(v, dict) else v for k, v in doc[b].items()} for b in ("features", "outputs"))
    coord = Coordinator(checkpoint, torch.device("cpu"))
    groups, classes, _ = coord.segment(strokes)
    out = predict(coord, {"pts": f["pts"], "meta": np.zeros((len(strokes), 4), np.int32)})
    at, ids = numbered(out["group"])
    names = {int(g): i for i, g in enumerate(ids)}
    relations = sorted([names[a], names[b], r] for a, b, r in out["relate"](out["group"]))
    same = [np.array_equal(groups, o["linkage_groups"]), np.array_equal(at, o["groups"]), np.array_equal(classes, o["classes"]), relations == o["relations"]]
    if not all(same):
        raise AssertionError(f"PyTorch disagrees on the page (groups, numbered groups, classes, relations): {same}")
    x = {k: f[k] for k in ("ink", "shape", "geom", "box", "links")} | {"cls": np.zeros(len(strokes), np.int64), "same": np.zeros(len(f["links"]), np.float32)}
    ref = torch_network(coord.model, x, True)
    worst = {k: float(np.abs(ref[k] - o[k]).max()) for k in ("class_logits", "link_logits", "states")}
    page = {"states": ref["states"], "box": f["box"], "ink": f["ink"]}
    worst["relation_logits"] = float(np.abs(torch_relation_logits(coord.model, page, at, o["pairs"]) - o["relation_logits"]).max())
    if max(worst.values()) > 5e-4:
        raise AssertionError(f"PyTorch and onnxruntime differ on the page: {worst}")
    return worst


# --------------------------------------------------------------------------- Files


def attribution_text() -> str:
    equations = [("recognizer_fixtures.json", e["mw"], "" if e["times"] else "timing left out") for e in EXPRESSIONS]
    equations += [("page_fixture.json", mw, "scaled and moved into a box, rounded to 0.01, timing left out") for mw in PAGE["equations"].values()]
    return "\n".join([
        "# Test ink: sources and licences", "",
        "`recognizer_fixtures.json` and `page_fixture.json` contain real handwriting from two public datasets, and numbers computed from it. They are not covered",
        "by this repository's MIT License. The samples were picked by hand among ones the app reads correctly, so they do not measure its accuracy.",
        "`raster_cases.json`, `linkage_cases.json` and the `.onnx` files are made up and contain nobody's handwriting.", "",
        "Written by `ml/export_ipad_fixtures.py`.", "",
        "## Equations: MathWriting", "",
        "- Source: MathWriting, a dataset for handwritten mathematical expression recognition (Philippe Gervais, Asya Fadeeva, Andrii Maksai; Google Research), "
        "https://arxiv.org/abs/2404.10690, validation split",
        "- Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, share alike)", "",
        "| File | MathWriting sample | Changes |", "|---|---|---|", *(f"| `{a}` | `{b}` | {c or 'none'} |" for a, b, c in equations), "",
        "## Flowchart: DiDi", "",
        "- Source: The Digital Ink Diagram data (DiDi) dataset (Philippe Gervais, Thomas Deselaers, Emre Aksan, Otmar Hilliges; Google), "
        "https://arxiv.org/abs/2002.09303, validation split",
        "- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
        f"- Drawing `{PAGE['didi'].removeprefix('didi-')}` in `page_fixture.json`. Changes: the words in {len(PAGE['equations'])} boxes replaced by equations; "
        "resampled to 64 points per stroke; rounded to 0.01", "",
        "Because it also contains MathWriting ink, `page_fixture.json` as a whole may only be shared under CC BY-NC-SA 4.0.", ""])


def dump(doc: dict[str, Any]) -> str:
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--shards", type=Path, default=ROOT / "v4-shards")
    ap.add_argument("--didi", type=Path, default=PHASE6 / "data/didi/didi_val.npz")
    ap.add_argument("--recogniser", type=Path, default=RECOGNISER)
    ap.add_argument("--coordinator", type=Path, default=COORDINATOR)
    ap.add_argument("--verify", action="store_true", help="compare with the PyTorch checkpoints; a difference is an error and nothing is written")
    ap.add_argument("--recogniser-ckpt", type=Path, default=ROOT / "inktex_v4/phase8_distill_mini/colab_final/soups/soup_s1_2way.pt")
    ap.add_argument("--lm-ckpt", type=Path, help="LM checkpoint of the bundle, compared too if given")
    ap.add_argument("--coordinator-ckpt", type=Path, default=PHASE6 / "bimodal_30m_v2/final_ema_step20000.pt")
    args = ap.parse_args()

    show = lambda d: ", ".join(f"{k} {v:.2g}" for k, v in d.items())  # noqa: E731
    mw = load_mathwriting(args.shards, {e["mw"] for e in EXPRESSIONS} | set(PAGE["equations"].values()))
    rec = OnnxRecognizerV3(args.recogniser, threads=1)  # one thread: the same bytes on every run
    built = [expression(rec, e, mw[e["mw"]]) for e in EXPRESSIONS]
    readings = {"format": "inktex-recognizer-fixtures-v1", "source": recogniser_source(rec), "expressions": [e for e, _ in built]}
    for e, margin in built:
        r, ink = e["raster"], e["ink"]
        print(f"{e['id']:20s} {len(e['strokes']):3d} strokes  strip {r['image_width']}/{r['bucket_width']}  chunks {ink['valid_chunks']}/{ink['bucket']}  "
              f"winner {e['app_rerank']['winner']}  {'right' if e['final_latex'] == e['latex'] else 'WRONG'}  {e['final_latex']}\n"
              f"{'':20s} smallest leads: {show(margin)}")
    del rec
    coord = OnnxCoordinator(args.coordinator, threads=1)
    page, margin = page_fixture(coord, load_drawing(args.didi, PAGE["didi"]), mw)
    print(f"page: {len(page['strokes'])} strokes, {len(page['meta']['objects'])} objects, {len(page['outputs']['relations'])} relations, "
          f"canvas {page['features']['canvas']}, {page['features']['px_per_unit_used']:.3f} pixels per unit\n{'':20s} smallest leads: {show(margin)}")
    if weak := [m for m in (margin, *(m for _, m in built)) if min(m.values()) < MIN_LEAD]:
        raise ValueError(f"a decision is too close to call, choose another sample: {weak}")
    if args.verify:
        print(f"PyTorch, equations: {show(verify_expressions(readings, args.recogniser_ckpt, args.lm_ckpt))}")
        print(f"PyTorch, page: {show(verify_page(page, args.coordinator_ckpt))}")
    args.out.mkdir(parents=True, exist_ok=True)
    texts = dict(zip(NAMES, (dump(readings), dump(raster_cases()), dump(page), dump(linkage_cases()), attribution_text())))
    for name, text in texts.items():
        (args.out / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{name:26s} {len(text.encode()) / 1000:7.1f} kB")


if __name__ == "__main__":
    main()
