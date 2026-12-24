"""The parity fixtures of the iPad app: the committed files are current, consistent and match the preprocessing code. Only the last tests need models."""
from __future__ import annotations

import base64
import inspect
import json
import math
from pathlib import Path
import re
import sys
import zlib

import numpy as np
import pytest
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

import export_ipad_fixtures as fx  # noqa: E402
from v2 import ink_preprocess  # noqa: E402
from v4.app_rerank import app_rerank, base_score, rule_for  # noqa: E402
from v4.coordinator.bimodal import BimodalConfig  # noqa: E402
from v4.coordinator.export_onnx_coordinator import OnnxCoordinator, ordered_pairs, preprocessing  # noqa: E402
from v4.coordinator.grouping import average_linkage, smooth_classes  # noqa: E402

LIBM = 1e-6  # sin, log and FP32 sums may differ in the last digit between platforms


def load(name: str) -> dict:
    return json.loads((fx.OUT / name).read_text(encoding="utf-8"))


EXPRESSIONS, RASTER, PAGE, LINKAGE = (load(n) for n in fx.NAMES[:4])
by_id = {"argvalues": EXPRESSIONS["expressions"], "ids": lambda e: e["id"]}


def same(new, old, path: str = "") -> None:
    """Equal structure, integers, strings and pixels; floats up to LIBM. Tensors are compared decoded, because zlib versions compress differently."""
    if isinstance(old, dict) and "data" in old:
        a, b = fx.decode(new), fx.decode(old)
        assert a.dtype == b.dtype and a.shape == b.shape, path
        assert np.array_equal(a, b) if a.dtype.kind != "f" else np.abs(a - b).max(initial=0) <= LIBM, path
    elif isinstance(old, dict):
        assert new.keys() == old.keys(), path
        for k in old:
            same(new[k], old[k], f"{path}/{k}")
    elif isinstance(old, list):
        assert len(new) == len(old), path
        for i, (a, b) in enumerate(zip(new, old)):
            same(a, b, f"{path}/{i}")
    else:
        assert type(new) is type(old) and (new == old or (isinstance(old, float) and math.isclose(new, old, rel_tol=LIBM, abs_tol=LIBM))), path


def feature_coordinator() -> OnnxCoordinator:
    """The class without its models: enough for the page features."""
    c = object.__new__(OnnxCoordinator)
    c.pre = preprocessing(BimodalConfig())
    return c


# --------------------------------------------------------------------------- Files


def test_files_sizes_and_licences():
    files = [fx.OUT / n for n in fx.NAMES]
    assert sum(f.stat().st_size for f in files) < 3_000_000
    note = (fx.OUT / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert note == fx.attribution_text() and "CC BY-NC-SA 4.0" in note and "CC BY 4.0" in note
    assert [e["source"].removeprefix("mathwriting:") for e in EXPRESSIONS["expressions"]] == [e["mw"] for e in fx.EXPRESSIONS]
    assert PAGE["meta"]["didi"] == fx.PAGE["didi"] and PAGE["meta"]["mathwriting"] == list(fx.PAGE["equations"].values())
    used = (fx.PAGE["didi"], *PAGE["meta"]["mathwriting"], *(e["source"] for e in EXPRESSIONS["expressions"]))
    assert all(f"`{i.split(':')[-1].removeprefix('didi-')}`" in note for i in used)
    text = "".join(f.read_text(encoding="utf-8") for f in files)
    assert not re.search(r"iamondo|ink_bank|crohme|didi_test", text, re.I) and not re.search(r"\b[A-Z]:[\\/]", text)  # other sources, local paths


def test_formats():
    assert [d["format"] for d in (EXPRESSIONS, RASTER, PAGE, LINKAGE)] == [
        "inktex-recognizer-fixtures-v1", "inktex-raster-cases-v1", "inktex-page-fixture-v1", "inktex-linkage-cases-v1"]
    assert len(EXPRESSIONS["expressions"]) == 3 and len(RASTER["cases"]) >= 12 and len(LINKAGE["cases"]) >= 20
    for e in EXPRESSIONS["expressions"]:
        assert {"id", "latex", "strokes", "raster", "ink", "greedy_ids", "beam", "l2r_token_logps", "r2l_token_logps", "lm", "app_rerank",
                "final_latex"} <= e.keys()
    shapes = {k: v["shape"] for b in ("features", "outputs") for k, v in PAGE[b].items() if isinstance(v, dict)}
    s, e, r, (h, w) = len(PAGE["strokes"]), shapes["links"][0], shapes["pairs"][0], PAGE["features"]["canvas"]
    assert shapes == {"pts": [s, 64, 2], "ink": [s, 64, 2], "shape": [s, 24, 4], "geom": [s, 8], "box": [s, 4], "links": [e, 2], "image": [1, 1, h, w],
                      "points": [s, 8, 2],
                      "class_logits": [s, 8], "link_logits": [e], "states": [s, 384], "link_probs": [e], "linkage_groups": [s], "groups": [s], "classes": [s],
                      "pairs": [r, 2], "relation_logits": [r, 8]}


def test_tensor_encoding():
    a = np.arange(-6, 6, dtype=np.float32).reshape(3, 4) / 7
    t = fx.encode(a, "f32")
    assert zlib.decompressobj(-15).decompress(base64.b64decode(t["data"])) == a.astype("<f4").tobytes()  # raw DEFLATE, which is what Apple calls .zlib
    assert np.array_equal(fx.decode(t), a) and fx.decode(fx.encode(np.zeros((0, 2), np.int64), "i64")).shape == (0, 2)
    assert np.array_equal(fx.decode(fx.encode(a.T, "f32")), a.T)  # not contiguous
    with pytest.raises(TypeError):
        fx.encode(a.astype(np.float64), "f32")


# --------------------------------------------------------------------------- Preprocessing


@pytest.mark.parametrize("e", **by_id)
def test_expression_inputs(e):
    xy, times = fx.stroke_arrays(e["strokes"])
    same(fx.raster_block(xy), e["raster"])
    same(fx.ink_block(xy, times), e["ink"])


def test_expressions_cover_the_cases_that_matter():
    short, middle, long = EXPRESSIONS["expressions"]
    assert short["strokes"][0][0][2] is None and middle["strokes"][0][0][2] is not None
    assert len({e["raster"]["bucket_width"] for e in (short, middle, long)}) == 3 and long["raster"]["bucket_width"] >= 1024
    assert middle["ink"]["bucket"] == 128 and long["ink"]["bucket"] == 256
    assert middle["greedy_ids"] != middle["beam"]["ids"][0] and [e["app_rerank"]["winner"] for e in (short, middle, long)] == [0, 1, 1]  # the LM changes two


def test_raster_cases():
    same(fx.raster_cases(), RASTER)
    r = {c["id"]: c["raster"] for c in RASTER["cases"]}
    assert r["very-wide"]["image_width"] == r["very-wide"]["bucket_width"] == 1536
    assert r["tall"]["image_width"] < 60 and all(fx.decode(x["tensor"])[0].any() for x in r.values())


def test_synthetic_ink_reaches_every_chunking_step():
    ink, dots, spacing = {c["id"]: c["ink"] for c in RASTER["cases"]}, {}, {}
    for c in RASTER["cases"]:
        dots[c["id"]] = fx.decode(c["ink"]["chunk_meta"])[:, 9].sum()
        spacing[c["id"]] = ink_preprocess.resample_and_featurize_strokes(*fx.stroke_arrays(c["strokes"]), max_total_chunks=768).effective_spacing / 0.05
    assert {x["bucket"] for x in ink.values()} == {128, 256, 512, 768}
    assert ink["dots-128"]["valid_chunks"] == ink["dots-128"]["bucket"] == 128 and 256 < ink["bucket-512"]["valid_chunks"] <= 512
    assert dots["single-dot"] == 1 and dots["dots-and-a-bar"] == 3 and dots["dot-limits"] == 2  # two of the four short strokes there are just too long
    factors = {"coarsened": 1.35, **{f"cap-{f}": float(f) for f in fx.CAP_DOTS}, "too-many-chunks": 7.5}
    assert {k for k, x in ink.items() if x["coarsened"]} == factors.keys()
    assert spacing == pytest.approx({k: factors.get(k, 1.0) for k in ink})
    assert all(x["valid_chunks"] == 768 for k, x in ink.items() if k.startswith(("cap-", "too-many")))
    assert np.abs(fx.decode(ink["very-wide"]["chunk_points"])[..., 0]).max() == 32  # clipped


# Mistakes a port could make: (text in `v2/ink_preprocess.py`, what it becomes).
MISTAKES = {
    "no coarsening": ("    if not fits(resampled):\n        coarsened", "    if False:\n        coarsened"),
    **{f"no factor {f}": (f"{f}, ", "") for f in ("1.35", "1.8", "2.5", "3.5", "5.0")}, "no factor 7.5": (", 7.5)", ")"),
    "cap is exclusive": ("cfg.chunk_hop) > chunk_cap", "cfg.chunk_hop) >= chunk_cap"),
    "buckets": ("(128, 256, 512, 768)", "(128, 256, 400, 768)"), "bucket is exclusive": ("if count <= b:", "if count < b:"),
    "no de-duplication": ("dedupe_eps: float = 1e-3", "dedupe_eps: float = 0.0"),
    "distance to the previous point": ("xy[i] - xy[keep[-1]]", "xy[i] - xy[i - 1]"),
    "times not de-duplicated": ("(t[idx] if t is not None", "(t[:len(idx)] if t is not None"),
    "no clipping": ("coord_clip: float = 32.0", "coord_clip: float = 1e9"), "smallest glyph height": ("lo = 0.08 * expr_h", "lo = 0.0 * expr_h"),
    "dot width": ("< 0.22", "< 0.25"), "dot length": ("< 0.30)", "< 0.33)"),
    "negative time steps": ("np.maximum(0.0, np.diff(s_t))", "np.abs(np.diff(s_t))"),
    "negative pauses": ("max(0.0, float(s_t[0]) - prev_time)", "abs(float(s_t[0]) - prev_time)"),
    "longest pause": ("np.minimum(dts, cfg.max_delta_ms)", "dts"),
}


@pytest.mark.parametrize("mistake", [None, *MISTAKES])
def test_synthetic_ink_detects_mistakes(mistake):
    text, scope = inspect.getsource(ink_preprocess), {"__name__": ink_preprocess.__name__}
    if mistake:
        old, new = MISTAKES[mistake]
        assert text.count(old) == 1
        text = text.replace(old, new)
    exec(compile(text, "ink_preprocess", "exec"), scope)

    def differs(c: dict) -> bool:
        got = scope["chunk_ink_v2"](*fx.stroke_arrays(c["strokes"]))
        pairs = [(np.asarray(getattr(got, k), np.float64), np.asarray(fx.decode(v) if isinstance(v, dict) else v, np.float64)) for k, v in c["ink"].items()]
        return not all(a.shape == b.shape and np.abs(a - b).max() <= LIBM for a, b in pairs)

    assert any(map(differs, RASTER["cases"])) == bool(mistake)


def test_page_features():
    strokes = [np.array(s, np.float64) for s in PAGE["strokes"]]
    assert len(strokes) >= 40
    c = feature_coordinator()
    same(fx.page_features(c, strokes), PAGE["features"])
    same(fx.canvas_cases(c.pre), PAGE["canvas_cases"])
    assert {tuple(x["canvas"]) for x in PAGE["canvas_cases"]} == {tuple(x) for x in c.pre["canvases"]}


def test_documented_dtype_steps_reproduce_the_page_features():
    """Steps 2 to 14 of the comment in `export_ipad_fixtures`, written out with explicit types: FP64 before `pts`, FP32 after it."""
    d, f = np.float64, np.float32
    want = {k: fx.decode(v) if isinstance(v, dict) else v for k, v in PAGE["features"].items()}

    def resample(p):
        s = [d(0)]
        for a, b in zip(p, p[1:]):
            s.append(s[-1] + d(math.hypot(b[0] - a[0], b[1] - a[1])))
        if s[-1] <= 0:
            return [p[0]] * 64
        out = []
        for k in range(64):
            t = s[-1] if k == 63 else k * (s[-1] / 63)
            j = max(i for i in range(len(s)) if s[i] <= t)
            out.append(p[j] if j == len(s) - 1 or s[j] == t else [(p[j + 1][a] - p[j][a]) / (s[j + 1] - s[j]) * (t - s[j]) + p[j][a] for a in (0, 1)])
        return out

    pts = np.array([resample(s) for s in PAGE["strokes"]], d).astype(f)
    assert np.array_equal(pts, want["pts"])
    side = np.sort((pts.max(1) - pts.min(1)).max(1))
    median = lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / f(2)  # noqa: E731
    unit = max(median(side[side > f(0.15) * median(side)]), f(1e-3))
    assert unit.dtype == f and float(unit) == want["page_scale"]
    pts = pts / unit
    ink = pts - pts.min((0, 1))
    assert ink.dtype == f and np.array_equal(ink, want["ink"])

    at = [63.0 if k == 23 else k * (63 / 23) for k in range(24)]
    lo_i = [min(int(a), 62) for a in at]
    w = np.array([a - i for a, i in zip(at, lo_i)], d).astype(f)[None, :, None]
    p = pts[:, lo_i] * (f(1) - w) + pts[:, [i + 1 for i in lo_i]] * w
    lo, hi = p.min(1), p.max(1)
    ctr, size, big = (lo + hi) / f(2), hi - lo, np.maximum((hi - lo).max(1), f(0.05))[:, None]
    assert np.array_equal(np.concatenate([lo, hi], 1), want["box"])
    local = (p - ctr[:, None]) / big[:, None]
    step = np.concatenate([np.zeros_like(local[:, :1]), local[:, 1:] - local[:, :-1]], 1)
    length = np.array([sum((np.hypot(*v) for v in q[1:] - q[:-1]), f(0)) for q in p], f)[:, None]
    geom = np.concatenate([(ctr - lo.min(0)) / f(20), np.log1p(size), np.log1p(length), np.log1p(size.max(1, keepdims=True) / f(0.05)),
                           (p[:, -1] - p[:, 0]) / big], 1)
    for name, got in (("shape", np.concatenate([local, step], 2)), ("geom", geom)):
        assert got.dtype == f and np.abs(got - want[name]).max() <= 1e-6

    links, n = set(), len(p)
    for i in range(n):
        gap = [np.maximum(f(0), np.maximum(lo[i, a] - hi[:, a], lo[:, a] - hi[i, a])) for a in (0, 1)]
        dist = np.hypot(*gap) + f(0.05) * np.hypot(*(ctr[i] - ctr).T)
        near = [j for j in np.argsort(dist, kind="stable") if j != i][:12]
        links |= {(min(i, j), max(i, j)) for j in [*near, *(j for j in range(i + 1, min(i + 4, n)))]}
    assert sorted(links) == [tuple(x) for x in want["links"].tolist()]

    extent = ink.max((0, 1)) + f(2)
    fits = [min(f(cw) / extent[0], f(ch) / extent[1], f(10)) for ch, cw in BimodalConfig().canvases]
    k, (h, w) = max(fits), BimodalConfig().canvases[fits.index(max(fits))]
    assert k.dtype == f and [h, w] == want["canvas"] and float(k) == want["px_per_unit_used"]
    img = np.zeros((h, w), f)
    t = (np.arange(8, dtype=f) / f(8))[:, None]
    q = (ink[:, :-1, None] * (f(1) - t) + ink[:, 1:, None] * t + f(1)) * k
    x, y = (np.clip(q[..., a].ravel(), f(0), f(m - 1.001)) for a, m in ((0, w), (1, h)))
    x0, y0 = np.floor(x), np.floor(y)
    for dx, dy, v in ((0, 0, (1 - (x - x0)) * (1 - (y - y0))), (1, 0, (x - x0) * (1 - (y - y0))),
                      (0, 1, (1 - (x - x0)) * (y - y0)), (1, 1, (x - x0) * (y - y0))):
        np.add.at(img, (y0.astype(int) + dy, x0.astype(int) + dx), v)
    img, blur = np.pad(np.minimum(img, f(1)), 1), (f(0.25), f(0.5), f(0.25))
    out = sum((blur[a] * blur[b] * f(1.8) * img[a:a + h, b:b + w] for a in range(3) for b in range(3)), np.zeros((h, w), f))
    assert np.abs(np.minimum(out, f(1)) - want["image"][0, 0]).max() <= 1e-6
    points = (ink[:, [0, 9, 18, 27, 36, 45, 54, 63]] + f(1)) * k / np.array([w, h], f) * f(2) - f(1)
    assert points.dtype == f and np.abs(points - want["points"]).max() <= 1e-6


# --------------------------------------------------------------------------- Decisions


@pytest.mark.parametrize("e", **by_id)
def test_expression_decisions(e):
    src, lm, beam = EXPRESSIONS["source"], e["lm"], e["beam"]
    rule = rule_for(src["checkpoint_sha256"], src["lm_checkpoint_sha256"])
    scores, winner = app_rerank(e["l2r_token_logps"], e["r2l_token_logps"], lm["l2r"], lm["r2l"], rule)
    assert rule and scores == pytest.approx(e["app_rerank"]["scores"], abs=1e-9) and winner == e["app_rerank"]["winner"]
    assert all(ids[-1] == 3 and ids[:-1] == body and min(body) > 4 for ids, body in zip(beam["ids"], lm["bodies"], strict=True)) and e["greedy_ids"][-1] == 3
    assert [len(x) for x in e["l2r_token_logps"]] == [len(x) for x in e["r2l_token_logps"]] == [len(x) for x in beam["ids"]]
    base = [base_score(a, b) for a, b in zip(e["l2r_token_logps"], e["r2l_token_logps"])]
    assert base == pytest.approx(beam["scores"], abs=5e-5) and beam["scores"] == sorted(beam["scores"], reverse=True)
    assert len(beam["scores"]) == beam["beam_size"] == 5
    assert e["greedy_first_step_top5"]["ids"][0] == e["greedy_ids"][0] and e["final_latex"] == e["latex"]


def test_page_decisions():
    o = {k: fx.decode(v) if isinstance(v, dict) else v for k, v in PAGE["outputs"].items()}
    links, n, limit = fx.decode(PAGE["features"]["links"]), len(PAGE["strokes"]), PAGE["meta"]["thresholds"]
    assert np.abs(1 / (1 + np.exp(-o["link_logits"])) - o["link_probs"]).max() <= LIBM
    raw = average_linkage(n, links, o["link_probs"], limit["link"])
    assert np.array_equal(raw, o["linkage_groups"]) and np.array_equal(fx.numbered(raw)[0], o["groups"])
    assert np.array_equal(smooth_classes(raw, fx.log_softmax(o["class_logits"])), o["classes"])
    assert np.array_equal(ordered_pairs(o["groups"].max() + 1), o["pairs"])
    p, r = np.nonzero(o["relation_logits"] > math.log(limit["relation"] / (1 - limit["relation"])))
    assert sorted([*o["pairs"][a].tolist(), int(b)] for a, b in zip(p, r)) == o["relations"]
    objects, names = PAGE["meta"]["objects"], PAGE["meta"]["classes"]
    kinds = [x["kind"] for x in objects]
    assert kinds == [fx.KINDS[names[o["classes"][x["strokes"][0]]]] for x in objects] and set(kinds) == {"equation", "box", "arrow", "text"}
    assert [x["strokes"] for x in objects] == [np.flatnonzero(o["groups"] == g).tolist() for g in range(len(kinds))]


def test_linkage_cases():
    same(fx.linkage_cases(), LINKAGE)
    assert len({c["id"] for c in LINKAGE["cases"]}) == len(LINKAGE["cases"])
    ties = [c for c in LINKAGE["cases"] if "ties" in c["id"]]
    assert len(ties) >= 10 and all(fx.order_matters(c["n"], fx.decode(c["links"]), fx.decode(c["prob"]), c["threshold"]) for c in ties)


# --------------------------------------------------------------------------- Beam search


class SmallDecoder:
    """`OnnxRecognizerV3` as `beam_search` and `token_logps` use it, around a random PyTorch decoder."""

    def __init__(self, seed: int):
        from v3.export_onnx_v3 import DecoderStepExport
        from v3.model_v3 import InkTeXV3Model, get_v3_config

        torch.manual_seed(seed)
        cfg = get_v3_config("inktex_v3_tiny", vocab_size=24, decoder_layers=2, d_model=48, decoder_heads=4, vision_fpn_dim=16)
        self.model = InkTeXV3Model(cfg).eval()
        self.dec, self.cfg = self.model.decoder, cfg.to_dict()
        self.dec.output = torch.nn.Linear(48, 24)  # with a bias, so that beams end after a few tokens
        with torch.no_grad():
            self.dec.output.weight.normal_(std=0.25)
            self.dec.output.bias[cfg.eos_id] = 3.5
        self.memory, self.mask = torch.randn(1, 7, 48), torch.tensor([[False] * 5 + [True] * 2])
        self.graph = DecoderStepExport(self.model)
        self.cross = [list(x) for x in zip(*(layer.project_memory(self.memory) for layer in self.dec.layers))]

    def empty_cache(self, rows: int) -> dict[str, np.ndarray]:
        return {k: np.zeros((rows, 4, 0, 12), np.float32) for k in ("k0", "k1", "v0", "v1")}

    @torch.inference_mode()
    def step(self, ids, position, cache, encoded):
        past = [torch.from_numpy(cache[k]) for k in ("k0", "k1", "v0", "v1")]
        logits, *new = self.graph(torch.from_numpy(np.asarray(ids)), torch.tensor([position]), past[:2], past[2:], *self.cross, self.mask)
        return logits.numpy(), {k: v.numpy() for k, v in zip(("k0", "k1", "v0", "v1"), new)}


def test_beam_search_matches_pytorch():
    """Random small decoders, so that beams swap places and end at different steps more often than on the three real equations."""
    compared, lengths = 0, set()
    for seed in range(9):
        rec = SmallDecoder(seed)
        dec, eos = rec.dec, rec.cfg["eos_id"]
        rows, norm, lead = fx.beam_search(rec, {})
        bodies = [r[:-1] for r in rows]
        with torch.inference_mode():
            ref = dec.decode_beam_cached(rec.memory, rec.mask, beam_size=5, length_penalty=0.6)
            kv, bias = dec._prepare_memory(rec.memory, rec.mask)
            logps = {d: dec.score_sequences_cached(bodies, [0] * 5, kv, bias, direction=d)[0] for d in ("l2r", "r2l")}
        for d, want in logps.items():
            assert all(np.abs(np.subtract(a, b)).max() < 1e-4 for a, b in zip(fx.token_logps(rec, {}, bodies, d), want, strict=True))
        order = fx.top(norm, 5)
        if min(lead, -np.diff(norm[order]).max()) > 1e-4:
            assert [rows[i] for i in order] == [fx.trim(r, eos) for r in ref["beam_tokens"][0]] and np.abs(norm[order] - ref["beam_scores"][0]).max() < 1e-4
            compared, lengths = compared + 1, lengths | set(map(len, rows))
    assert compared >= 8 and len(lengths) >= 4, (compared, lengths)


# --------------------------------------------------------------------------- Models


@pytest.mark.skipif(not (fx.RECOGNISER / "manifest.json").is_file(), reason="needs the v4-Mini ONNX bundle")
def test_recogniser_outputs():
    rec = fx.OnnxRecognizerV3(fx.RECOGNISER)
    assert fx.recogniser_source(rec) == EXPRESSIONS["source"]
    for spec, e in zip(fx.EXPRESSIONS, EXPRESSIONS["expressions"], strict=True):
        xy, times = fx.stroke_arrays(e["strokes"])
        new, margin = fx.expression(rec, spec, {"latex": e["latex"], "strokes": xy, "times": times})
        assert min(margin.values()) >= fx.MIN_LEAD
        for k in ("greedy_ids", "final_latex"):
            assert new[k] == e[k]
        assert new["beam"]["ids"] == e["beam"]["ids"] and new["app_rerank"]["winner"] == e["app_rerank"]["winner"]
        for a, b in ((new["l2r_token_logps"], e["l2r_token_logps"]), (new["r2l_token_logps"], e["r2l_token_logps"]),
                     ([new["beam"]["scores"]], [e["beam"]["scores"]]),
                     *((list(new["lm"][d].values()), list(e["lm"][d].values())) for d in ("l2r", "r2l"))):
            assert all(np.abs(np.subtract(x, y)).max() < 1e-3 for x, y in zip(a, b, strict=True))


@pytest.mark.skipif(not (fx.COORDINATOR / "coordinator_manifest.json").is_file(), reason="needs the coordinator ONNX bundle")
def test_coordinator_outputs():
    c = OnnxCoordinator(fx.COORDINATOR)
    assert json.loads(json.dumps(feature_coordinator().pre)) == c.pre
    assert {g: m["sha256"] for g, m in c.manifest["files"]["fp32"].items()} == PAGE["source"]["graphs_sha256"]
    new, margin = fx.page_outputs(c, [np.array(s, np.float64) for s in PAGE["strokes"]])
    assert min(margin.values()) >= fx.MIN_LEAD and new["relations"] == PAGE["outputs"]["relations"]
    for k, v in PAGE["outputs"].items():
        if k != "relations":
            assert np.abs(fx.decode(new[k]) - fx.decode(v)).max() <= (5e-4 if v["dtype"] == "f32" else 0), k
