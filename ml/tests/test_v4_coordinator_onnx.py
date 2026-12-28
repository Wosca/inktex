"""CPU tests for the three-graph ONNX export of the page coordinator, on a small randomly initialised model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.export_coreml_v3 import add_to_bundle  # noqa: E402
from v3.export_onnx_v3 import FP16_HEADROOM, FP16_MAX, fp16_problems  # noqa: E402
from v4.coordinator import eval_diagrams, eval_end_to_end  # noqa: E402
from v4.coordinator import export_onnx_coordinator as ex  # noqa: E402
from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator, draw  # noqa: E402
from v4.coordinator.pages import N_INK, collate, featurize, resample  # noqa: E402

CANVASES = ((160, 160), (192, 128), (128, 192), (224, 96), (96, 224))
PAGES = ex.drawn_pages(12)
ATOL = {"fp32": 2e-4, "fp16": 0.1}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Sizes differ from the release model, and the heads are scaled up so that decisions do not hang on rounding."""
    root = tmp_path_factory.mktemp("export_coordinator")
    torch.manual_seed(5)
    cfg = BimodalConfig(d=64, layers=2, heads=4, vision_dim=32, backbone="convnext_atto", canvases=CANVASES, px_per_unit=3.0, relations="many")
    model = BimodalCoordinator(cfg, pretrained=False).eval()
    with torch.no_grad():
        for head in (model.cls_head, model.link_head, model.rel_head):
            head[-1].weight.mul_(30.0)
        # centre the links and relations around their thresholds, so that both outcomes occur
        pts = np.stack([resample(s, N_INK) for s in PAGES[4]["strokes"]]).astype(np.float32)
        x = featurize({"pts": pts, "meta": np.zeros((300, 4), np.int32)})
        model.no_vision.normal_(std=0.5)
        out = ex.torch_network(model, x, True)
        model.link_head[-1].bias.sub_(float(np.median(out["link_logits"])))
        at = np.arange(300) // 6
        rel = ex.torch_relation_logits(model, {**x, **out}, at, ex.ordered_pairs(50))
        model.rel_head[-1].bias.sub_(torch.from_numpy(np.percentile(rel, 90, axis=0)).float())
    ckpt = root / "coordinator.pt"
    torch.save({"format": "inktex-page-coordinator-v2", "config": cfg.to_dict(), "threshold": 0.5, "rel_threshold": 0.8,
                "model_state_dict": model.state_dict()}, ckpt)
    out = root / "bundle"
    ex.export_bundle(model, out, fp16=True, int8=True, source={"checkpoint": {"file": ckpt.name, "sha256": ex._sha256(ckpt)}})
    return model, out, ckpt


@pytest.fixture(scope="module", params=["fp32", "fp16"])
def runner(request, exported):
    return request.param, ex.OnnxCoordinator(exported[1], request.param)


@pytest.mark.parametrize("size", CANVASES)
def test_vision_and_sampling_match_look_on_every_canvas(exported, runner, size):
    model, _, _ = exported
    precision, c = runner
    image = torch.rand(1, 1, *size, generator=torch.Generator().manual_seed(size[0]))
    maps = c.run("vision", {"image": image.numpy()})
    with torch.no_grad():
        ref = [lat(m) for lat, m in zip(model.lateral, model.backbone(((image - 0.1) / 0.25).expand(-1, 3, -1, -1)))]
    for i, r in enumerate(ref):
        got = maps[f"map_{i}"]
        assert got.dtype == np.float32 and got.shape == (1, model.cfg.vision_dim, size[0] // (8 << i), size[1] // (8 << i))
        assert np.abs(got - r.numpy()).max() < ATOL[precision]


def test_drawn_pages_cover_every_canvas_and_features_match_the_model(exported):
    model, out, _ = exported
    c, seen = ex.OnnxCoordinator(out), set()
    for page in PAGES:
        x = c.features(page["strokes"])
        ink = torch.from_numpy(x["ink"])[None]
        img, k = draw(ink, torch.ones(ink.shape[:2], dtype=torch.bool), CANVASES, 3.0)
        at = torch.linspace(0, N_INK - 1, 8).round().long()
        g = (ink[:, :, at] + 1.0) * k[:, None, None, None] / ink.new_tensor([img.shape[2], img.shape[1]]) * 2 - 1  # as in `look`
        assert np.array_equal(x["image"][0, 0], img[0].numpy()) and x["points"].dtype == np.float32
        assert np.abs(x["points"] - g.numpy()).max() < 1e-6
        seen.add(tuple(img.shape[1:]))
    assert seen == set(CANVASES)


@pytest.mark.parametrize("vision", [True, False])
def test_segment_and_relate_match_the_evaluation_code(exported, vision):
    """One stroke (no links), two strokes, hundreds of strokes, groups of one stroke and of many."""
    _, out, ckpt = exported
    ref, c = eval_end_to_end.Coordinator(ckpt, torch.device("cpu")), ex.OnnxCoordinator(out)
    links = c.network(c.features(PAGES[4]["strokes"]), vision)["link_logits"]
    ref.threshold = c.thresholds["link"] = float(ex.sigmoid(np.percentile(links, 70)))  # some links must hold in both modes
    relations, sizes = 0, set()
    for page in PAGES:
        groups, classes = c.segment(page["strokes"], vision)
        g, cls, _ = ref.segment(page["strokes"], vision)
        assert np.array_equal(groups, g) and np.array_equal(classes, cls), page["id"]
        pts = np.stack([resample(s, N_INK) for s in page["strokes"]]).astype(np.float32)
        want = eval_diagrams.predict(ref, {"pts": pts, "meta": np.zeros((len(pts), 4), np.int32)}, vision)
        assert np.array_equal(want["group"], g) and c.relate(groups) == want["relate"](g)
        own = np.arange(len(pts))[::-1] + 7  # any grouping and any ids will do: here every stroke alone
        if len(own) < 50:
            assert c.relate(own) == want["relate"](own)
        relations += len(c.relate(groups))
        sizes |= set(np.unique(groups, return_counts=True)[1].tolist())
    assert relations > 20 and 1 in sizes and max(sizes) > 2


def test_logits_match_within_tight_limits(exported, runner):
    model, _, _ = exported
    precision, c = runner
    for page in PAGES:
        x = c.features(page["strokes"])
        for vision in (True, False):
            ref, got = ex.torch_network(model, x, vision), c.network(x, vision)
            assert got["class_logits"].shape == (len(page["strokes"]), 8) and got["link_logits"].shape == (len(x["links"]),)
            for k in ref:
                assert got[k].dtype == np.float32 and (not ref[k].size or np.abs(got[k] - ref[k]).max() < ATOL[precision]), (page["id"], k)
            at = np.unique(np.arange(len(x["box"])) // 3, return_inverse=True)[1].astype(np.int64)
            pairs = ex.ordered_pairs(int(at.max()) + 1)
            logits = c.relation_logits({**x, **ref}, at, pairs)
            assert logits.shape == (len(pairs), 8)
            if len(pairs) and not ex.has_tied_shafts(x["ink"], at):
                assert np.abs(logits - ex.torch_relation_logits(model, {**x, **ref}, at, pairs)).max() < 1e-3  # FP32 in every precision


@pytest.mark.parametrize("precision", ["fp32", "fp16", "int8"])
def test_empty_links_and_pairs(exported, precision):
    model, out, _ = exported
    c = ex.OnnxCoordinator(out, precision)
    for page in (PAGES[1], PAGES[2]):  # one stroke, and forty of which no links are asked
        x = {**c.features(page["strokes"]), "links": np.zeros((0, 2), np.int64)}
        got = c.network(x)
        ref = ex.torch_network(model, x, True)
        assert got["link_logits"].shape == (0,) and np.abs(got["class_logits"] - ref["class_logits"]).max() < ATOL.get(precision, 2.0)
        s = len(x["box"])
        assert c.relation_logits({**x, **got}, np.zeros(s, np.int64), np.zeros((0, 2), np.int64)).shape == (0, 8)
    assert [len(v) for v in c.segment([])] == [0, 0] and c.relate([]) == set()


def test_maps_are_ignored_without_vision(exported, runner):
    _, c = runner
    x = c.features(PAGES[0]["strokes"])
    feed = {"points": x["points"], "links": x["links"], "use_vision": np.array([False]), **{k: x[k][None] for k in ("shape", "geom", "box")}}
    rng = np.random.default_rng(0)
    noise = {k: rng.normal(size=(1, v.shape[1], 9, 5)).astype(np.float32) for k, v in c.no_maps.items()}
    a, b = c.run("strokes", {**feed, **c.no_maps}), c.run("strokes", {**feed, **noise})
    seen = c.run("strokes", {**feed, **noise, "use_vision": np.array([True])})
    assert all(np.array_equal(a[k], b[k]) for k in a) and np.abs(seen["states"] - a["states"]).max() > 0.01


def test_vision_graph_is_static_once_the_canvas_is_fixed(exported):
    """What a compiler with fixed shapes (Core ML) needs: no size arithmetic in the graph, and known output sizes."""
    import onnx

    _, out, _ = exported
    for name in ("coordinator_vision.onnx", "coordinator_vision_fp16.onnx"):
        ops = {n.op_type for n in onnx.load(str(out / name)).graph.node}
        assert ops <= {"Conv", "LayerNormalization", "Transpose", "Erf", "Add", "Sub", "Mul", "Div", "Concat", "Cast"}, ops
        opts = ort.SessionOptions()
        for dim, n in (("height", 192), ("width", 128)):
            opts.add_free_dimension_override_by_name(dim, n)
        sess = ort.InferenceSession(str(out / name), opts, providers=["CPUExecutionProvider"])
        assert sess.get_inputs()[0].shape == [1, 1, 192, 128]
        assert [v.shape for v in sess.run(None, {"image": np.zeros((1, 1, 192, 128), np.float32)})] == [(1, 32, 24, 16), (1, 32, 12, 8), (1, 32, 6, 4)]


def test_fp16_keeps_geometry_and_heads_in_fp32(exported):
    import onnx

    _, out, _ = exported
    half, seen = onnx.TensorProto.FLOAT16, 0
    for graph in ex.GRAPHS:
        model = onnx.load(str(out / f"coordinator_{graph}_fp16.onnx"))
        onnx.checker.check_model(model)
        assert model.ir_version <= 10 and [(o.domain, o.version) for o in model.opset_import if o.domain == ""] == [("", 18)]
        source = {o: n for n in model.graph.node for o in n.output}
        for n in model.graph.node:
            if n.op_type in ("GridSample", "ScatterElements", "ReduceL2", "Sign", "Log"):  # geometry: never fed by a value rounded to FP16
                assert not any(source[i].op_type == "Cast" and source[i].attribute[0].i == half for i in n.input if i in source), (graph, n.op_type)
                seen += 1
        weights = [onnx.numpy_helper.to_array(i) for i in model.graph.initializer]
        assert all(np.isfinite(w).all() for w in weights) and not any(np.abs(w).max() >= 1e4 for w in weights if w.dtype == np.float16 and w.size)
    assert seen > 30
    size = {p: {g: (out / f"coordinator_{g}{'_fp16' if p == 'fp16' else ''}.onnx").stat().st_size for g in ex.GRAPHS} for p in ("fp32", "fp16")}
    assert size["fp16"]["vision"] < 0.55 * size["fp32"]["vision"] and size["fp16"]["strokes"] < 0.85 * size["fp32"]["strokes"]


def test_writing_order_beyond_fp16_integers(exported):
    """Stroke numbers above 2048 are not exact in FP16: neighbours must still count as neighbours."""
    model, out, _ = exported
    n = 2300
    rng = np.random.default_rng(3)
    lo = rng.uniform(0, 300, (n, 2)).astype(np.float32)
    x = {"shape": rng.normal(0, 0.3, (n, 24, 4)).astype(np.float32), "geom": rng.normal(0, 1, (n, 8)).astype(np.float32),
         "box": np.concatenate([lo, lo + 1], 1), "links": np.stack([np.arange(n - 1), np.arange(1, n)], 1), "points": np.zeros((1, n, 8, 2), np.float32)}
    rest = {"ink": np.zeros((n, N_INK, 2), np.float32), "cls": np.zeros(n, np.int64), "same": np.zeros(n - 1, np.float32)}  # for `collate` only
    ref = ex.torch_network(model, {**x, **rest}, False)
    got = ex.OnnxCoordinator(out, "fp16").network(x, False)
    assert np.abs(got["link_logits"] - ref["link_logits"]).max() < ATOL["fp16"]


@pytest.fixture(scope="module")
def wide_relations(tmp_path_factory):
    """The relation graph at the release width, and three large pages with PyTorch's logits. At the small test width lost updates hardly ever show."""
    torch.manual_seed(6)
    model = BimodalCoordinator(BimodalConfig(layers=1, backbone="convnext_atto", relations="many"), pretrained=False).eval()
    path = tmp_path_factory.mktemp("wide") / "relations.onnx"
    ex.export_graph(model, "relations", path)
    rng, t, cases = np.random.default_rng(7), np.linspace(0, 1, N_INK)[:, None], []
    for n, size in ((650, 650), (650, 50), (1200, 100)):  # few large groups make lost updates likely
        ink = np.stack([rng.uniform(0, (40, 60)) + rng.normal(0, 0.8, 2) * t + rng.normal(0, 0.5, 2) * np.sin(np.pi * t) for _ in range(n)]).astype(np.float32)
        page = {"states": rng.normal(1, 1, (n, model.cfg.d)).astype(np.float32), "box": np.concatenate([ink.min(1), ink.max(1)], 1), "ink": ink}
        at = np.arange(n) // size
        pairs = ex.ordered_pairs(int(at.max()) + 1) if size < n else np.zeros((1, 2), np.int64)
        assert not ex.has_tied_shafts(ink, at)
        cases.append(({**page, "groups": at, "pairs": pairs}, ex.torch_relation_logits(model, page, at, pairs)))
    return path, cases


@pytest.mark.parametrize("threads", [0, 2, 4])
def test_relations_of_large_pages_are_right_on_every_run(wide_relations, threads):
    """Sums over the strokes of a group must not depend on how onnxruntime splits the work."""
    path, cases = wide_relations
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    for feed, ref in cases:
        assert max(np.abs(sess.run(None, feed)[0] - ref).max() for _ in range(40)) < 1e-4


def test_no_graph_sums_with_scatternd(exported, tmp_path, monkeypatch):
    """onnxruntime runs ScatterND(add) in parallel without locks, so a run may pass by luck: the operator itself is refused."""
    import contextlib

    import onnx

    model, out, _ = exported
    nodes = {p.name: onnx.load(str(p)).graph.node for p in out.glob("*.onnx")}
    assert len(nodes) == 9 and not any(n.op_type == "ScatterND" for g in nodes.values() for n in g)
    sums = [n for n in nodes["coordinator_relations.onnx"] if n.op_type == "ScatterElements" and any(a.s == b"add" for a in n.attribute)]
    assert len(sums) == 3  # strokes per group, states per group, ink around the ends
    monkeypatch.setattr(ex, "ScatterSums", contextlib.nullcontext)
    with pytest.raises(ValueError, match="ScatterND"):
        ex.export_graph(model, "relations", tmp_path / "r.onnx")


def test_fp16_graphs_hold_only_values_that_fp16_hardware_can(exported):
    _, out, _ = exported
    for graph in ("vision", "strokes", "relations"):
        assert fp16_problems(out / f"coordinator_{graph}_fp16.onnx") == []
    peaks = ex.largest_fp16_value(out, [p["strokes"] for p in PAGES[:4]])
    assert set(peaks) == {"vision", "strokes"}  # the relations graph stays FP32
    assert max(peaks.values()) < FP16_MAX / FP16_HEADROOM


def test_manifest_follows_the_contract(exported):
    model, out, ckpt = exported
    m = json.loads((out / ex.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert m["format"] == "inktex-coordinator-onnx-v1" and m["thresholds"] == {"link": 0.5, "relation": 0.8}
    assert m["source"]["checkpoint"] == {"file": ckpt.name, "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest()}
    assert m["classes"][0] == "prose" and m["relations"][0] == "next_step" and len(m["classes"]) == len(m["relations"]) == 8
    p = m["preprocessing"]
    assert p["vision_point_indices"] == [0, 9, 18, 27, 36, 45, 54, 63] and p["draw_subdivisions"] == 8
    assert p["links"] == {"k_space": 12, "k_time": 3, "centre_weight": 0.05} and p["canvases"] == [list(c) for c in CANVASES]
    assert m["graphs"]["vision"]["inputs"] == [{"name": "image", "dtype": "float32", "shape": [1, 1, "height", "width"]}]
    assert [i["name"] for i in m["graphs"]["strokes"]["inputs"]] == ["map_0", "map_1", "map_2", "points", "use_vision", "shape", "geom", "box", "links"]
    assert [i["name"] for i in m["graphs"]["relations"]["inputs"]] == ["states", "box", "ink", "groups", "pairs"]
    assert set(m["files"]) == {"fp32", "fp16", "int8"}
    kinds = {"float32": "tensor(float)", "int64": "tensor(int64)", "bool": "tensor(bool)"}
    for precision, graphs in m["files"].items():
        assert set(graphs) == set(ex.GRAPHS)
        for graph, meta in graphs.items():
            blob = (out / meta["file"]).read_bytes()
            assert meta["file"] == f"coordinator_{graph}{'' if precision == 'fp32' else '_' + precision}.onnx"
            assert b"stack_trace" not in blob and b"export_onnx" not in blob  # no local paths
            assert meta["bytes"] == len(blob) and meta["sha256"] == hashlib.sha256(blob).hexdigest()
            sess = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
            for side, values in (("inputs", sess.get_inputs()), ("outputs", sess.get_outputs())):
                assert [(v.name, v.type, len(v.shape)) for v in values] == [(i["name"], kinds[i["dtype"]], len(i["shape"])) for i in m["graphs"][graph][side]]


def test_verification_and_its_limits(exported):
    model, out, _ = exported
    report = ex.verify_bundle(model, out, PAGES[:8])
    fp32 = report["onnx_cpu"]["fp32"]["vision"]
    assert fp32["pages_identical"] == 8 and fp32["relations"] == fp32["same_relation"] > 0 and set(report["onnx_cpu"]) == {"fp32", "fp16", "int8"}
    assert report["onnx_cpu"]["int8"]["vision"]["finite"] and 0 < report["largest_fp16_value"]["strokes"] < 1000
    for mode in ("vision", "stroke_only"):  # random weights leave many scores near their thresholds, so not every FP16 result can agree
        r = report["onnx_cpu"]["fp16"][mode]
        assert r["same_class"] >= 0.99 * r["strokes"] and r["same_group"] >= 0.95 * r["groups"] and r["same_relation"] >= 0.98 * r["relations"], r
    ex.check_report({**report, "onnx_cpu": {"fp32": report["onnx_cpu"]["fp32"]}})
    fp32["same_group"] -= 1
    fp32["max_abs_diff"]["states"] = float("nan")
    with pytest.raises(AssertionError, match="fp32 vision: only .* groups agree.*states nan"):
        ex.check_report(report)


def test_equally_long_strokes_are_recognised():
    line = np.linspace(0, 1, N_INK)[:, None] * [[3.0, 4.0]]
    ink = np.stack([line, line + 7, line * 0.5]).astype(np.float32)
    assert ex.has_tied_shafts(ink, np.array([0, 0, 1])) and not ex.has_tied_shafts(ink, np.array([0, 1, 1])) and not ex.has_tied_shafts(0 * ink, np.array([0, 0, 0]))


def test_command_line_and_release_zip(exported, tmp_path):
    _, _, ckpt = exported
    out = tmp_path / "cli"
    ex.main(["--checkpoint", str(ckpt), "--output", str(out), "--int8", "--verify", "--verify-drawn", "--verify-pages", "3", "--zip"])
    cli = json.loads((out / ex.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert cli["verification"]["onnx_cpu"]["fp32"]["vision"]["pages_identical"] == 3 and set(cli["files"]) == {"fp32", "int8"}
    stem = "inktex-coordinator-v2-onnx-int8"
    with zipfile.ZipFile(out / f"{stem}.zip") as z:
        assert sorted(z.namelist()) == sorted(f"{stem}/{n}" for n in (ex.MANIFEST_NAME, *(f"coordinator_{g}_int8.onnx" for g in ex.GRAPHS)))
        z.extractall(tmp_path)
    assert set(json.loads((tmp_path / stem / ex.MANIFEST_NAME).read_text(encoding="utf-8"))["files"]) == {"int8"}
    package = tmp_path / "p.mlpackage"
    package.mkdir()
    (package / "Manifest.json").write_text("{}", encoding="utf-8")
    added = add_to_bundle(out, ex.MANIFEST_NAME, "vision", package, {})
    with zipfile.ZipFile(ex.make_zip(out, "int8")) as z:
        assert f"{stem}/{added.name}" in z.namelist() and len(z.namelist()) == 5
        assert set(json.loads(z.read(f"{stem}/{ex.MANIFEST_NAME}"))["files"]) == {"int8", "coreml"}
    a, b = ex.OnnxCoordinator(tmp_path / stem, "int8"), ex.OnnxCoordinator(out, "int8")
    assert np.array_equal(a.segment(PAGES[0]["strokes"])[0], b.segment(PAGES[0]["strokes"])[0])


def test_old_checkpoints_are_refused(tmp_path):
    model = BimodalCoordinator(BimodalConfig(d=64, layers=1, heads=4, backbone="convnext_atto"), pretrained=False)
    with pytest.raises(ValueError, match="many"):
        ex.export_bundle(model, tmp_path)


def test_collate_is_not_needed_for_one_page(exported):
    """The graphs take one page without padding: the same values as a padded batch gives."""
    model, _, _ = exported
    c = ex.OnnxCoordinator(exported[1])
    xs = [c.features(PAGES[i]["strokes"]) for i in (0, 2)]
    with torch.no_grad():
        cls, _, _ = model(collate(xs), False)
    assert np.abs(cls[0, :len(xs[0]["box"])].numpy() - c.network(xs[0], False)["class_logits"]).max() < ATOL["fp32"]
