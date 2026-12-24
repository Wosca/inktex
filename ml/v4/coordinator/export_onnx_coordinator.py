"""ONNX export of the bimodal page coordinator (`relations="many"` checkpoints), one page at a time.

  coordinator_vision.onnx     drawn page -> three feature maps
  coordinator_strokes.onnx    feature maps + stroke features + candidate links -> class and link logits, stroke states
  coordinator_relations.onnx  stroke states + groups + ordered group pairs -> relation logits

Between the graphs the host draws the page, merges the links into groups (`average_linkage`) and numbers the groups by first stroke.
Without vision only the last two graphs run: the maps may then be 1x1 zeros and `use_vision` is false.

Every input and output is FP32, INT64 or BOOL in every precision. The FP16 graphs keep all geometry (pair features, sampling) and the two
stroke heads in FP32. The small relation graph (arrow ends, 1e9 fillers) is the same FP32 file in every precision, and INT8 leaves
convolutions, so the whole vision graph, in FP32. onnxruntime's x64 CPU provider runs most FP16 operators in FP32, so its parity check
proves the graph and the rounded weights, not a native FP16 device. `largest_fp16_value` shows how far those are from overflow.

  python -m v4.coordinator.export_onnx_coordinator --checkpoint final_ema.pt --output bundle --fp16 --int8 --verify --zip

Inference needs only this class, onnxruntime and `coordinator_manifest.json`:
  c = OnnxCoordinator("bundle", "fp16"); groups, classes = c.segment(strokes); relations = c.relate(groups)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence
import zipfile

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.export_onnx_v3 import _export, convert_fp16, convert_int8  # noqa: E402
from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator, draw, pair_features  # noqa: E402
from v4.coordinator.eval_diagrams import numbered  # noqa: E402
from v4.coordinator.eval_end_to_end import PHASE6, ROOT, Coordinator, ValBank, composed_pages, real_pages  # noqa: E402
from v4.coordinator.grouping import average_linkage, smooth_classes  # noqa: E402
from v4.coordinator.pagegen import RELATIONS  # noqa: E402
from v4.coordinator.pages import N_GEOM, N_INK, N_POINTS, candidate_links, collate, featurize, resample  # noqa: E402
from v4.coordinator.schema import CLASSES  # noqa: E402

MANIFEST_FORMAT = "inktex-coordinator-onnx-v1"
MANIFEST_NAME = "coordinator_manifest.json"
ZIP_STEM = "inktex-coordinator-v2-onnx"
GRAPHS = ("vision", "strokes", "relations")
REAL_SETS = ("iamondo/val.npz", "diagrams/fa_val.npz", "diagrams/fc_val.npz", "didi/didi_val.npz")
DIFFS = ("class_logits", "link_logits", "states", "relation_logits")
# Largest allowed difference of any logit or state, and the smallest allowed share of identical results. Rounding to FP16 can flip a score that
# lies on its threshold, so a few pages in a hundred may differ there.
LIMITS = {"fp32": {"diff": 5e-4, "pages": 1.0, "items": 1.0}, "fp16": {"diff": 0.05, "pages": 0.95, "items": 0.995}}


# --------------------------------------------------------------------------- Graphs


def io_spec(cfg: BimodalConfig) -> dict[str, dict[str, list[tuple[str, str, tuple]]]]:
    """(name, dtype, shape) of every input and output. A string is a dynamic size."""
    v, d = cfg.vision_dim, cfg.d
    maps = lambda h, w: [(f"map_{i}", "float32", (1, v, h(i), w(i))) for i in range(3)]  # noqa: E731
    return {
        "vision": {"inputs": [("image", "float32", (1, 1, "height", "width"))],
                   "outputs": maps(lambda i: f"height/{8 << i}", lambda i: f"width/{8 << i}")},
        "strokes": {"inputs": [*maps(lambda i: f"map_{i}_height", lambda i: f"map_{i}_width"), ("points", "float32", (1, "S", cfg.vision_points, 2)),
                               ("use_vision", "bool", (1,)), ("shape", "float32", (1, "S", N_POINTS, 4)), ("geom", "float32", (1, "S", N_GEOM)),
                               ("box", "float32", (1, "S", 4)), ("links", "int64", ("E", 2))],
                    "outputs": [("class_logits", "float32", (1, "S", cfg.n_classes)), ("link_logits", "float32", ("E",)), ("states", "float32", (1, "S", d))]},
        "relations": {"inputs": [("states", "float32", ("S", d)), ("box", "float32", ("S", 4)), ("ink", "float32", ("S", N_INK, 2)),
                                 ("groups", "int64", ("S",)), ("pairs", "int64", ("R", 2))],
                      "outputs": [("relation_logits", "float32", ("R", len(RELATIONS)))]},
    }


class VisionExport(nn.Module):
    """Normalisation, backbone and lateral layers. Convolutions, norms and transposes only: nothing reads a tensor's shape, so fixing
    `height` and `width` makes every size static."""

    def __init__(self, model: BimodalCoordinator) -> None:
        super().__init__()
        self.backbone, self.lateral = model.backbone, model.lateral

    def forward(self, image: Tensor) -> tuple[Tensor, ...]:
        x = (image - 0.1) / 0.25
        return tuple(lat(m) for lat, m in zip(self.lateral, self.backbone(torch.cat([x, x, x], 1))))


class StrokesExport(nn.Module):
    """`BimodalCoordinator.forward` for one page without padding, from the finished feature maps onwards.

    A blank last link keeps the link tensors non-empty on pages without links: onnxruntime gives reductions over nothing a wrong shape."""

    def __init__(self, model: BimodalCoordinator) -> None:
        super().__init__()
        self.model = model

    def forward(self, map_0, map_1, map_2, points, use_vision, shape, geom, box, links) -> tuple[Tensor, Tensor, Tensor]:
        m = self.model
        seen = torch.cat([F.grid_sample(x, points, mode="bilinear", padding_mode="border", align_corners=False) for x in (map_0, map_1, map_2)], 1)
        seen = m.point_mlp(seen.permute(0, 2, 3, 1))
        seen = m.vision_out(torch.cat([seen.amax(2), seen.mean(2)], -1))
        h = m.conv(shape[0].transpose(1, 2))
        x = m.embed(torch.cat([h.amax(-1), h.mean(-1), geom[0]], -1))[None] + torch.where(use_vision, seen, m.no_vision)
        order = torch.arange(x.shape[1], dtype=box.dtype)[None]
        bias = m.pair_bias(pair_features(box[:, :, None], box[:, None], order[:, :, None], order[:, None])).permute(0, 3, 1, 2)
        for blk in m.blocks:
            x = blk(x, bias)
        x = m.norm(x)
        i, j = torch.cat([links, links.new_zeros(1, 2)]).unbind(1)
        s, b, o = x[0], box[0], order[0]
        link = m.link_head(torch.cat([s[i] * s[j], (s[i] - s[j]).abs(), pair_features(b[i], b[j], o[i], o[j])], -1)).squeeze(-1)
        return m.cls_head(x), link[:-1], x


class ScatterSums(TorchFunctionMode):
    """Turns `index_add_` into `scatter_add_`. The exporter writes the first as ScatterND(add), which onnxruntime's CPU provider runs in parallel
    without locks: strokes of the same group overwrite each other's sums (seen from 550 strokes on). ScatterElements(add) has no such race."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not Tensor.index_add_:
            return func(*args, **(kwargs or {}))
        out, dim, index, src = args
        if dim != 0 or kwargs:
            raise NotImplementedError("index_add_ along other axes or with alpha")
        return out.scatter_add_(0, index.reshape(-1, *[1] * (src.ndim - 1)).expand_as(src), src)


class RelationsExport(nn.Module):
    """`BimodalCoordinator.relate` with room for as many groups as strokes: the unused rows are never read, and no size depends on data.

    A blank last stroke, alone in its group and paired with itself, keeps the pair tensors non-empty as in `StrokesExport`."""

    def __init__(self, model: BimodalCoordinator) -> None:
        super().__init__()
        self.model = model

    def forward(self, states, box, ink, groups, pairs) -> Tensor:
        s = states.shape[0]
        states, ink = torch.cat([states, states.new_zeros(1, states.shape[1])]), torch.cat([ink, ink.new_zeros(1, *ink.shape[1:])])
        box = torch.cat([box, box.new_tensor([[0.0, 0.0, 1.0, 1.0]])])
        groups, pairs = torch.cat([groups, groups.new_full((1,), s)]), torch.cat([pairs, pairs.new_full((1, 2), s)])
        with ScatterSums():
            return self.model.relate(states, box, groups, s + 1, pairs, ink)[:-1]


def example_inputs(cfg: BimodalConfig) -> dict[str, tuple]:
    """Trace shapes. All dynamic sizes differ from each other and from 1."""
    s, side, rng = 5, (96, 160), torch.Generator().manual_seed(0)
    rand = lambda *n: torch.rand(*n, generator=rng)  # noqa: E731
    lo = 10 * rand(s, 2)
    box, groups = torch.cat([lo, lo + rand(s, 2)], 1), torch.tensor([0, 1, 1, 2, 0])
    links = torch.tensor([(i, j) for i in range(s) for j in range(i + 1, s)][:7])
    pairs = torch.tensor([(a, b) for a in range(3) for b in range(3) if a != b])
    maps = [rand(1, cfg.vision_dim, side[0] >> k, side[1] >> k) for k in (3, 4, 5)]
    return {"vision": (rand(1, 1, *side),),
            "strokes": (*maps, 2 * rand(1, s, cfg.vision_points, 2) - 1, torch.tensor([True]), rand(1, s, N_POINTS, 4), rand(1, s, N_GEOM),
                        box[None], links),
            "relations": (rand(s, cfg.d), box, 10 * rand(s, N_INK, 2), groups, pairs)}


def export_graph(model: BimodalCoordinator, graph: str, path: Path) -> None:
    import onnx

    spec = io_spec(model.cfg)[graph]
    module = {"vision": VisionExport, "strokes": StrokesExport, "relations": RelationsExport}[graph](model)
    dynamic = tuple({i: torch.export.Dim.DYNAMIC for i, n in enumerate(shape) if isinstance(n, str)} for *_, shape in spec["inputs"])
    _export(module, example_inputs(model.cfg)[graph], path, [n for n, *_ in spec["inputs"]], [n for n, *_ in spec["outputs"]], dynamic)
    proto = onnx.load(str(path))
    if any(n.op_type == "ScatterND" for n in proto.graph.node):
        raise ValueError(f"{graph}: ScatterND loses updates in onnxruntime when indices repeat (see `ScatterSums`)")
    del proto.graph.value_info[:]  # it uses the exporter's own size names
    for part in (proto, proto.graph, *proto.graph.node, *proto.graph.initializer, *proto.graph.input, *proto.graph.output):
        del part.metadata_props[:]  # stack traces with local paths, which also change the hash with every edit of this file
    for side, values in (("inputs", proto.graph.input), ("outputs", proto.graph.output)):
        for (name, dtype, shape), v in zip(spec[side], values, strict=True):
            t = v.type.tensor_type
            fixed = tuple(d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim)
            wanted = tuple(n if isinstance(n, int) else None for n in shape)
            if (v.name, onnx.helper.tensor_dtype_to_np_dtype(t.elem_type), fixed) != (name, np.dtype(dtype), wanted):
                raise ValueError(f"{graph}: the exporter made {v.name} {fixed}, expected {name} {dtype} {shape}")
            for d, n in zip(t.shape.dim, shape):
                if isinstance(n, str):
                    d.dim_param = n
    onnx.save(proto, str(path))


def precise_nodes(graph: Any) -> list[str]:
    """What stays FP32 in the FP16 graphs. Geometry, i.e. every node that no learned layer feeds: page coordinates reach hundreds of units and
    stroke numbers can pass 2048, where FP16 no longer tells neighbours apart. And the heads after `states`, because they decide against thresholds:
    it halves the error of the link logits for 0.9 MB."""
    learned, heads, keep = set(), {"states"}, []
    for node in graph.node:
        if heads.intersection(node.input):
            heads.update(node.output)
            keep.append(node.name)
        elif node.op_type in ("Conv", "Gemm", "MatMul") or learned.intersection(node.input):
            learned.update(node.output)
        else:
            keep.append(node.name)
    return keep


# --------------------------------------------------------------------------- Bundle


def preprocessing(cfg: BimodalConfig) -> dict[str, Any]:
    default = lambda f, name: inspect.signature(f).parameters[name].default  # noqa: E731
    return {"n_points": N_POINTS, "n_ink": N_INK, "n_geom": N_GEOM, "canvases": [list(c) for c in cfg.canvases], "px_per_unit": cfg.px_per_unit,
            "draw_subdivisions": default(draw, "sub"), "draw_margin_units": 1.0, "canvas_extra_units": 2.0, "blur_kernel": [0.25, 0.5, 0.25], "blur_gain": 1.8,
            "vision_point_indices": torch.linspace(0, N_INK - 1, cfg.vision_points).round().long().tolist(),
            "links": {"k_space": default(candidate_links, "k_space"), "k_time": default(candidate_links, "k_time"), "centre_weight": 0.05},
            "page_scale_dot_fraction": 0.15, "min_side": 0.05, "position_divisor": 20.0}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_manifest(output: Path, manifest: dict[str, Any]) -> None:
    (output / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def export_bundle(model: BimodalCoordinator, output: Path, *, fp16: bool = False, int8: bool = False, link_threshold: float = 0.5,
                  relation_threshold: float = 0.8, source: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the graphs and the manifest (without verification results). Returns the manifest."""
    if model.cfg.relations != "many":
        raise ValueError('Only relations="many" checkpoints have the relation outputs of this bundle')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.cpu().float().eval()
    spec = io_spec(model.cfg)
    files = {"fp32": {g: output / f"coordinator_{g}.onnx" for g in GRAPHS}}
    for graph, path in files["fp32"].items():
        export_graph(model, graph, path)
    for precision, wanted in (("fp16", fp16), ("int8", int8)):
        if not wanted:
            continue
        files[precision] = {g: p.with_name(f"{p.stem}_{precision}.onnx") for g, p in files["fp32"].items()}
        for graph, path in files[precision].items():
            if graph == "relations":  # only 1.4 MB, and an INT8 version changed relations on 4 of 60 validation pages
                shutil.copyfile(files["fp32"][graph], path)
            elif precision == "fp16":
                convert_fp16(files["fp32"][graph], path, float_io=[n for side in spec[graph].values() for n, *_ in side], precise=precise_nodes)
            else:
                convert_int8(files["fp32"][graph], path)
    manifest = {
        "format": MANIFEST_FORMAT, "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {**(source or {}), "parameters": sum(p.numel() for p in model.parameters())},
        "model_config": model.cfg.to_dict(), "classes": list(CLASSES), "relations": list(RELATIONS),
        "thresholds": {"link": link_threshold, "relation": relation_threshold}, "preprocessing": preprocessing(model.cfg),
        "graphs": {g: {side: [{"name": n, "dtype": t, "shape": list(s)} for n, t, s in rows] for side, rows in io.items()} for g, io in spec.items()},
        "files": {p: {g: {"file": f.name, "bytes": f.stat().st_size, "sha256": _sha256(f)} for g, f in graphs.items()} for p, graphs in files.items()},
        "verification": None,
    }
    write_manifest(output, manifest)
    return manifest


def make_zip(bundle: Path, precision: str) -> Path:
    """`<stem>-<precision>.zip` with one folder of the same name: three graphs and a manifest that lists only them."""
    manifest = json.loads((bundle / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["files"] = {precision: manifest["files"][precision]}
    if manifest["verification"]:
        manifest["verification"]["onnx_cpu"] = {precision: manifest["verification"]["onnx_cpu"][precision]}
    path = bundle / f"{ZIP_STEM}-{precision}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(f"{path.stem}/{MANIFEST_NAME}", json.dumps(manifest, indent=2))
        for meta in manifest["files"][precision].values():
            z.write(bundle / meta["file"], f"{path.stem}/{meta['file']}")
    return path


# --------------------------------------------------------------------------- ONNX inference


def ordered_pairs(n: int) -> np.ndarray:
    return np.stack(np.nonzero(~np.eye(n, dtype=bool)), 1).astype(np.int64)


def strokes_feed(x: dict[str, Any], maps: dict[str, np.ndarray], use_vision: bool) -> dict[str, np.ndarray]:
    return {**maps, "points": x["points"], "use_vision": np.array([use_vision]), "links": x["links"], **{k: x[k][None] for k in ("shape", "geom", "box")}}


class OnnxCoordinator:
    """Strokes in, groups, classes and relations out, as `eval_end_to_end.Coordinator` and `eval_diagrams.predict`."""

    def __init__(self, bundle: str | Path, precision: str = "fp32", *, threads: int = 0, providers: Sequence[str] = ("CPUExecutionProvider",)) -> None:
        import onnxruntime as ort

        self.dir = Path(bundle)
        self.manifest = json.loads((self.dir / MANIFEST_NAME).read_text(encoding="utf-8"))
        if self.manifest["format"] != MANIFEST_FORMAT:
            raise ValueError(f"Expected {MANIFEST_FORMAT}, got {self.manifest['format']!r}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sessions = {g: ort.InferenceSession(str(self.dir / m["file"]), opts, providers=list(providers))
                         for g, m in self.manifest["files"][precision].items()}
        self.pre, self.thresholds = self.manifest["preprocessing"], self.manifest["thresholds"]
        self.no_maps = {i["name"]: np.zeros((1, i["shape"][1], 1, 1), np.float32) for i in self.manifest["graphs"]["strokes"]["inputs"][:3]}
        self.page: dict[str, Any] = {}
        self.ms: dict[str, float] = {}  # duration of the last run of every graph

    def features(self, strokes: Sequence[np.ndarray]) -> dict[str, Any]:
        """`pages.featurize`, plus the drawn page and where every stroke samples it."""
        pts = np.stack([resample(np.asarray(s), self.pre["n_ink"]) for s in strokes]).astype(np.float32)
        x = featurize({"pts": pts, "meta": np.zeros((len(pts), 4), dtype=np.int32)})
        mask = torch.ones(1, len(pts), dtype=torch.bool)
        image, k = draw(torch.from_numpy(x["ink"])[None], mask, self.pre["canvases"], self.pre["px_per_unit"], self.pre["draw_subdivisions"])
        size = np.array(image.shape[:0:-1], np.float32)
        points = (x["ink"][:, self.pre["vision_point_indices"]] + 1.0) * k.numpy() / size * 2 - 1
        return {**x, "image": image[:, None].numpy(), "points": points[None]}

    def run(self, graph: str, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        t = time.perf_counter()
        out = self.sessions[graph].run(None, feed)
        self.ms[graph] = 1e3 * (time.perf_counter() - t)
        return dict(zip((o["name"] for o in self.manifest["graphs"][graph]["outputs"]), out))

    def network(self, x: dict[str, Any], use_vision: bool = True) -> dict[str, np.ndarray]:
        """Class logits (S, 8), link logits (E,) and states (S, d)."""
        maps = self.run("vision", {"image": x["image"]}) if use_vision else self.no_maps
        out = self.run("strokes", strokes_feed(x, maps, use_vision))
        return {k: v if k == "link_logits" else v[0] for k, v in out.items()}

    def segment(self, strokes: Sequence[np.ndarray], use_vision: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Group id and class id per stroke. Keeps the page for `relate`."""
        if not len(strokes):
            self.page = {}
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        x = self.features(strokes)
        self.page = {**x, **self.network(x, use_vision)}
        return decide(self.page, self.thresholds["link"])

    def relation_logits(self, page: dict[str, Any], at: np.ndarray, pairs: np.ndarray) -> np.ndarray:
        return self.run("relations", {**{k: page[k] for k in ("states", "box", "ink")}, "groups": at, "pairs": pairs})["relation_logits"]

    def relate(self, groups: np.ndarray) -> set[tuple[int, int, int]]:
        """All (group id, group id, relation id) on the page of the last `segment` call. Any grouping of its strokes will do."""
        at, ids = numbered(np.asarray(groups))
        if len(ids) < 2:
            return set()
        pairs = ordered_pairs(len(ids))
        return relation_set(self.relation_logits(self.page, at, pairs), pairs, ids, self.thresholds["relation"])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def decide(out: dict[str, Any], threshold: float) -> tuple[np.ndarray, np.ndarray]:
    c = out["class_logits"].astype(np.float64)
    groups = average_linkage(len(c), out["links"], sigmoid(out["link_logits"]), threshold)
    top = c.max(1, keepdims=True)
    return groups, smooth_classes(groups, c - top - np.log(np.exp(c - top).sum(1, keepdims=True)))


def relation_set(logits: np.ndarray, pairs: np.ndarray, ids: np.ndarray, threshold: float) -> set[tuple[int, int, int]]:
    return {(int(ids[pairs[p, 0]]), int(ids[pairs[p, 1]]), int(k)) for p, k in np.argwhere(sigmoid(logits) > threshold)}


# --------------------------------------------------------------------------- Verification


@torch.inference_mode()
def torch_network(model: BimodalCoordinator, x: dict[str, Any], use_vision: bool) -> dict[str, np.ndarray]:
    c, link, h = model(collate([x]), use_vision)
    return {"class_logits": c[0].numpy(), "link_logits": link.numpy(), "states": h[0].numpy()}


@torch.inference_mode()
def torch_relation_logits(model: BimodalCoordinator, page: dict[str, Any], at: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    t = {k: torch.from_numpy(page[k]) for k in ("states", "box", "ink")}
    return model.relate(t["states"], t["box"], torch.from_numpy(at), int(at.max()) + 1, torch.from_numpy(pairs), t["ink"]).numpy()


def has_tied_shafts(ink: np.ndarray, at: np.ndarray) -> bool:
    """The relation head describes a group by its longest stroke. If two strokes of a group are equally long up to rounding (a copied letter on a
    composed page), PyTorch and onnxruntime may take different ones, and their relation logits are not comparable."""
    length = np.linalg.norm(np.diff(ink, axis=1), axis=2).sum(1)
    top = [np.sort(length[at == g])[-2:] for g in np.unique(at)]
    return any(len(t) == 2 and t[1] > 0 and t[1] - t[0] <= 1e-5 * t[1] for t in top)


def _partition(at: np.ndarray) -> set[frozenset]:
    return {frozenset(np.flatnonzero(at == g).tolist()) for g in np.unique(at)}


def compare_page(ref: dict[str, Any], got: dict[str, Any]) -> dict[str, Any]:
    """Largest differences, and how much of PyTorch's result came out identical. Groups are named by their first stroke."""
    worst = lambda k: float(np.abs(ref[k] - got[k]).max()) if ref[k].size else 0.0  # noqa: E731
    groups = [_partition(r["at"]) for r in (ref, got)]
    first = [{i: int(np.flatnonzero(r["at"] == i)[0]) for i in np.unique(r["at"]).tolist()} for r in (ref, got)]
    rel = [{(f[a], f[b], k) for a, b, k in r["relations"]} for f, r in zip(first, (ref, got))]
    same = np.array_equal(ref["at"], got["at"]) and np.array_equal(ref["classes"], got["classes"]) and rel[0] == rel[1]
    return {"diff": {k: worst(k) for k in DIFFS}, "finite": all(np.isfinite(got[k]).all() for k in DIFFS), "strokes": len(ref["at"]),
            "same_class": int((ref["classes"] == got["classes"]).sum()), "groups": len(groups[0]), "same_group": len(groups[0] & groups[1]),
            "relations": len(rel[0]), "found_relations": len(rel[1]), "same_relation": len(rel[0] & rel[1]),
            "tied": has_tied_shafts(ref["ink"], ref["at"]), "identical": same}


def largest_fp16_value(bundle: Path, pages: Sequence[Sequence[np.ndarray]]) -> dict[str, float]:
    """Per converted graph, the largest magnitude of any tensor that is FP16 in the FP16 bundle (its limit is 65504), read from the FP32 graphs."""
    import onnx
    import onnxruntime as ort

    c, top = OnnxCoordinator(bundle), {}
    maps: dict[int, dict[str, np.ndarray]] = {}
    for graph in ("vision", "strokes"):
        proto, spec = onnx.load(str(bundle / c.manifest["files"]["fp32"][graph]["file"])), c.manifest["graphs"][graph]
        for i, node in enumerate(proto.graph.node):
            node.name = f"n{i}"
        keep, have = set(precise_nodes(proto.graph)), {o["name"] for o in spec["outputs"]}
        extra = [o for n in proto.graph.node if n.name not in keep for o in n.output if o and o not in have]
        proto.graph.output.extend(onnx.helper.make_empty_tensor_value_info(o) for o in extra)
        sess, top[graph] = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"]), 0.0
        for n, strokes in enumerate(pages):
            x = c.features(strokes)
            out = sess.run(None, {"image": x["image"]} if graph == "vision" else strokes_feed(x, maps[n], True))
            maps[n] = dict(zip((o["name"] for o in spec["outputs"]), out))
            top[graph] = max(top[graph], *(float(np.abs(v).max()) for v in out if v.dtype == np.float32 and v.size))
    return {k: round(v, 1) for k, v in top.items()}


def verify_bundle(model: BimodalCoordinator, bundle: Path, pages: Sequence[dict[str, Any]], *, threads: int = 0) -> dict[str, Any]:
    """PyTorch vs onnxruntime on CPU for every precision, with and without vision. Needs `id` and `strokes` of every page.

    Relation logits are compared on PyTorch's groups (see `has_tied_shafts` for the pages left out), relation sets on each side's own groups.
    Timings are medians per page after a warm-up."""
    model.eval()
    manifest = json.loads((bundle / MANIFEST_NAME).read_text(encoding="utf-8"))
    base, limit = OnnxCoordinator(bundle, threads=threads), manifest["thresholds"]
    ms: dict[str, list[float]] = {"vision_and_strokes": [], "strokes_only": [], "relations": []}
    feats, refs = [base.features(p["strokes"]) for p in pages], {}
    torch_network(model, feats[0], True)
    for vision in (True, False):
        for n, x in enumerate(feats):
            t0 = time.perf_counter()
            ref = {**x, **torch_network(model, x, vision)}
            ms["vision_and_strokes" if vision else "strokes_only"].append(1e3 * (time.perf_counter() - t0))
            groups, ref["classes"] = decide(ref, limit["link"])
            ref["at"], ids = numbered(groups)
            ref["pairs"] = ordered_pairs(len(ids))
            t0 = time.perf_counter()
            ref["relation_logits"] = torch_relation_logits(model, ref, ref["at"], ref["pairs"])
            if vision:
                ms["relations"].append(1e3 * (time.perf_counter() - t0))
            ref["relations"] = relation_set(ref["relation_logits"], ref["pairs"], np.arange(len(ids)), limit["relation"])
            refs[vision, n] = {k: v for k, v in ref.items() if k not in ("image", "points")}
    median = lambda v: round(float(np.median(v)), 1)  # noqa: E731
    count = [len(p["strokes"]) for p in pages]
    report: dict[str, Any] = {"pages": len(pages), "strokes_median": median(count), "strokes_max": max(count),
                              "canvases_used": sorted({f"{x['image'].shape[2]}x{x['image'].shape[3]}" for x in feats}),
                              "torch_cpu_ms_median": {k: median(v) for k, v in ms.items()}, "onnx_cpu": {}}
    for precision in manifest["files"]:
        c, out, times = OnnxCoordinator(bundle, precision, threads=threads), {}, {g: [] for g in GRAPHS}
        c.relate(c.segment(pages[0]["strokes"])[0])
        for vision in (True, False):
            rows = []
            for n, x in enumerate(feats):
                ref, got = refs[vision, n], {**x, **c.network(x, vision)}
                groups, got["classes"] = decide(got, c.thresholds["link"])
                got["at"], ids = numbered(groups)
                got["relation_logits"] = c.relation_logits(got, ref["at"], ref["pairs"])
                if vision:
                    for g in GRAPHS:
                        times[g].append(c.ms[g])
                pairs = ordered_pairs(len(ids))
                own = got["relation_logits"] if np.array_equal(got["at"], ref["at"]) else c.relation_logits(got, got["at"], pairs)
                got["relations"] = relation_set(own, pairs, np.arange(len(ids)), limit["relation"])
                rows.append(compare_page(ref, got))
            total = {k: sum(r[k] for r in rows) for k in ("strokes", "same_class", "groups", "same_group", "relations", "found_relations", "same_relation")}
            out["vision" if vision else "stroke_only"] = {
                "pages_identical": sum(r["identical"] for r in rows), "finite": all(r["finite"] for r in rows), **total,
                "max_abs_diff": {k: max((r["diff"][k] for r in rows if k != "relation_logits" or not r["tied"]), default=0.0) for k in DIFFS},
                "different_pages": [p["id"] for p, r in zip(pages, rows) if not r["identical"]],
                "tied_pages": {p["id"]: r["diff"]["relation_logits"] for p, r in zip(pages, rows) if r["tied"]}}
        report["onnx_cpu"][precision] = {**out, "ms_median": {g: median(v) for g, v in times.items()}, "ms_max": {g: round(max(v), 1) for g, v in times.items()}}
    if "fp16" in manifest["files"]:
        report["largest_fp16_value"] = largest_fp16_value(bundle, [p["strokes"] for p in pages[:: max(1, len(pages) // 12)]])
    return report


def check_report(report: dict[str, Any]) -> None:
    """FP32 must give PyTorch's groups, classes and relations on every page, FP16 nearly so (`LIMITS`). INT8 is only reported."""
    bad = [f"fp16 {g} reaches {v:.0f}, too close to 65504" for g, v in report.get("largest_fp16_value", {}).items() if not v < 65504 / 4]
    for precision, limit in LIMITS.items():
        for mode in ("vision", "stroke_only") if precision in report["onnx_cpu"] else ():
            r = report["onnx_cpu"][precision][mode]
            shares = {"pages": (r["pages_identical"], report["pages"]), "classes": (r["same_class"], r["strokes"]), "groups": (r["same_group"], r["groups"]),
                      "relations": (r["same_relation"], max(r["relations"], r["found_relations"]))}
            bad += [] if r["finite"] else [f"{precision} {mode}: non-finite output"]
            bad += [f"{precision} {mode}: only {n} of {m} {k} agree" for k, (n, m) in shares.items() if n < limit["pages" if k == "pages" else "items"] * m]
            bad += [f"{precision} {mode}: {k} {v:.2e} > {limit['diff']:.0e}" for k, v in r["max_abs_diff"].items() if not v <= limit["diff"]]
    if bad:
        raise AssertionError(f"The ONNX graphs do not match PyTorch: {'; '.join(bad)}")


# --------------------------------------------------------------------------- CLI


def drawn_pages(count: int, seed: int = 0) -> list[dict[str, Any]]:
    """Clusters of random curves on pages of every aspect ratio, from one stroke up to a few hundred."""
    rng, t, out = np.random.default_rng(seed), np.linspace(0, 1, 20)[:, None], []
    for n in range(count):
        w, h = ((60, 60), (45, 70), (70, 45), (35, 90), (90, 35))[n % 5]
        strokes = []
        for _ in range((12, 1, 40, 2, 300, 5)[n % 6]):
            c = np.round(rng.uniform(0, 1, 2) * (w / 6, h / 4)) * (6, 4)
            strokes.append(c + rng.normal(0, 1.2, 2) + rng.normal(0, 0.6, 2) * t + rng.normal(0, 0.5, 2) * np.sin(np.pi * t * rng.uniform(0.5, 2.5)))
        out.append({"id": f"drawn:{n}", "strokes": strokes})
    return out


def verify_pages(real: int, data: Path, bank: Path, shards: Path, seed: int = 20261222) -> list[dict[str, Any]]:
    """`real` validation pages spread evenly over the four sources and their writers, and half as many composed ones."""
    out = []
    for i, name in enumerate(REAL_SETS):
        n = real // len(REAL_SETS) + (i < real % len(REAL_SETS))
        out += [{"id": f"{name}:{p['id']}", "strokes": p["strokes"]} for p in real_pages(data / name, n)] if n else []
    return out + (composed_pages(ValBank(bank, shards), real // 2, seed) if real > 1 else [])


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="bundle folder")
    p.add_argument("--fp16", action="store_true", help="also write FP16 graphs")
    p.add_argument("--int8", action="store_true", help="also write INT8 (dynamic, linear layers only) graphs")
    p.add_argument("--verify", action="store_true", help="compare PyTorch and onnxruntime on CPU")
    p.add_argument("--verify-pages", type=int, default=40, help="real validation pages; half as many composed pages are added")
    p.add_argument("--verify-drawn", action="store_true", help="verify on random curves instead, for machines without the data")
    p.add_argument("--data", type=Path, default=PHASE6 / "data")
    p.add_argument("--shards", type=Path, default=ROOT / "v4-shards")
    p.add_argument("--threads", type=int, default=0, help="onnxruntime threads for --verify (0 = its default)")
    p.add_argument("--zip", action="store_true", help="also write one release zip per extra precision")
    args = p.parse_args(argv)
    if args.verify_pages < 1:
        p.error("--verify-pages must be at least 1")
    if args.zip and not (args.fp16 or args.int8):
        p.error("--zip needs --fp16 or --int8")

    ref = Coordinator(args.checkpoint, torch.device("cpu"))
    manifest = export_bundle(ref.model, args.output, fp16=args.fp16, int8=args.int8, link_threshold=ref.threshold, relation_threshold=ref.rel_threshold,
                             source={"checkpoint": {"file": args.checkpoint.name, "sha256": _sha256(args.checkpoint)}})
    for precision, graphs in manifest["files"].items():
        print(f"[export] {precision}: " + ", ".join(f"{g} {m['bytes'] / 1e6:.1f} MB" for g, m in graphs.items()), flush=True)
    if args.verify:
        pages = drawn_pages(args.verify_pages) if args.verify_drawn else verify_pages(args.verify_pages, args.data, args.data / "ink_bank_v1.npz", args.shards)
        report = verify_bundle(ref.model, args.output, pages, threads=args.threads)
        report["inputs"] = [page["id"] for page in pages]
        manifest["verification"] = report
        write_manifest(args.output, manifest)
        print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, indent=2), flush=True)
        check_report(report)
        print("[export] onnxruntime matches PyTorch", flush=True)
    for precision in [q for q in ("fp16", "int8") if args.zip and q in manifest["files"]]:
        path = make_zip(args.output, precision)
        print(f"[export] {path} {path.stat().st_size} bytes sha256 {_sha256(path)}", flush=True)


if __name__ == "__main__":
    main()
