"""Native Core ML export of the v3 encoder, for the GPU of an iPad. The decoder stays an ONNX graph.

  encoder.mlpackage   one function per input size (`w512_c128`: a 512 px strip and 128 ink chunks), all sharing one copy of the weights

Every function has fixed shapes, which Core ML compiles for the GPU ahead of time, and computes in FP16 throughout. The Neural Engine's
compiler rejects this graph (macOS 27, M5); the page coordinator's vision graph, which shares this code, runs there. Two things make that safe:
  masks   are finite (`ExportAttention`)
  norms   divide by the largest magnitude before they square (`make_norms_safe`). The v4-Mini backbone feeds values up to 4200 into a LayerNorm.
          Squared in FP16 they would be infinite, and x / sqrt(inf) is 0. This is a precaution for processors that split the layer into
          steps: macOS gave correct results without it, and in the ONNX graphs all LayerNorms compute in FP32.

Inputs are those of `encoder.onnx`, except that masks are FP32 (1 = hidden, as Core ML has no BOOL inputs), `image_widths` is INT32 and
`writer_style` is left out (it was 0). Outputs are the cross-attention keys and values, and `memory_mask` as FP16.

`--bundle` adds the package to an existing ONNX bundle as `encoder_coreml.zip`, listed in the manifest under the precision `coreml`. The zip also
holds `check.json`: made-up inputs and what PyTorch computes for them. The app compares before it trusts a processor, because some fail silently
(ONNX Runtime's Core ML provider returned only zeros in an iOS simulator). Bundles without this file keep working, and so do apps that do not know it.

Converting works on Linux and macOS. `--verify` runs the package, which only macOS can.

  python -m v3.export_coreml_v3 --checkpoint soup.pt --output encoder.mlpackage --verify --verify-shards <v4-shards>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import zipfile
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.export_onnx_v3 import ExportAttention, _names  # noqa: E402
from v3.model_v3 import InkTeXV3Model, load_v3_checkpoint  # noqa: E402
from v3.vision_raster_v3 import WIDTH_BUCKETS_V3  # noqa: E402

CHUNKS = (128, 256)  # larger ink buckets are rare; the app reads those with the ONNX encoder
SAFE_EPS = 1e-4  # a normal FP16 number, unlike PyTorch's 1e-5 and 1e-6, which the Neural Engine reads as 0
COMPUTE_UNITS = {"cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU", "ane": "CPU_AND_NE", "all": "ALL"}


# --------------------------------------------------------------------------- FP16-safe norms


class SafeLayerNorm(nn.Module):
    """LayerNorm of `x / (max(|x|) / 4)`, which is the LayerNorm of `x` up to the epsilon. Squares stay below 16 and their sum over 1024
    channels below 16384. (Dividing by the whole maximum would be off by 5% where one channel dominates, because SAFE_EPS then counts.) Below
    `floor` the divisor is constant, and SAFE_EPS has the effect that the original epsilon has on `x`."""

    def __init__(self, norm: nn.LayerNorm, channels_first: bool = False) -> None:
        super().__init__()
        self.weight, self.bias, self.channels_first = norm.weight, norm.bias, channels_first
        self.floor = (norm.eps / SAFE_EPS) ** 0.5

    def forward(self, x: Tensor) -> Tensor:
        if self.channels_first:
            x = x.permute(0, 2, 3, 1)
        x = x / (x.abs().amax(-1, keepdim=True) / 4).clamp_min(self.floor)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, SAFE_EPS)
        return x.permute(0, 3, 1, 2) if self.channels_first else x


class SafeResponseNorm(nn.Module):
    """ConvNeXt V2's GRN. The L2 norm of each channel is taken relative to that channel's largest value."""

    def __init__(self, norm: nn.Module) -> None:
        super().__init__()
        self.weight, self.bias, self.shape = norm.weight, norm.bias, tuple(norm.wb_shape)
        self.space, self.channel = tuple(norm.spatial_dim), norm.channel_dim

    def forward(self, x: Tensor) -> Tensor:
        top = x.abs().amax(self.space, keepdim=True).clamp_min(SAFE_EPS)
        # A strip has at most 48 x 384 positions here (stride 4), so the sum of squares stays below 18432. / 64 keeps the result small.
        size = (x / top).square().sum(self.space, keepdim=True).sqrt() * (top / 64)
        size = size / size.mean(self.channel, keepdim=True).clamp_min(SAFE_EPS)
        return x + self.bias.view(self.shape) + self.weight.view(self.shape) * (x * size)


def make_norms_safe(module: nn.Module) -> int:
    """Replaces every LayerNorm and GRN below `module`. The new ones share its weights. Returns how many there were."""
    count = 0
    for name, child in module.named_children():
        kind = type(child).__name__
        if kind == "GlobalResponseNorm":
            setattr(module, name, SafeResponseNorm(child))
        elif isinstance(child, nn.LayerNorm):  # timm's LayerNorm2d is a subclass that takes NCHW
            setattr(module, name, SafeLayerNorm(child, channels_first=kind == "LayerNorm2d"))
        else:
            count += make_norms_safe(child)
            continue
        count += 1
    return count


# --------------------------------------------------------------------------- Encoder


class EncoderCoreML(nn.Module):
    def __init__(self, model: InkTeXV3Model) -> None:
        super().__init__()
        self.model = model

    def forward(self, images, image_widths, chunk_points, chunk_point_mask, chunk_meta, chunk_mask):
        with ExportAttention(by_head=True):
            memory, mask, _ = self.model.encode(
                images=images, image_widths=image_widths, chunk_points=chunk_points, chunk_point_mask=chunk_point_mask > 0.5,
                chunk_meta=chunk_meta, chunk_mask=chunk_mask > 0.5, modality_mode="bimodal",
            )
        kv = [layer.project_memory(memory) for layer in self.model.decoder.layers]
        return (mask.to(memory.dtype), *(k for k, _ in kv), *(v for _, v in kv))


def encoder_outputs(layers: int) -> list[str]:
    return ["memory_mask", *_names("cross_k", layers), *_names("cross_v", layers)]


def encoder_example(cfg: Any, width: int, chunks: int) -> dict[str, Tensor]:
    n, used = chunks, chunks * 3 // 4
    return {"images": torch.rand(1, cfg.vision_in_chans, cfg.vision_height, width), "image_widths": torch.tensor([width - 20], dtype=torch.int32),
            "chunk_points": torch.randn(1, n, cfg.chunk_size, cfg.point_dim), "chunk_point_mask": torch.zeros(1, n, cfg.chunk_size),
            "chunk_meta": torch.randn(1, n, cfg.chunk_meta_dim), "chunk_mask": (torch.arange(n)[None] >= used).float()}


# --------------------------------------------------------------------------- Conversion, shared with the page coordinator


def convert(module: nn.Module, functions: dict[str, dict[str, Tensor]], outputs: Sequence[str], path: Path) -> None:
    """Writes `path`, an .mlpackage with one function per entry of `functions` (name -> example inputs). The first is the default."""
    path = Path(path)
    if path.suffix != ".mlpackage" or (path.exists() and not (path / "Manifest.json").is_file()):
        raise ValueError(f"{path} must be an .mlpackage: whatever is there gets replaced")
    import coremltools as ct

    module = module.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        parts = {}
        for name, example in functions.items():
            with torch.no_grad():
                program = torch.export.export(module, tuple(example.values()), strict=False).run_decompositions({})
            for node in program.graph.nodes:  # coremltools knows `a & b` on masks only by its other name
                if node.target in (torch.ops.aten.__and__.Tensor, torch.ops.aten.bitwise_and.Tensor):
                    node.target = torch.ops.aten.logical_and.default
            model = ct.convert(
                program, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                inputs=[ct.TensorType(n, x.shape, np.int32 if x.dtype == torch.int32 else np.float32) for n, x in example.items()],
                outputs=[ct.TensorType(n, dtype=np.float16) for n in outputs], skip_model_load=True,
            )
            if bad := unsafe_constants(model):
                raise ValueError(f"{name} is not safe in FP16: {'; '.join(bad)}")
            parts[name] = Path(tmp) / f"{name}.mlpackage"
            model.save(str(parts[name]))
            print(f"[coreml] converted {name}", flush=True)
        joined = ct.utils.MultiFunctionDescriptor()
        for name, part in parts.items():
            joined.add_function(str(part), src_function_name="main", target_function_name=name)
        joined.default_function_name = next(iter(parts))
        shutil.rmtree(path, ignore_errors=True)
        ct.utils.save_multifunction(joined, str(path))


def unsafe_constants(model: Any) -> list[str]:
    """FP16 constants that are not finite."""
    out = []
    for function in model._mil_program.functions.values():
        for op in function.find_ops(op_type="const"):
            x = getattr(op.outputs[0], "val", None)
            if x is not None and np.asarray(x).dtype == np.float16 and not np.isfinite(x).all():
                out.append(op.name)
    return out


class CoreMLFunctions:
    """The functions of a package, loaded when first used. macOS only."""

    def __init__(self, path: Path, units: str = "all") -> None:
        import coremltools as ct

        if platform.system() != "Darwin":
            raise RuntimeError("Core ML models only run on macOS")
        self.path, self.units, self.ct = Path(path), getattr(ct.ComputeUnit, COMPUTE_UNITS[units]), ct
        self.loaded: dict[str, Any] = {}
        self.load_ms: dict[str, float] = {}

    def run(self, name: str, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if name not in self.loaded:
            t = time.perf_counter()
            self.loaded[name] = self.ct.models.MLModel(str(self.path), compute_units=self.units, function_name=name)
            self.load_ms[name] = 1e3 * (time.perf_counter() - t)
        return self.loaded[name].predict(inputs)


def compare(run: Callable[[], dict[str, np.ndarray]], reference: dict[str, np.ndarray], repeats: int = 5) -> dict[str, Any]:
    """Relative L2 error of the worst output, whether any output is all zeros, and the median time after one warm-up run."""
    run()
    times, out = [], {}
    for _ in range(repeats):
        t = time.perf_counter()
        out = run()
        times.append(1e3 * (time.perf_counter() - t))
    error = {k: float(np.linalg.norm(out[k].astype(np.float64) - v) / max(np.linalg.norm(v.astype(np.float64)), 1e-12)) for k, v in reference.items()}
    error = {k: e if np.isfinite(e) else float("inf") for k, e in error.items()}  # NaN would lose every comparison
    return {"finite": all(bool(np.isfinite(out[k]).all()) for k in reference), "zero": [k for k, v in reference.items() if v.any() and not out[k].any()],
            "relative_error": max(error.values()), "ms_median": round(float(np.median(times)), 1)}


def check(report: dict[str, dict[str, Any]], limit: float) -> None:
    if not report:
        raise AssertionError("Nothing was compared")
    bad = [f"{name}: {r}" for name, r in report.items() if not (r["finite"] and not r["zero"] and r["relative_error"] <= limit)]
    if bad:
        raise AssertionError("Core ML does not match PyTorch: " + "; ".join(bad))


# --------------------------------------------------------------------------- Bundle


CHECK_VALUES = 256  # per output


def filled(spec: dict[str, Any]) -> np.ndarray:
    """An input of `check.json`. `CoreMLGraph.swift` has the same function: `low + (high - low) * u` with u = 2654435761 (i + 1) mod 2^32 / 2^32,
    or 1 from index `ones_from` on and 0 before."""
    n = int(np.prod(spec["shape"]))
    if "ones_from" in spec:
        x = (np.arange(n) >= spec["ones_from"]).astype(np.float64)
    else:
        x = spec["low"] + (spec["high"] - spec["low"]) * (np.arange(1, n + 1, dtype=np.uint64) * np.uint64(2654435761) % np.uint64(2**32) / 2**32)
    return x.astype(np.int32 if spec["type"] == "int32" else np.float32).reshape(spec["shape"])


def sampled(outputs: dict[str, np.ndarray], visible: np.ndarray | None = None) -> dict[str, Any]:
    """CHECK_VALUES values of every output. `visible` are the positions along axis 2 that matter."""
    out = {}
    for name, x in outputs.items():
        at = np.arange(x.size).reshape(x.shape)
        at = (at if visible is None or x.ndim != 4 else at[:, :, visible]).ravel()
        at = at[np.linspace(0, len(at) - 1, min(CHECK_VALUES, len(at))).astype(int)]
        out[name] = {"at": at.tolist(), "values": [float(f"{v:.5g}") for v in x.ravel()[at]]}
    return out


def encoder_check(model: InkTeXV3Model, widths: Sequence[int], chunks: Sequence[int]) -> dict[str, Any]:
    """`check.json` of the encoder. `model` as loaded from the checkpoint."""
    cfg, out = model.config, {}
    pattern = lambda shape, low, high: {"type": "float32", "shape": shape, "low": low, "high": high}  # noqa: E731
    for n in chunks:
        for w in widths:
            specs = {
                "images": pattern([1, cfg.vision_in_chans, cfg.vision_height, w], 0, 1),
                "image_widths": {"type": "int32", "shape": [1], "low": w - 20, "high": w - 20},
                "chunk_points": pattern([1, n, cfg.chunk_size, cfg.point_dim], -1, 1),
                "chunk_point_mask": {"type": "float32", "shape": [1, n, cfg.chunk_size], "ones_from": n * 3 // 4 * cfg.chunk_size},
                "chunk_meta": pattern([1, n, cfg.chunk_meta_dim], -1, 1),
                "chunk_mask": {"type": "float32", "shape": [1, n], "ones_from": n * 3 // 4},
            }
            inputs = {k: torch.from_numpy(filled(s)) for k, s in specs.items()}
            inputs |= {k: inputs[k] > 0.5 for k in ("chunk_point_mask", "chunk_mask")}
            with torch.no_grad():
                memory, mask, _ = model.encode(**inputs)
                kv = [layer.project_memory(memory) for layer in model.decoder.layers]
            values = {f"cross_{p}_{i}": pair[j].numpy() for j, p in enumerate("kv") for i, pair in enumerate(kv)}
            out[f"w{w}_c{n}"] = {"inputs": specs, "outputs": sampled({"memory_mask": mask.float().numpy(), **values}, ~mask[0].numpy())}
    return out


def require_same_checkpoint(bundle: Path, manifest_name: str, checkpoint: Path) -> None:
    """The app cannot notice a mix of two models: `check.json` would come from the wrong one too."""
    source = json.loads((bundle / manifest_name).read_text(encoding="utf-8")).get("source") or {}
    expected = source.get("checkpoint", {}).get("sha256")
    with open(checkpoint, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != expected:
        raise ValueError(f"{bundle} was exported from another checkpoint (SHA-256 {expected}) than {checkpoint} ({found})")


def add_to_bundle(bundle: Path, manifest_name: str, graph: str, package: Path, check_values: dict[str, Any]) -> Path:
    """Writes `<graph>_coreml.zip` into an ONNX bundle and lists it in the manifest."""
    manifest = json.loads((bundle / manifest_name).read_text(encoding="utf-8"))
    path = bundle / f"{graph}_coreml.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("check.json", json.dumps(check_values, separators=(",", ":")))
        # Empty folders too: Core ML refuses a package without one that its manifest lists, such as the weights of a tiny model.
        for file in sorted(p for p in package.rglob("*") if p.is_file() or not any(p.iterdir())):
            z.write(file, f"{graph}.mlpackage/{file.relative_to(package).as_posix()}")
    blob = path.read_bytes()
    manifest["files"].setdefault("coreml", {})[graph] = {"file": path.name, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    (bundle / manifest_name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- CLI


def export_encoder(model: InkTeXV3Model, path: Path, widths: Sequence[int] = WIDTH_BUCKETS_V3, chunks: Sequence[int] = CHUNKS) -> None:
    make_norms_safe(model)
    functions = {f"w{w}_c{n}": encoder_example(model.config, w, n) for n in chunks for w in widths}
    convert(EncoderCoreML(model.cpu().float()), functions, encoder_outputs(model.config.decoder_layers), path)


def verify_encoder(model: InkTeXV3Model, path: Path, batches: Sequence[dict[str, Any]], units: str = "all") -> dict[str, dict[str, Any]]:
    """`model` as loaded from the checkpoint. Compares the keys and values the decoder can see: hidden positions do not matter."""
    package, report = CoreMLFunctions(path, units), {}
    for batch in batches:
        inputs = {k: batch[k] for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")}
        name = f"w{inputs['images'].shape[3]}_c{inputs['chunk_points'].shape[1]}"
        with torch.no_grad():
            memory, mask, _ = model.encode(**inputs)
            seen = ~mask[0].numpy()
            kv = [layer.project_memory(memory) for layer in model.decoder.layers]
        reference = {f"cross_{p}_{i}": pair[j][:, :, seen].numpy() for i, pair in enumerate(kv) for j, p in enumerate("kv")}
        feed = {k: v.numpy().astype(np.int32 if k == "image_widths" else np.float32) for k, v in inputs.items()}

        def run() -> dict[str, np.ndarray]:
            out = package.run(name, feed)
            if not np.array_equal(out["memory_mask"][0] < 0.5, seen):
                raise AssertionError(f"{name}: wrong memory mask")
            return {k: out[k][:, :, seen] for k in reference}

        result = compare(run, reference)
        if name not in report or result["relative_error"] > report[name]["relative_error"]:
            report[name] = {**result, "load_ms": round(package.load_ms[name])}
    return report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="any inktex-v3-checkpoint-v1 file")
    p.add_argument("--output", type=Path, required=True, help="the .mlpackage")
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTH_BUCKETS_V3))
    p.add_argument("--chunks", type=int, nargs="+", default=list(CHUNKS))
    p.add_argument("--no-convert", action="store_true", help="only verify an existing package")
    p.add_argument("--bundle", type=Path, help="add the package to this ONNX bundle of the same checkpoint")
    p.add_argument("--verify", action="store_true", help="compare with PyTorch (macOS only)")
    p.add_argument("--units", choices=COMPUTE_UNITS, default="all")
    p.add_argument("--verify-shards", type=Path, help="v3/v4 shards folder with val_crohme and val_mw; default: drawn curves")
    p.add_argument("--verify-count", type=int, default=8)
    args = p.parse_args(argv)

    if args.bundle:
        require_same_checkpoint(args.bundle, "manifest.json", args.checkpoint)

    def load() -> tuple[InkTeXV3Model, Any]:
        model, tok, payload = load_v3_checkpoint(args.checkpoint, "cpu")
        if payload.get("lora_enabled"):
            model.merge_lora_()
        return model.eval(), tok

    if not args.no_convert:
        export_encoder(load()[0], args.output, args.widths, args.chunks)
    if args.verify:
        from v3.eval_v3 import featurize_eval_rows
        from v3.export_onnx_v3 import verify_rows

        model, tok = load()
        batches = [featurize_eval_rows([r], use_vision=True, use_strokes=True, pad_id=tok.pad_id) for r in verify_rows(tok, args.verify_shards, args.verify_count)]
        fits = [b for b in batches if b["images"].shape[3] in args.widths and b["chunk_points"].shape[1] in args.chunks]
        print(f"[coreml] {len(fits)} of {len(batches)} expressions have a size this package covers", flush=True)
        report = verify_encoder(model, args.output, fits, args.units)
        if missing := {f"w{w}_c{n}" for w in args.widths for n in args.chunks} - set(report):
            print(f"[coreml] not checked, because no expression has this size: {', '.join(sorted(missing))}", flush=True)
        print(json.dumps(report, indent=2), flush=True)
        check(report, limit=0.02)
    if args.bundle:
        added = add_to_bundle(args.bundle, "manifest.json", "encoder", args.output, encoder_check(load()[0], args.widths, args.chunks))
        print(f"[coreml] {added}: {added.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
