"""Native Core ML export of the page coordinator's vision graph, the slowest of its three. The other two stay ONNX graphs.

  coordinator_vision.mlpackage   one function per canvas (`h640_w640`, ...), all sharing one copy of the weights

Same input and outputs as `coordinator_vision.onnx`; the maps are FP16. See `v3.export_coreml_v3` for what keeps FP16 safe.

  python -m v4.coordinator.export_coreml_coordinator --checkpoint final_ema.pt --output coordinator_vision.mlpackage --verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.export_coreml_v3 import COMPUTE_UNITS, CoreMLFunctions, add_to_bundle, check, compare, convert, filled, make_norms_safe, require_same_checkpoint, sampled  # noqa: E402
from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator, draw  # noqa: E402
from v4.coordinator.eval_end_to_end import Coordinator  # noqa: E402
from v4.coordinator.export_onnx_coordinator import MANIFEST_NAME, VisionExport, drawn_pages, make_zip  # noqa: E402
from v4.coordinator.pages import N_INK, featurize, resample  # noqa: E402

MAPS = ("map_0", "map_1", "map_2")


def export_vision(model: BimodalCoordinator, path: Path) -> None:
    make_norms_safe(model.backbone)
    functions = {f"h{h}_w{w}": {"image": torch.rand(1, 1, h, w)} for h, w in model.cfg.canvases}
    convert(VisionExport(model), functions, MAPS, path)


def vision_check(model: BimodalCoordinator) -> dict[str, Any]:
    """`check.json` of the vision graph, see `v3.export_coreml_v3`. `model` as loaded from the checkpoint."""
    export, out = VisionExport(model).eval(), {}
    for h, w in model.cfg.canvases:
        spec = {"type": "float32", "shape": [1, 1, h, w], "low": 0, "high": 1}
        with torch.no_grad():
            maps = export(torch.from_numpy(filled(spec)))
        out[f"h{h}_w{w}"] = {"inputs": {"image": spec}, "outputs": sampled({n: m.numpy() for n, m in zip(MAPS, maps)})}
    return out


def page_images(cfg: BimodalConfig, count: int) -> list[np.ndarray]:
    out = []
    for page in drawn_pages(count):
        ink = featurize({"pts": np.stack([resample(np.asarray(s), N_INK) for s in page["strokes"]]).astype(np.float32),
                         "meta": np.zeros((len(page["strokes"]), 4), dtype=np.int32)})["ink"]
        image, _ = draw(torch.from_numpy(ink)[None], torch.ones(1, len(ink), dtype=torch.bool), cfg.canvases, cfg.px_per_unit)
        out.append(image[:, None].numpy())
    return out


def verify_vision(model: BimodalCoordinator, path: Path, images: Sequence[np.ndarray], units: str = "all") -> dict[str, dict[str, Any]]:
    """`model` as loaded from the checkpoint. The worst page of every canvas."""
    package, export, report = CoreMLFunctions(path, units), VisionExport(model).eval(), {}
    for image in images:
        with torch.no_grad():
            reference = dict(zip(MAPS, (m.numpy() for m in export(torch.from_numpy(image)))))
        name = f"h{image.shape[2]}_w{image.shape[3]}"
        result = compare(lambda: package.run(name, {"image": image}), reference)
        if name not in report or result["relative_error"] > report[name]["relative_error"]:
            report[name] = {**result, "load_ms": round(package.load_ms[name])}
    return report


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="the .mlpackage")
    p.add_argument("--no-convert", action="store_true", help="only verify an existing package")
    p.add_argument("--bundle", type=Path, help="add the package to this ONNX bundle of the same checkpoint")
    p.add_argument("--verify", action="store_true", help="compare with PyTorch on drawn pages (macOS only)")
    p.add_argument("--units", choices=COMPUTE_UNITS, default="all")
    p.add_argument("--zip", choices=("fp16", "int8"), help="with --bundle: write the release zip of this precision again, now with the package")
    args = p.parse_args(argv)
    if args.zip and not args.bundle:
        p.error("--zip needs --bundle")
    if args.bundle:
        require_same_checkpoint(args.bundle, MANIFEST_NAME, args.checkpoint)
    if not args.no_convert:
        export_vision(Coordinator(args.checkpoint, torch.device("cpu")).model, args.output)
    if args.verify:
        model = Coordinator(args.checkpoint, torch.device("cpu")).model
        report = verify_vision(model, args.output, page_images(model.cfg, 10), args.units)
        print(json.dumps(report, indent=2), flush=True)
        check(report, limit=0.02)
    if args.bundle:
        checks = vision_check(Coordinator(args.checkpoint, torch.device("cpu")).model)
        added = add_to_bundle(args.bundle, MANIFEST_NAME, "vision", args.output, checks)
        print(f"[coreml] {added}: {added.stat().st_size / 1e6:.1f} MB", flush=True)
        if args.zip:
            print(f"[coreml] {make_zip(args.bundle, args.zip)}", flush=True)


if __name__ == "__main__":
    main()
