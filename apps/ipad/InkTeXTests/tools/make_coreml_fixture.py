"""Writes ../Fixtures/coreml_functions.zip: a tiny package in the format of `ml/v3/export_coreml_v3.py`, which does the work here.
Needs coremltools and PyTorch, on Linux or macOS."""

import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[4] / "ml"))
from v3.export_coreml_v3 import add_to_bundle, convert, filled, sampled  # noqa: E402


class Tiny(torch.nn.Module):
    def forward(self, x, count, hidden):
        return x * count + hidden[..., None], hidden * 1.0


specs = {
    "x": {"type": "float32", "shape": [2, 3, 5], "low": -1, "high": 1},
    "count": {"type": "int32", "shape": [1], "low": 3, "high": 3},
    "hidden": {"type": "float32", "shape": [2, 3], "ones_from": 4},
}
example = {name: torch.from_numpy(filled(spec)) for name, spec in specs.items()}
right = sampled(dict(zip(["y", "mask"], (out.numpy() for out in Tiny()(*example.values())))))
wrong = {**right, "y": {**right["y"], "values": (np.array(right["y"]["values"]) * 1.5).tolist()}}

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    convert(Tiny(), {"right": example, "right2": example, "wrong": example}, ["y", "mask"], folder / "tiny.mlpackage")
    (folder / "manifest.json").write_text(json.dumps({"files": {}}))
    checks = {name: {"inputs": specs, "outputs": outputs} for name, outputs in (("right", right), ("right2", right), ("wrong", wrong))}
    made = add_to_bundle(folder, "manifest.json", "tiny", folder / "tiny.mlpackage", checks)
    shutil.copy(made, HERE.parents[1] / "Fixtures" / "coreml_functions.zip")
