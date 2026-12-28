"""What keeps the exported graphs correct on hardware that really computes in FP16. CPU only, small random models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest
import timm
import torch
from torch import nn
import torch.nn.functional as F

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3 import export_coreml_v3 as cm  # noqa: E402
from v3 import export_onnx_v3 as ex  # noqa: E402
from v3.model_v3 import InkTeXV3Model, get_v3_config  # noqa: E402
from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator, in_blocks  # noqa: E402

HOT = 4182.0  # the largest value v4-Mini feeds into a LayerNorm


# --------------------------------------------------------------------------- Attention


@pytest.mark.parametrize("by_head", [False, True])
@pytest.mark.parametrize("mask", ["none", "bias", "bias_per_head", "causal"])
def test_export_attention_matches_pytorch(by_head, mask):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 6, n, 16) for n in (9, 9 if mask == "causal" else 11, 9 if mask == "causal" else 11))
    kwargs = {"none": {}, "causal": {"is_causal": True}}.get(mask)
    if kwargs is None:
        kwargs = {"attn_mask": torch.randn(2, 6 if mask == "bias_per_head" else 1, 9, 11)}
        kwargs["attn_mask"][..., 7:] = ex.MASKED
    want = F.scaled_dot_product_attention(q, k, v, **kwargs)
    with ex.ExportAttention(by_head=by_head):
        got = F.scaled_dot_product_attention(q, k, v, **kwargs)
    assert torch.allclose(got, want, atol=1e-5)


def test_hidden_positions_get_a_finite_bias_with_room_for_scores():
    hidden = torch.tensor([False, True])
    with ex.ExportAttention():
        bias = torch.zeros(2).masked_fill(hidden, float("-inf"))
        assert torch.zeros(2).masked_fill(hidden, 3.0).tolist() == [0, 3]
    assert bias.tolist() == [0, ex.MASKED]
    lowest = torch.tensor(ex.MASKED).half() - torch.tensor(5000.0).half()
    assert torch.isfinite(lowest) and lowest.exp() == 0


# --------------------------------------------------------------------------- Graph checks


def one_node_graph(path: Path, op: str, value: np.ndarray, x: np.ndarray) -> Path:
    onnx = pytest.importorskip("onnx")
    h, half = onnx.helper, onnx.TensorProto.FLOAT16
    graph = h.make_graph([h.make_node(op, ["x", "c"], ["y"])], "g", [h.make_tensor_value_info("x", half, x.shape)],
                         [h.make_tensor_value_info("y", half, None)], [onnx.numpy_helper.from_array(value, "c")])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10), str(path))
    return path


@pytest.mark.parametrize("value, bad", [(-np.inf, True), (-65504.0, True), (1e-6, True), (ex.MASKED, False), (1e-4, False), (0.0, False)])
def test_constants_that_fp16_hardware_cannot_hold_are_found(tmp_path, value, bad):
    path = one_node_graph(tmp_path / "g.onnx", "Add", np.array(value, np.float16), np.zeros(3, np.float16))
    assert bool(ex.fp16_problems(path)) == bad


def test_peak_sees_an_overflow_that_the_outputs_hide(tmp_path):
    pytest.importorskip("onnxruntime")
    x = np.array([300.0, -2.0], np.float16)
    path = one_node_graph(tmp_path / "g.onnx", "Mul", np.array(200.0, np.float16), x)
    assert ex.fp16_peak(path, [{"x": x}])["value"] == pytest.approx(60000, rel=1e-3)
    assert not ex.fp16_peak(path, [{"x": x * 2}])["value"] <= ex.FP16_MAX


# --------------------------------------------------------------------------- Norms


def native_layer_norm(x, shape, weight=None, bias=None, eps=1e-5):
    """LayerNorm the way FP16 hardware does it: every intermediate result is rounded to FP16. PyTorch's own keeps them in FP32."""
    d = x - x.mean(-1, keepdim=True)
    out = d / ((d * d).mean(-1, keepdim=True) + eps).sqrt()
    return out if weight is None else out * weight + bias


@pytest.mark.parametrize("scale", [1e-3, 1.0, 20.0, HOT])
def test_safe_layer_norm_works_in_native_fp16(monkeypatch, scale):
    torch.manual_seed(1)
    norm, x = nn.LayerNorm(384, eps=1e-6), torch.randn(5, 384)
    with torch.no_grad():
        norm.weight.normal_(1, 0.2)
        x = x / x.abs().max() * scale
        x[0] = 0
        want, safe, plain = norm(x), cm.SafeLayerNorm(norm), F.layer_norm(x, (384,), eps=1e-6)
        assert torch.allclose(safe(x), want, atol=0.02)
        monkeypatch.setattr(cm.F, "layer_norm", native_layer_norm)
        got = cm.SafeLayerNorm(nn.LayerNorm(384, eps=1e-6).half())(x.half())
        assert torch.isfinite(got).all() and got[0].abs().max() == 0
        assert torch.allclose(got.float(), plain, atol=0.05)
        if scale == HOT:  # the failure this is for: silent zeros
            assert native_layer_norm(x.half(), (384,))[1:].abs().max() == 0


@pytest.mark.parametrize("scale", [1.0, 50.0, 900.0])
def test_safe_response_norm_matches_timm(scale):
    from timm.layers.grn import GlobalResponseNorm

    torch.manual_seed(2)
    for channels_last, shape in ((True, (2, 6, 24, 32)), (False, (2, 32, 6, 24))):
        norm, x = GlobalResponseNorm(32, channels_last=channels_last), torch.randn(shape) * scale
        with torch.no_grad():
            norm.weight.normal_()
            norm.bias.normal_()
            want, safe = norm(x), cm.SafeResponseNorm(norm)
            assert (safe(x) - want).norm() < 1e-3 * want.norm()
            half = cm.SafeResponseNorm(norm.half())(x.half())
            assert torch.isfinite(half).all() and (half.float() - want).norm() < 0.02 * want.norm()


@pytest.mark.parametrize("channels", [80, 512, 1024])
def test_safe_layer_norm_keeps_its_scale_when_one_channel_dominates(channels):
    x = torch.randn(4, channels, generator=torch.Generator().manual_seed(6)) * 5
    x[:, 7] = HOT
    norm = nn.LayerNorm(channels, eps=1e-6)
    with torch.no_grad():
        assert (cm.SafeLayerNorm(norm)(x) - norm(x)).norm() < 0.005 * norm(x).norm()


def test_every_norm_of_a_backbone_is_replaced():
    torch.manual_seed(3)
    backbone = timm.create_model("convnextv2_atto", pretrained=False, features_only=True).eval()
    x = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        for name, p in backbone.named_parameters():
            if "grn" in name:
                p.normal_(std=0.3)
        want = backbone(x)
        count = cm.make_norms_safe(backbone)
        got = backbone(x)
    kinds = [type(m).__name__ for m in backbone.modules()]
    assert count == kinds.count("SafeLayerNorm") + kinds.count("SafeResponseNorm") > 20
    assert not {"LayerNorm", "LayerNorm2d", "GlobalResponseNorm"} & set(kinds)
    for a, b in zip(got, want):
        assert (a - b).norm() < 0.02 * b.norm()


# --------------------------------------------------------------------------- Blocks


@pytest.mark.parametrize("n", [0, 1, 5, 16, 41])
def test_blocks_cover_everything_once(n):
    x = torch.arange(n * 2.0).view(n, 2)
    assert torch.equal(in_blocks(lambda a, b: x[a:b], n, 16), x)


@pytest.mark.parametrize("groups", [2, 3, 30])
def test_relations_do_not_depend_on_blocks(groups):
    torch.manual_seed(4)
    cfg = BimodalConfig(d=32, layers=1, heads=2, vision_dim=16, backbone="convnext_atto", canvases=((64, 64),), px_per_unit=3.0, relations="many")
    model = BimodalCoordinator(cfg, pretrained=False).eval()
    n = 2 * groups
    low = torch.rand(n, 2) * 40
    pairs = torch.tensor([(a, b) for a in range(groups) for b in range(groups) if a != b])
    args = (torch.randn(n, 32), torch.cat([low, low + 2], 1), torch.arange(n) // 2, groups, pairs, torch.rand(n, 64, 2) * 40)
    with torch.no_grad():
        assert torch.allclose(model.relate(*args, blocks=16), model.relate(*args), atol=1e-5)


# --------------------------------------------------------------------------- Core ML


def test_encoder_converts_to_core_ml_with_one_function_per_size(tmp_path):
    """Converting needs coremltools on Linux or macOS. Running the result needs macOS."""
    ct = pytest.importorskip("coremltools")
    torch.manual_seed(5)
    cfg = get_v3_config("inktex_v3_tiny", vocab_size=20, decoder_layers=1, d_model=48, decoder_heads=6, stroke_layers=5, vision_fpn_dim=24)
    path = tmp_path / "encoder.mlpackage"
    cm.export_encoder(InkTeXV3Model(cfg).eval(), path, widths=(256, 512), chunks=(128,))
    description = ct.utils.load_spec(str(path)).description
    assert [f.name for f in description.functions] == ["w256_c128", "w512_c128"]
    assert [o.name for o in description.functions[0].output] == cm.encoder_outputs(1)
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    assert size < 1.3 * 2 * sum(p.numel() for p in InkTeXV3Model(cfg).parameters()), "the sizes must share their weights"


def test_bundle_lists_the_package_and_values_to_check_it(tmp_path):
    torch.manual_seed(7)
    cfg = get_v3_config("inktex_v3_tiny", vocab_size=20, decoder_layers=2, d_model=48, decoder_heads=6, stroke_layers=5, vision_fpn_dim=24)
    model = InkTeXV3Model(cfg).eval()
    values = cm.encoder_check(model, (256,), (128,))["w256_c128"]
    assert set(values["outputs"]) == set(cm.encoder_outputs(2)) and set(values["inputs"]) == set(cm.encoder_example(cfg, 256, 128))
    assert values["inputs"]["image_widths"]["low"] == 236 and cm.filled(values["inputs"]["image_widths"]).tolist() == [236]
    assert cm.filled(values["inputs"]["chunk_mask"]).sum() == 32
    assert cm.filled({"type": "float32", "shape": [2], "low": -1, "high": 1}).tolist() == pytest.approx([0.2360679, -0.5278641], abs=1e-6)
    k = values["outputs"]["cross_k_1"]
    assert len(k["at"]) == len(k["values"]) == cm.CHECK_VALUES and np.std(k["values"]) > 0

    (tmp_path / "a.mlpackage/Data").mkdir(parents=True)
    (tmp_path / "a.mlpackage/Data/w.bin").write_bytes(b"123")
    (tmp_path / "manifest.json").write_text(json.dumps({"tokens": ["\\α"], "files": {"fp16": {"encoder": {"file": "e.onnx"}}}}), encoding="utf-8")
    path = cm.add_to_bundle(tmp_path, "manifest.json", "encoder", tmp_path / "a.mlpackage", {"w256_c128": values})
    files = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert files["fp16"] == {"encoder": {"file": "e.onnx"}}
    assert files["coreml"]["encoder"] == {"file": "encoder_coreml.zip", "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert set(zipfile.ZipFile(path).namelist()) == {"check.json", "encoder.mlpackage/Data/w.bin"}


def test_a_package_of_another_checkpoint_is_refused(tmp_path):
    for name in ("a.pt", "b.pt"):
        (tmp_path / name).write_text(name)
    source = {"checkpoint": {"sha256": hashlib.sha256(b"a.pt").hexdigest()}}
    (tmp_path / "manifest.json").write_text(json.dumps({"source": source, "files": {}}), encoding="utf-8")
    cm.require_same_checkpoint(tmp_path, "manifest.json", tmp_path / "a.pt")
    with pytest.raises(ValueError, match="another checkpoint"):
        cm.main(["--checkpoint", str(tmp_path / "b.pt"), "--output", str(tmp_path / "x.mlpackage"), "--no-convert", "--bundle", str(tmp_path)])


def test_a_package_that_returns_zeros_is_refused():
    reference = {"k": np.ones((2, 3)), "v": np.ones((2, 3))}
    good = cm.compare(lambda: {k: v.astype(np.float16) for k, v in reference.items()}, reference, repeats=1)
    cm.check({"w": good}, limit=0.02)
    zeros = cm.compare(lambda: {"k": reference["k"], "v": np.zeros((2, 3))}, reference, repeats=1)
    assert zeros["zero"] == ["v"]
    broken = cm.compare(lambda: {"k": reference["k"], "v": np.full((2, 3), np.nan)}, reference, repeats=1)
    assert broken["relative_error"] == float("inf") and not broken["finite"]
    for report in ({"w": zeros}, {"w": broken}, {}):
        with pytest.raises(AssertionError):
            cm.check(report, limit=0.02)


def test_converting_never_replaces_a_folder_that_is_not_a_package(tmp_path):
    (tmp_path / "bundle.mlpackage").mkdir()
    (tmp_path / "bundle.mlpackage/encoder.onnx").write_text("keep")
    for path in (tmp_path, tmp_path / "bundle.mlpackage"):
        with pytest.raises(ValueError):
            cm.convert(nn.Identity(), {}, (), path)
    assert (tmp_path / "bundle.mlpackage/encoder.onnx").exists()
