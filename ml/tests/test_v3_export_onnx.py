"""CPU tests for the split ONNX export of InkTeX v3-family models and LatexPriorV4."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3 import export_onnx_v3 as ex  # noqa: E402
from v3.model_v3 import CHECKPOINT_FORMAT_V3, InkTeXV3Model, get_v3_config, load_v3_checkpoint  # noqa: E402
from v3.tokenizer_v3 import LatexTokenizerV3  # noqa: E402
from v4.latex_prior_v4 import LatexPriorV4, LatexPriorV4Config, pack_l2r_r2l_batch  # noqa: E402

STEPS = 14
LAYERS = 3


def make_batch(cfg, rows: int = 2, chunks: int = 40, width: int = 512, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    batch = {
        "images": torch.rand(rows, 2, 192, width, generator=g), "image_widths": torch.full((rows,), width),
        "chunk_points": torch.randn(rows, chunks, cfg.chunk_size, cfg.point_dim, generator=g),
        "chunk_point_mask": torch.zeros(rows, chunks, cfg.chunk_size, dtype=torch.bool),
        "chunk_meta": torch.randn(rows, chunks, cfg.chunk_meta_dim, generator=g),
        "chunk_mask": torch.zeros(rows, chunks, dtype=torch.bool),
    }
    if rows > 1:  # one shorter row, so that padding is exercised
        batch["image_widths"][1] = width // 2 - 7
        batch["chunk_mask"][1, chunks // 2 :] = True
        batch["chunk_point_mask"][1, chunks // 2 - 1, 5:] = True
    return batch


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A small model whose sizes differ from every preset, with all gates open, exported from its checkpoint file."""
    root = tmp_path_factory.mktemp("export_v3")
    torch.manual_seed(3)
    tok = LatexTokenizerV3.build(["x^2+1=y", r"\frac{a}{b}"], min_frequency=1)
    cfg = get_v3_config("inktex_v3_tiny", vocab_size=len(tok), decoder_layers=LAYERS, d_model=96, decoder_heads=6, stroke_layers=5, vision_fpn_dim=48)
    model = InkTeXV3Model(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate_" in name:
                p.fill_(0.7)
            elif name.endswith("film.weight"):
                p.normal_(std=0.3)
        model.decoder.token_embedding.weight.mul_(8.0)  # clear winners, so that tokens do not hang on rounding
        model.decoder.token_embedding.weight[cfg.eos_id] = 0.0
    ckpt = root / "student.pt"
    torch.save({"format": CHECKPOINT_FORMAT_V3, "model_config": cfg.to_dict(), "tokenizer": tok.to_dict(), "model_state_dict": model.state_dict()}, ckpt)
    model, tok, _ = load_v3_checkpoint(ckpt)
    lm = LatexPriorV4(LatexPriorV4Config(vocab_size=len(tok), max_seq_len=64, d_model=48, n_layers=2, n_heads=4, d_ff=96, rerank_layers=1, rerank_heads=4)).eval()
    out = root / "bundle"
    ex.export_bundle_v3(model, tok.to_dict(), out, fp16=True, int8=True, lm=lm)
    return model, lm, out, ckpt


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("mode", ["bimodal", "vision", "stroke"])
def test_greedy_matches_pytorch(exported, precision, mode):
    model, _, out, _ = exported
    rec = ex.OnnxRecognizerV3(out, precision)
    for seed, (rows, chunks, width) in enumerate([(2, 40, 512), (1, 128, 256), (3, 9, 768)]):  # none is the traced shape
        batch = make_batch(model.config, rows, chunks, width, seed)
        drop = {"bimodal": (), "vision": ("chunk",), "stroke": ("image",)}[mode]
        batch = {k: v for k, v in batch.items() if not k.startswith(tuple(drop) or ("-",))}
        ref = ex.torch_greedy(model, batch, STEPS)
        memory, mask, _ = model.encode(**batch)
        direct = model.decoder.decode_greedy_cached(memory, mask, bos_id=1, eos_id=3, pad_id=0, max_tokens=STEPS)
        assert ref["tokens"] == [ex.trim(r, 3) for r in direct.tolist()]
        trace: dict = {}
        tokens = rec.greedy(batch, max_tokens=STEPS, trace=trace)
        cmp = ex.compare_greedy(ref, tokens, trace["logits"])
        assert tokens == ref["tokens"] and cmp["finite"] and cmp["tokens_compared"] >= STEPS - 1
        assert cmp["max_abs_logit_diff"] < (1e-4 if precision == "fp32" else 0.1)


def test_writer_style_beams_and_multi_token_steps(exported):
    model, _, out, _ = exported
    cfg, beams = model.config, 3
    batch = make_batch(cfg)
    batch["writer_style"] = torch.randn(2, cfg.style_dim)
    rec = ex.OnnxRecognizerV3(out)
    enc = rec.encode(batch)
    assert enc["cross_k_0"].shape == (2, cfg.decoder_heads, enc["memory_mask"].shape[1], cfg.d_model // cfg.decoder_heads)
    ids = torch.randint(5, cfg.vocab_size, (2 * beams, 7))
    ids[:, 0] = cfg.bos_r2l_id
    with torch.no_grad():
        memory, mask, _ = model.encode(**batch)
        plain, _, _ = model.encode(**{**batch, "writer_style": None})
        assert not torch.allclose(memory, plain)
        full = model.decoder(ids, memory.repeat_interleave(beams, 0), mask.repeat_interleave(beams, 0)).numpy()
    first, cache = rec.step(ids[:, :3].numpy(), 0, rec.empty_cache(2 * beams), enc)
    second, cache = rec.step(ids[:, 3:4].numpy(), 3, cache, enc)
    third, cache = rec.step(ids[:, 4:].numpy(), 4, cache, enc)
    assert cache["past_k_0"].shape[2] == 7
    assert np.abs(np.concatenate([first, second, third], 1) - full).max() < 1e-4


def test_decoder_step_does_not_recompute_cross_keys(exported):
    import onnx

    model, _, out, _ = exported
    weights = {n: getattr(model.decoder.layers[0], n).weight.shape for n in ("cross_kv", "cross_q")}
    shapes = [tuple(sorted(i.dims)) for i in onnx.load(str(out / "decoder_step.onnx")).graph.initializer]
    assert shapes.count(tuple(sorted(weights["cross_kv"]))) == 0
    assert shapes.count(tuple(sorted(weights["cross_q"]))) == 3 * LAYERS  # cross_q, cross_out and self_out of every layer


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_lm_matches_pytorch(exported, precision):
    _, lm, out, _ = exported
    rng = np.random.default_rng(0)
    rec = ex.OnnxRecognizerV3(out, precision)
    for sizes in ([5, 1, 17, 0], [62], [30, 31]):
        for ids in pack_l2r_r2l_batch([rng.integers(5, lm.cfg.vocab_size, n).tolist() for n in sizes], max_seq_len=64):
            with torch.no_grad():
                ref = lm.encode_and_score_sequences(ids)
            got = rec.lm_scores(ids)
            for k in ex.LM_OUTPUTS:
                assert np.abs(got[k] - ref[k].numpy()).max() < (1e-4 if precision == "fp32" else 0.05), k


def test_fp16_keeps_positions_in_fp32_and_caches_in_fp16(exported):
    import onnx

    _, _, out, _ = exported
    enc = onnx.load(str(out / "encoder_fp16.onnx"))
    kinds = {v.name: v.type.tensor_type.elem_type for v in (*enc.graph.input, *enc.graph.output)}
    assert kinds["images"] == kinds["chunk_meta"] == onnx.TensorProto.FLOAT and kinds["cross_k_0"] == onnx.TensorProto.FLOAT16
    half, full = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT
    for graph in ("encoder", "decoder_step", "lm"):
        model = onnx.load(str(out / f"{graph}_fp16.onnx"))
        onnx.checker.check_model(model)
        to = {n.output[0]: n.attribute[0].i for n in model.graph.node if n.op_type == "Cast"}
        source = {o: n for n in model.graph.node for o in n.output}
        assert half in to.values()
        for node in model.graph.node:
            if node.op_type == "Cast" and to[node.output[0]] == full:
                assert to.get(node.input[0]) != half, f"{graph}: {node.name} reads a value that was rounded to FP16"
            if node.op_type in ("Sin", "Cos"):
                assert to.get(node.input[0]) != half and source[node.input[0]].op_type != "Cast", "an angle was rounded to FP16"
    assert (out / "encoder_fp16.onnx").stat().st_size < 0.62 * (out / "encoder.onnx").stat().st_size


def test_fp16_graphs_hold_only_values_that_fp16_hardware_can(exported):
    model, lm, out, _ = exported
    for graph in ("encoder", "decoder_step", "lm"):
        assert ex.fp16_problems(out / f"{graph}_fp16.onnx") == []
    ids = pack_l2r_r2l_batch([[7, 8, 9], [5] * 40], max_seq_len=64)[0]
    peaks = ex.fp16_peaks(out, [make_batch(model.config), make_batch(model.config, 1, 128, 256)], max_tokens=10, lm_ids=ids)
    assert set(peaks) == {"encoder", "decoder_step", "lm"}
    assert all(abs(ex.MASKED) <= p["value"] < ex.FP16_MAX / ex.FP16_HEADROOM for p in peaks.values()), peaks


def test_every_encoder_input_is_checked_for_large_values(exported):
    model, _, out, _ = exported
    calm, loud = make_batch(model.config), make_batch(model.config)
    loud["chunk_meta"] = loud["chunk_meta"] * 5000
    alone, both = (ex.fp16_peaks(out, b, max_tokens=3)["encoder"]["value"] for b in ([loud], [calm, loud]))
    assert both == alone > ex.fp16_peaks(out, [calm], max_tokens=3)["encoder"]["value"]


def test_manifest_and_verification(exported, tmp_path):
    import hashlib

    model, lm, out, ckpt = exported
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_config"]["decoder_layers"] == LAYERS and len(manifest["tokenizer"]["tokens"]) == model.config.vocab_size
    assert set(manifest["files"]) == {"fp32", "fp16", "int8"}
    for graphs in manifest["files"].values():
        assert set(graphs) == {"encoder", "decoder_step", "lm"}
        for meta in graphs.values():
            blob = (out / meta["file"]).read_bytes()
            assert b"stack_trace" not in blob and b"export_onnx" not in blob  # no local paths
            assert meta["bytes"] == len(blob) and meta["sha256"] == hashlib.sha256(blob).hexdigest()
    ids = pack_l2r_r2l_batch([[7, 8, 9]], max_seq_len=64)[0]
    report = ex.verify_bundle(model, out, [make_batch(model.config)], max_tokens=6, lm=lm, lm_ids=ids)
    ex.check_report(report)
    assert report["onnx_cpu"]["int8"]["finite"]
    report["onnx_cpu"]["fp16"]["tokens_match"] -= 1
    with pytest.raises(AssertionError, match="fp16.*token sequences differ"):
        ex.check_report(report)

    ex.main(["--checkpoint", str(ckpt), "--output", str(tmp_path / "cli"), "--verify", "--verify-count", "1"])
    cli = json.loads((tmp_path / "cli/manifest.json").read_text(encoding="utf-8"))
    assert cli["verification"]["onnx_cpu"]["fp32"]["tokens_match"] == 1 and set(cli["files"]) == {"fp32"}
