"""Core CPU tests for InkTeX v3: tokenizer/standardizer, W=1536 raster, model (all modality modes, BF16,
grad checkpointing, KV-cached greedy + beam/R2L parity), AugmentV3Config, leak-free mini pack + load
roundtrip (including --realink-jsonl), 2-step train + resume, eval output, and checkpoint souping."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from torch.nn import functional as F

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v2.tokenizer_v2 import standardize_latex_v2  # noqa: E402
from v3 import pack_v3, train_v3  # noqa: E402
from v3.eval_v3 import evaluate_rows_v3, load_locked_val_v3, score_predictions_v3  # noqa: E402
from v3.model_v3 import (  # noqa: E402
    CHECKPOINT_FORMAT_V3,
    InkTeXV3Model,
    apply_rope_2d,
    get_v3_config,
    load_v3_checkpoint,
    rope_2d_tables,
)
from v3.shards_v3 import (  # noqa: E402
    AugmentV3Config,
    InkTeXV3EvalDataset,
    InkTeXV3ShardDataset,
    augment_raster_v3,
    augment_raw_strokes_v3,
    collate_v3_batch,
    elastic_warp_strokes,
    resolve_v3_shards,
)
from v3.tokenizer_v3 import (  # noqa: E402
    CORE_V3_ALLOWLIST,
    FORBIDDEN_V3_TOKENS,
    MAX_BODY_TOKENS_V3,
    MAX_SEQ_TOKENS_V3,
    SPECIAL_TOKENS_V3,
    STEM_RECOVERED_V3,
    LatexTokenizerV3,
    standardize_latex_v3,
)
from v3.vision_raster_v3 import (  # noqa: E402
    STRIP_HEIGHT_V3,
    WIDTH_BUCKETS_V3,
    normalize_offline_image_to_strip_v3,
    render_strokes_to_strip_v3,
    strip_to_array,
)

NO_DROP = dict(stroke_dropout=0.0, stroke_drop_path=0.0, vision_dropout=0.0, vision_drop_path=0.0,
               fusion_dropout=0.0, decoder_dropout=0.0)


# --------------------------------------------------------------------------- helpers


def glyph_strokes(seed: int, glyphs: int = 3) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    strokes = []
    for glyph in range(glyphs):
        for _ in range(int(rng.integers(1, 3))):
            t = np.linspace(0, 1, int(rng.integers(12, 30)))
            phase, freq = rng.uniform(0, 6.28), rng.uniform(1, 3)
            x = glyph * 120 + 20 + 60 * t + 15 * np.sin(freq * 6.28 * t + phase)
            y = 100 + 60 * np.cos(freq * 3.14 * t + phase) + rng.normal(0, 1.5, len(t))
            strokes.append(np.stack([x, y], axis=1))
    return strokes


def canonical_record(sample_id: str, split: str, latex: str, strokes, *, writer: str | None = None,
                     synthetic: bool = False, metadata: dict | None = None) -> dict:
    clock, out = 0.0, []
    for index, stroke in enumerate(strokes):
        pts = []
        for x, y in stroke:
            pts.append({"x": float(x), "y": float(y), "time": clock})
            clock += 12.0
        clock += 150.0
        out.append({"id": index, "points": pts})
    return {"schemaVersion": "stroke-latex-v1", "id": sample_id, "originalId": sample_id, "source": "external",
            "sourceDataset": "crohme", "split": split, "synthetic": synthetic, "writerId": writer, "latex": latex,
            "latexOriginal": latex, "latexNormalized": latex, "strokes": out, "metadata": metadata or {}}


def write_inkml(path: Path, label: str, strokes, split: str, creation: str = "human") -> None:
    clock, traces = 0.0, []
    for index, stroke in enumerate(strokes):
        vals = []
        for x, y in stroke:
            vals.append(f"{x:.2f} {y:.2f} {clock:.1f}")
            clock += 10.0
        clock += 200.0
        traces.append(f'<trace id="{index}">{",".join(vals)}</trace>')
    esc = label.replace("&", "&amp;").replace("<", "&lt;")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML">'
        f'<annotation type="label">{esc}</annotation><annotation type="normalizedLabel">{esc}</annotation>'
        f'<annotation type="splitTagOriginal">{split}</annotation>'
        f'<annotation type="inkCreationMethod">{creation}</annotation>'
        f'<annotation type="sampleId">{path.stem}</annotation>'
        '<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/>'
        '<channel name="T" type="decimal"/></traceFormat>' + "".join(traces) + "</ink>",
        encoding="utf-8")


def handwriting_image(seed: int, glyphs: int | None = None) -> Image.Image:
    rng = np.random.default_rng(seed)
    n = glyphs or int(rng.integers(3, 7))
    img = Image.new("L", (40 + 45 * n, int(rng.integers(60, 90))), 235)
    draw = ImageDraw.Draw(img)
    for g in range(n):
        x0 = 15 + g * 45
        pts = [(x0 + float(rng.uniform(0, 35)), float(rng.uniform(10, img.height - 10))) for _ in range(4)]
        draw.line(pts, fill=25, width=3)
    return img


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def tiny_model(vocab: int = 64, **over) -> InkTeXV3Model:
    torch.manual_seed(0)
    return InkTeXV3Model(get_v3_config("inktex_v3_tiny", vocab_size=vocab, **over))


def tiny_inputs(bsz: int = 2, n_chunks: int = 128, width: int = 512, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ck = torch.zeros(bsz, n_chunks, dtype=torch.bool)
    ck[-1, n_chunks // 2:] = True
    return {
        "images": torch.rand(bsz, 2, STRIP_HEIGHT_V3, width, generator=g),
        "image_widths": torch.tensor([width] + [width // 2] * (bsz - 1)),
        "chunk_points": torch.randn(bsz, n_chunks, 8, 20, generator=g),
        "chunk_point_mask": torch.zeros(bsz, n_chunks, 8, dtype=torch.bool),
        "chunk_meta": torch.randn(bsz, n_chunks, 10, generator=g),
        "chunk_mask": ck,
    }


# --------------------------------------------------------------------------- tokenizer / standardizer


def test_standardizer_v3_preserves_stem_tokens_and_rejects_dead_aliases():
    cases = {
        r"a\cdots b": r"a\cdots b",
        r"A\Longrightarrow B": r"A\Longrightarrow B",
        r"A\Longleftrightarrow B": r"A\Longleftrightarrow B",
        r"\bar{x}+\widetilde{y}+\widehat{z}+\ddot{q}": r"\bar{x}+\widetilde{y}+\widehat{z}+\ddot{q}",
        r"\binom{n}{k}": r"\binom{n}{k}",
        r"\Pr(A)\arg z\dim V\ker f\deg p": r"\Pr(A)\arg z\dim V\ker f\deg p",
        r"\mathcal{L}\mathbf{v}\ell": r"\mathcal{L}\mathbf{v}\ell",
        r"A\setminus B\parallel C": r"A\setminus B\parallel C",
        r"\Im z+\Re z": r"\Im z+\Re z",
        r"\underline{x}+\boxed{y}": r"\underline{x}+\boxed{y}",
        r"\begin{bmatrix}a&b\\c&d\end{bmatrix}": r"\begin{bmatrix}a&b\\c&d\end{bmatrix}",
        r"f=\begin{cases}1&x>0\\0&x\leq 0\end{cases}": r"f=\begin{cases}1&x>0\\0&x\leq0\end{cases}",
        r"A\Leftarrow B": r"A\Leftarrow B",
        r"\left( x \right)": "(x)",            # dead sizing wrappers vanish
        r"\dfrac{1}{2}": r"\frac{1}{2}",        # dead aliases canonicalize
        r"x \le y": r"x\leq y",
        r"\cdotsx": None,                        # an unknown longer control word is not \cdots
    }
    for raw, want in cases.items():
        got = standardize_latex_v3(raw)
        if want is None:
            assert got is None or r"\cdots" not in tokenize_latex(got)
        else:
            assert got == want, (raw, got)
            assert not set(tokenize_latex(got)) & FORBIDDEN_V3_TOKENS
    # v2 folds the very same tokens away; v3 keeps them distinct
    assert standardize_latex_v2(r"a\cdots b") == r"a\ldots b"
    assert standardize_latex_v3(r"a\ldots b") == r"a\ldots b"
    long_label = "+".join(["x"] * 200)  # 399 tokens
    assert standardize_latex_v3(long_label) is None
    assert standardize_latex_v3("+".join(["x"] * 127)) is not None  # 253 tokens <= 254
    assert MAX_SEQ_TOKENS_V3 == MAX_BODY_TOKENS_V3 + 2 == 256
    assert FORBIDDEN_V3_TOKENS == frozenset({r"\left", r"\right", r"\to", r"\dfrac", r"\tfrac", r"\le", r"\ge",
                                             r"\ne", r"\cdotp", r"\limits", r"\nolimits", r"\displaystyle",
                                             r"\textstyle"})


def test_tokenizer_v3_build_ids_roundtrip_and_save_load(tmp_path: Path):
    labels = [standardize_latex_v3(x) for x in (r"\frac{a}{b}+\cdots", r"\alpha^{2}", r"\mathfrak{g}", r"\mathfrak{h}",
                                                r"\mathfrak{k}", r"\wp")] * 1
    labels = [x for x in labels if x]
    tok = LatexTokenizerV3.build(labels * 3, min_frequency=3)
    assert tuple(tok.tokens[:5]) == SPECIAL_TOKENS_V3
    assert (tok.pad_id, tok.bos_l2r_id, tok.bos_r2l_id, tok.eos_id, tok.unk_id) == (0, 1, 2, 3, 4)
    assert all(t in tok.token_to_id for t in STEM_RECOVERED_V3)
    assert all(t in tok.token_to_id for t in CORE_V3_ALLOWLIST)
    assert r"\mathfrak" in tok.token_to_id          # frequency-admitted (3 labels x 3)
    assert not any(t in tok.token_to_id for t in FORBIDDEN_V3_TOKENS)
    rare = LatexTokenizerV3.build(labels, min_frequency=3)
    assert r"\wp" not in rare.token_to_id           # seen once -> below min_frequency
    capped = LatexTokenizerV3.build(labels * 3, min_frequency=1, max_size=len(rare))
    assert len(capped) == len(rare)
    # Tiered: core (handwritten) tokens are never capped; the printed tail only fills leftover room.
    tail = [r"\footnote{a}"] * 50 + [r"\Large x"] * 40 + [r"\oint x"] * 2
    tiered = LatexTokenizerV3.build(labels * 3, min_frequency=3, max_size=len(tok) + 1, tail_labels=tail,
                                    tail_min_frequency=10)
    assert set(tok.tokens) <= set(tiered.tokens) and len(tiered) == len(tok) + 1
    assert r"\footnote" in tiered.token_to_id and r"\Large" not in tiered.token_to_id
    tight = LatexTokenizerV3.build(labels * 3, min_frequency=3, max_size=10, tail_labels=tail)
    assert set(tok.tokens) <= set(tight.tokens) and r"\footnote" not in tight.token_to_id

    lab = r"\frac{a}{b}+\cdots"
    l2r, r2l = tok.encode_l2r(lab), tok.encode_r2l(lab)
    assert l2r[0] == 1 and r2l[0] == 2 and l2r[-1] == r2l[-1] == 3
    assert tok.decode(l2r[1:]) == lab and tok.decode(r2l[1:], is_r2l=True) == lab
    assert tok.has_unk(r"\heartsuit") and tok.oov_tokens(r"x\heartsuit") == [r"\heartsuit"]

    path = tmp_path / "tokenizer_v3.json"
    tok.save(path)
    again = LatexTokenizerV3.load(path)
    assert again.tokens == tok.tokens and again.to_dict()["format"] == "inktex-tokenizer-v3"
    bad = tok.to_dict()
    bad["tokens"] = ["<PAD>", "<BOS>", *bad["tokens"][2:]]
    with pytest.raises(ValueError):
        LatexTokenizerV3.from_dict(bad)


# --------------------------------------------------------------------------- raster


def test_raster_v3_supports_w1536_and_keeps_glyph_height():
    short = render_strokes_to_strip_v3(glyph_strokes(1, glyphs=3))
    assert short.image.size[1] == STRIP_HEIGHT_V3 and short.bucket_width in WIDTH_BUCKETS_V3
    assert short.bucket_width <= 512 and not short.width_constrained

    long_ink = glyph_strokes(2, glyphs=36)  # ~36 glyphs: needs >1024px at 40px glyph height
    strip = render_strokes_to_strip_v3(long_ink)
    assert strip.bucket_width == 1536 and strip.image.size == (1536, STRIP_HEIGHT_V3)
    assert 1024 < strip.image_width <= 1536
    arr = strip_to_array(strip)
    assert arr.shape == (2, STRIP_HEIGHT_V3, 1536)
    assert np.array_equal(arr[1] > 0, arr[0] > 0)  # order channel exactly on ink

    huge = render_strokes_to_strip_v3(glyph_strokes(3, glyphs=90))
    assert huge.bucket_width == 1536 and huge.width_constrained

    img = handwriting_image(5, glyphs=40)
    off = normalize_offline_image_to_strip_v3(img)
    assert off.bucket_width in WIDTH_BUCKETS_V3 and off.image.size[1] == STRIP_HEIGHT_V3
    assert np.asarray(off.image.getchannel("A")).max() == 0  # no stroke order offline


# --------------------------------------------------------------------------- model


def test_model_v3_presets_and_rope():
    cfg = get_v3_config("inktex_v3_125m", vocab_size=420, vision_pretrained=False)
    assert (cfg.stroke_layers, cfg.stroke_dim, cfg.stroke_heads, cfg.stroke_ffn_dim) == (14, 576, 9, 1536)
    assert cfg.film_layers == (6, 9, 13) and cfg.lora_layers == (10, 11, 12, 13) and cfg.lora_rank == 8
    assert (cfg.d_model, cfg.decoder_layers, cfg.decoder_heads, cfg.fusion_layers, cfg.vision_global_layers) == (512, 6, 8, 2, 2)
    assert cfg.vision_backbone == "convnextv2_tiny.fcmae_ft_in22k_in1k_384" and cfg.vision_max_width == 1536
    assert get_v3_config("inktex_v3_base_170m").vision_backbone.startswith("convnextv2_base")
    assert get_v3_config("inktex_v3_tiny", vocab_size=10, film_layers=[1]).film_layers == (1,)
    with pytest.raises(ValueError):
        get_v3_config("inktex_v3_tiny", film_layers=(9,))

    # 2D RoPE: q.k depends only on the (row, col) offset
    h, w, hd = 4, 6, 16
    cos, sin = rope_2d_tables(h, w, hd, torch.device("cpu"))
    q, k = torch.randn(hd), torch.randn(hd)
    def score(i: int, j: int) -> float:
        qi = apply_rope_2d(q.expand(1, 1, h * w, hd).clone(), cos, sin)[0, 0, i]
        kj = apply_rope_2d(k.expand(1, 1, h * w, hd).clone(), cos, sin)[0, 0, j]
        return float(qi @ kj)
    idx = lambda r, c: c * h + r  # noqa: E731  (column-major)
    assert score(idx(0, 0), idx(1, 2)) == pytest.approx(score(idx(2, 3), idx(3, 5)), abs=1e-4)
    assert score(idx(0, 0), idx(1, 2)) != pytest.approx(score(idx(0, 0), idx(2, 1)), abs=1e-3)


def test_model_v3_forward_backward_all_modality_modes():
    model = tiny_model()
    model.train()
    inputs = tiny_inputs()
    toks = torch.randint(5, 64, (2, 13))
    for mode in ("stroke", "vision", "bimodal", "auto"):
        model.zero_grad(set_to_none=True)
        out = model(toks[:, :-1], None, toks[:, :-1], None, modality_mode=mode, **inputs)
        assert out["logits"].shape == (2, 12, 64) and out["r2l_logits"].shape == (2, 12, 64)
        loss = F.cross_entropy(out["logits"].flatten(0, 1), toks[:, 1:].flatten()) + out["r2l_logits"].mean()
        loss.backward()
        stroke_g = model.stroke_encoder.blocks[0].ffn.w12.weight.grad
        vision_g = model.vision_encoder.global_blocks[0].qkv.weight.grad
        assert (stroke_g is not None) == (mode != "vision")
        assert (vision_g is not None) == (mode != "stroke")
        assert model.decoder.token_embedding.weight.grad is not None
        if mode in ("bimodal", "auto"):
            aux = out["aux"]
            assert aux["undropped_both"].all() and aux["stroke_mem"] is not None and aux["vision_mem"] is not None
    with pytest.raises(ValueError):
        model.encode(chunk_points=inputs["chunk_points"], chunk_meta=inputs["chunk_meta"],
                     chunk_mask=inputs["chunk_mask"], modality_mode="bimodal")
    # Zero-init fusion gates: bimodal stroke memory == stroke-only memory at init.
    model.eval()
    with torch.no_grad():
        s_only, s_mask, _ = model.encode(modality_mode="stroke", **inputs)
        both, _, _ = model.encode(modality_mode="bimodal", **inputs)
    n_s = s_only.shape[1]
    assert torch.allclose(both[:, :n_s].masked_fill(s_mask[..., None], 0), s_only.masked_fill(s_mask[..., None], 0), atol=1e-6)


def test_absent_modality_is_exact_noop_even_with_open_gates():
    model = tiny_model()
    with torch.no_grad():
        for layer in model.fusion.blocks:
            for blk in (layer.s2v, layer.v2s):
                blk.gate_attn.fill_(1.0)
                blk.gate_ffn.fill_(1.0)
    model.eval()
    inputs = tiny_inputs()
    inputs["image_widths"] = torch.tensor([512, 0])  # row 1: image absent in a mixed batch
    with torch.no_grad():
        mem, mask, _ = model.encode(modality_mode="auto", **inputs)
        s_only, s_mask, _ = model.encode(modality_mode="stroke", **inputs)
    n_s = s_only.shape[1]
    assert mask[1, n_s:].all()
    keep = ~s_mask[1]
    assert torch.allclose(mem[1, :n_s][keep], s_only[1][keep], atol=1e-6)
    assert not torch.allclose(mem[0, :n_s][~s_mask[0]], s_only[0][~s_mask[0]], atol=1e-4)  # row 0 is fused


def test_grad_checkpointing_parity_and_bf16_autocast():
    torch.manual_seed(0)
    base = tiny_model(**NO_DROP)
    ckpt = copy.deepcopy(base)
    ckpt.set_grad_checkpointing(True)
    assert ckpt.stroke_encoder.grad_checkpointing and ckpt.decoder.grad_checkpointing and ckpt.fusion.grad_checkpointing
    inputs = tiny_inputs()
    toks = torch.randint(5, 64, (2, 11))
    grads = []
    for m in (base, ckpt):
        m.train()
        out = m(toks[:, :-1], None, modality_mode="auto", **inputs)
        F.cross_entropy(out["logits"].flatten(0, 1), toks[:, 1:].flatten()).backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) > 50
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-5, rtol=1e-4), n

    ckpt.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = ckpt(toks[:, :-1], None, toks[:, :-1], None, modality_mode="bimodal", **inputs)
        loss = F.cross_entropy(out["logits"].float().flatten(0, 1), toks[:, 1:].flatten())
    assert out["logits"].dtype == torch.bfloat16 and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in ckpt.parameters() if p.grad is not None)


def _naive_greedy(model: InkTeXV3Model, mem, mask, max_tokens: int) -> torch.Tensor:
    cur = torch.full((mem.shape[0], 1), 1, dtype=torch.long)
    outs = []
    fin = torch.zeros(mem.shape[0], dtype=torch.bool)
    for _ in range(max_tokens - 1):
        nxt = model.decoder(cur, mem, mask)[:, -1].argmax(-1).masked_fill(fin, 0)
        outs.append(nxt)
        fin |= nxt.eq(3)
        if fin.all():
            break
        cur = torch.cat([cur, nxt[:, None]], 1)
    return torch.stack(outs, 1)


def test_kv_cached_greedy_and_beam_r2l_parity():
    model = tiny_model(**NO_DROP)
    model.eval()
    with torch.no_grad():  # sharpen logits so decoding is non-trivial
        model.decoder.token_embedding.weight.mul_(20.0)
    inputs = tiny_inputs(bsz=3)
    with torch.no_grad():
        mem, mask, _ = model.encode(modality_mode="auto", **inputs)
    cached = model.decoder.decode_greedy_cached(mem, mask, bos_id=1, eos_id=3, pad_id=0, max_tokens=24)
    naive = _naive_greedy(model, mem, mask, 24)
    assert torch.equal(cached, naive)

    beam1 = model.decoder.decode_beam_cached(mem, mask, beam_size=1, max_tokens=24)
    for row, ref in zip(beam1["best_tokens"], cached.tolist()):
        assert row[: len(ref)] == ref[: len(row)]

    beam = model.decoder.decode_beam_cached(mem, mask, beam_size=4, max_tokens=16, r2l_alpha=0.0)
    beam_r2l = model.decoder.decode_beam_cached(mem, mask, beam_size=4, max_tokens=16, r2l_alpha=0.5)
    assert len(beam["beam_tokens"]) == 3 and all(len(b) == 4 for b in beam["beam_tokens"])
    assert beam["l2r_top1_tokens"] == beam_r2l["l2r_top1_tokens"]
    # Every R2L-reranked hypothesis set is the same L2R beam, only re-ordered.
    for a, b in zip(beam["beam_tokens"], beam_r2l["beam_tokens"]):
        assert sorted(map(tuple, a)) == sorted(map(tuple, b))
    # R2L scores equal an explicit teacher-forced reverse pass.
    body = [7, 9, 11]
    got = model.decoder.score_r2l([body], mem[:1], mask[:1], length_penalty=0.0)
    seq_in = torch.tensor([[2, 11, 9, 7]])
    with torch.no_grad():
        lp = F.log_softmax(model.decoder(seq_in, mem[:1], mask[:1]).float(), -1)[0]
    want = sum(float(lp[i, t]) for i, t in enumerate([11, 9, 7, 3]))
    assert float(got[0]) == pytest.approx(want, abs=1e-4)


# --------------------------------------------------------------------------- augmentation


def test_augment_v3_elastic_warp_and_config():
    strokes = glyph_strokes(11, glyphs=5)
    rng = np.random.default_rng(0)
    warped = elastic_warp_strokes(strokes, rng, alpha=0.05, waves=3)
    assert [len(s) for s in warped] == [len(s) for s in strokes]
    disp = np.concatenate([w - s for w, s in zip(warped, strokes)])
    mags = np.linalg.norm(disp, axis=1)
    from v2.ink_preprocess import estimate_glyph_scale
    h = estimate_glyph_scale(strokes)
    assert mags.max() > 1e-3 * h and mags.max() <= 0.05 * h * 2 * np.sqrt(2) + 1e-9
    # smooth field: Lipschitz-bounded by sum(amp * k) per axis (glyphs bend, never shatter)
    amp = 0.05 * h / np.sqrt(3)
    lipschitz = np.sqrt(2) * 3 * amp * 2 * np.pi / (1.5 * h)
    for s, w in zip(strokes, warped):
        d_disp = np.linalg.norm(np.diff(w - s, axis=0), axis=1)
        d_pos = np.linalg.norm(np.diff(s, axis=0), axis=1)
        assert np.all(d_disp <= lipschitz * d_pos + 1e-9)
    assert all(np.array_equal(a, b) for a, b in zip(elastic_warp_strokes(strokes, np.random.default_rng(3)),
                                                    elastic_warp_strokes(strokes, np.random.default_rng(3))))

    cfg = AugmentV3Config.from_dict({"elastic_prob": 1.0, "aspect_jitter": [0.8, 1.2], "stroke_order_swap_prob": 0.1})
    assert cfg.aspect_jitter == (0.8, 1.2) and cfg.stroke_order_swap_prob == 0.1
    assert AugmentV3Config().stroke_order_swap_prob == 0.10
    with pytest.raises(ValueError):
        AugmentV3Config.from_dict({"elastik": 1.0})
    times = [np.arange(len(s), dtype=np.float64) for s in strokes]
    a1 = augment_raw_strokes_v3(strokes, times, np.random.default_rng(7), cfg)
    a2 = augment_raw_strokes_v3(strokes, times, np.random.default_rng(7), cfg)
    assert len(a1[0]) == len(strokes) and all(np.array_equal(x, y) for x, y in zip(a1[0], a2[0]))
    assert sum(len(s) for s in a1[0]) == sum(len(s) for s in strokes)
    order_only = AugmentV3Config(elastic_prob=0.0, rotation_degrees=0.0, slant_degrees=0.0, aspect_jitter=(1.0, 1.0),
                                 stroke_shift=0.0, stroke_reverse_prob=0.0)
    def reordered(seed: int) -> bool:
        got, _ = augment_raw_strokes_v3(strokes, None, np.random.default_rng(seed), order_only)
        return not all(a.shape == b.shape and np.allclose(a, b) for a, b in zip(got, strokes))
    swaps = sum(reordered(i) for i in range(400))
    assert 20 <= swaps <= 65  # adjacent-pair swap with p=0.10
    arr = strip_to_array(render_strokes_to_strip_v3(strokes))
    out = augment_raster_v3(arr, arr.shape[-1], np.random.default_rng(1), AugmentV3Config(blur_prob=1.0), allow_band_mask=False)
    assert out.shape == arr.shape and out.dtype == np.uint8 and np.all((out[1] > 0) <= (out[0] > 0))


# --------------------------------------------------------------------------- mini pack


TRAIN_LABELS = [r"x+1", r"\bar{x}+\cdots", r"\binom{n}{k}", r"a^{2}+b^{2}", r"\frac{1}{2}", r"A\Longrightarrow B",
                r"\mathcal{L}", r"\ell+1", r"y=2x", r"z_{1}", r"\gamma r", r"u\setminus v"]
LONG_LABEL = "+".join("abcdefghijklmnopqrs")  # 37 tokens / 19 glyph groups


@pytest.fixture(scope="module")
def mini_pack(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("v3pack")
    data = root / "data"
    crohme, mw, hwrt, hme, unimer = data / "crohme", data / "mw", data / "hwrt", data / "hme", data / "unimer"
    test_ink = {i: glyph_strokes(1000 + i) for i in range(4)}
    write_jsonl(crohme / "test.jsonl", [canonical_record(f"crohme23/CROHME2019_test/t{i}", "test", TRAIN_LABELS[i],
                                                         test_ink[i], writer=f"wt{i}") for i in range(4)])
    write_jsonl(crohme / "validation.jsonl", [canonical_record(f"crohme23/val/v{i}", "val", TRAIN_LABELS[i + 2],
                                                               glyph_strokes(2000 + i), writer=f"wv{i}") for i in range(4)])
    train_rows = [canonical_record(f"crohme23/train/r{i}", "train", TRAIN_LABELS[i % len(TRAIN_LABELS)],
                                   glyph_strokes(3000 + i), writer=f"w{i % 3}") for i in range(14)]
    train_rows.append(canonical_record("crohme23/train/long", "train", LONG_LABEL, glyph_strokes(3999, glyphs=38), writer="w0"))
    train_rows.append(canonical_record("crohme23/train/leak_writer", "train", "x+1", glyph_strokes(3998), writer="wt0"))
    train_rows.append(canonical_record("crohme23/train/leak_ink", "train", TRAIN_LABELS[1], test_ink[1], writer="w1"))
    write_jsonl(crohme / "train.jsonl", train_rows)
    for split, n, creation in (("train", 10, "human"), ("test", 3, "human"), ("valid", 4, "human"), ("synthetic", 6, "synthetic")):
        for i in range(n):
            write_inkml(mw / split / f"{split}{i:03d}.inkml", TRAIN_LABELS[(i + 3) % len(TRAIN_LABELS)],
                        glyph_strokes(4000 + 100 * len(split) + i), split, creation)
    write_jsonl(hwrt / "train.jsonl", [canonical_record(f"hwrt:{i}", "train", sym, glyph_strokes(5000 + i, glyphs=1),
                                                        writer=f"h{i}") for i, sym in enumerate([r"\ell", r"\wp", r"\Im", "x"])])
    hme_rows = []
    for i in range(10):
        split = "train" if i < 7 else "val"
        rel = f"images/{split}_{i}.png"
        (hme / "images").mkdir(parents=True, exist_ok=True)
        handwriting_image(6000 + i, glyphs=(40 if i == 0 else None)).save(hme / rel)
        hme_rows.append({"id": f"hme100k:{i}", "image": rel, "latex": TRAIN_LABELS[i % len(TRAIN_LABELS)], "split": split})
    write_jsonl(hme / "examples.jsonl", hme_rows)
    uni_rows = []
    for i in range(4):
        rel = f"images/u{i}.png"
        (unimer / "images").mkdir(parents=True, exist_ok=True)
        handwriting_image(7000 + i).save(unimer / rel)
        uni_rows.append({"id": f"unimer:{i}", "image": rel, "latex": r"\Pr(A)+\ker f" if i % 2 else r"\dim V", "split": "train",
                         "source": "printed"})
    write_jsonl(unimer / "examples.jsonl", uni_rows)
    realink = data / "realink.jsonl"
    write_jsonl(realink, [
        canonical_record("inkstitch:ok0", "train", r"\widehat{x}+1", glyph_strokes(8000), writer="inkstitch_w:0", synthetic=True),
        canonical_record("inkstitch:ok1", "train", r"\ddot{y}", glyph_strokes(8001), writer="inkstitch_w:1", synthetic=True),
        canonical_record("inkstitch:pending", "pending_verification", "x", glyph_strokes(8002), synthetic=True),
        canonical_record("inkstitch:leak_ink", "train", TRAIN_LABELS[2], test_ink[2], writer="inkstitch_w:2", synthetic=True),
        canonical_record("inkstitch:leak_donor", "train", "q+1", glyph_strokes(8003), writer="inkstitch_w:3", synthetic=True,
                         metadata={"donorWriterIds": ["crohme:wt3"]}),
    ])
    out = root / "shards"
    manifest = pack_v3.main([
        "--output", str(out), "--crohme", str(crohme), "--mathwriting", str(mw), "--hwrt", str(hwrt),
        "--hme100k", str(hme), "--unimer", str(unimer), "--realink-jsonl", str(realink),
        "--workers", "1", "--smoke", "--seed", "7",
    ])
    return {"root": root, "out": out, "manifest": manifest, "test_ink": test_ink}


def test_mini_pack_is_leak_free_and_roundtrips(mini_pack):
    out, manifest = mini_pack["out"], mini_pack["manifest"]
    assert manifest["format"] == "inktex-shards-v3" and manifest["width_buckets"][-1] == 1536
    stages = manifest["stages"]
    assert set(stages) == {"train_online_human", "train_online_mw_synth", "train_offline", "train_realink",
                           "val_crohme", "val_mw"}
    human = stages["train_online_human"]
    dropped = human["dropped_by_reason"]
    assert dropped.get("crohme_train:leak:reserved_writer") == 1
    assert dropped.get("crohme_train:leak:latex_ink_hash", 0) + dropped.get("crohme_train:leak:ink_hash", 0) == 1
    assert human["accepted_by_source"]["hwrt_train"] == 4     # incl. \wp / \Im rows v2 dropped as OOV
    assert human["oov_samples"] == 0
    real = stages["train_realink"]
    assert real["samples"] == 2 and real["accepted_by_source"] == {"realink": 2}
    assert real["dropped_by_reason"].get("realink:leak:donor_writer") == 1
    assert sum(v for k, v in real["dropped_by_reason"].items() if "ink_hash" in k) == 1
    assert stages["train_online_mw_synth"]["accepted_by_source"] == {"mathwriting_synthetic": 6}
    assert stages["train_offline"]["accepted_by_source"]["unimer_printed"] == 4
    assert stages["val_crohme"]["samples"] == 4 and stages["val_mw"]["samples"] == 4
    audit = json.loads((out / "audit_report_v3.json").read_text(encoding="utf-8"))
    assert audit["deny_indices"]["train"]["counts"]["crohme_test"] == 4

    tok = LatexTokenizerV3.load(out / "tokenizer_v3.json")
    for t in (r"\bar", r"\cdots", r"\binom", r"\Longrightarrow", r"\ell", r"\setminus", r"\Pr", r"\ker", r"\dim"):
        assert t in tok.token_to_id

    # Every packed train id is disjoint from the holdouts, and the long expression hit W=1536.
    ids, widths = set(), []
    for split in ("train_online_human", "train_online_mw_synth", "train_offline", "train_realink"):
        ds = InkTeXV3EvalDataset(out, split, tok, need_vision=True, need_strokes=True)
        ids |= {m["id"] for m in ds.metas}
        widths += [m["bucket_width"] for m in ds.metas]
    assert not ids & {f"crohme23/CROHME2019_test/t{i}" for i in range(4)}
    assert "inkstitch:pending" not in ids and "inkstitch:ok0" in ids
    assert 1536 in widths

    # Streaming loader roundtrip in every modality, then collate up to W=1536.
    for need_vision, need_strokes in ((False, True), (True, False), (True, True)):
        ds = InkTeXV3ShardDataset(out, "train_online_human", tok, need_vision=need_vision, need_strokes=need_strokes,
                                  train=True, shuffle_buffer=4, augment=AugmentV3Config(elastic_prob=1.0, blur_prob=1.0))
        samples = list(ds)
        assert len(samples) == human["samples"]
        batch = collate_v3_batch(samples, pad_id=tok.pad_id)
        assert (batch["chunk_points"] is not None) == need_strokes and (batch["images"] is not None) == need_vision
        if need_vision:
            assert batch["images"].shape[-1] == 1536 and batch["images"].shape[2] == STRIP_HEIGHT_V3
        for s in samples:
            assert tok.decode(s["l2r_tokens"].tolist()[1:]) == s["normalized_latex"]
    off = list(InkTeXV3ShardDataset(out, "train_offline", tok, need_vision=True, need_strokes=True, train=False))
    b = collate_v3_batch(off)
    assert b["chunk_points"] is None and (b["image_widths"] > 0).all()
    with pytest.raises(KeyError):
        resolve_v3_shards(out, "train_missing")


# --------------------------------------------------------------------------- train / resume / eval / soup


def _write_cfg(path: Path, stage: str, **train_over) -> Path:
    train = {
        "train_splits": [{"split": "train_online_human", "weight": 0.6}, {"split": "train_offline", "weight": 0.2},
                         {"split": "train_realink", "weight": 0.2}],
        "grad_checkpointing": True, "total_steps": 2, "batch_size": 4, "grad_accum": 1, "lr": 1e-3,
        "warmup_steps": 1, "num_workers": 0, "shuffle_buffer": 8, "eval_every_steps": 2, "save_every_steps": 1,
        "log_every_steps": 1, "val_batch_size": 4, "val_max_samples": 4, "vision_drop_prob": 0.3,
        "stroke_drop_prob": 0.1, "mutual_kd_weight": 0.2, "mutual_kd_vision_weight": 0.1, "r2l_weight": 0.5,
        "snapshot_every_steps": 1,
    }
    train.update(train_over)
    path.write_text(json.dumps({"seed": 3, "stage": stage, "model": {"preset": "inktex_v3_tiny"}, "train": train}),
                    encoding="utf-8")
    return path


def test_train_two_steps_resume_eval_and_soup(mini_pack, tmp_path: Path):
    out = mini_pack["out"]
    cfg = _write_cfg(tmp_path / "b.yaml", "stage_b_bimodal")
    run = tmp_path / "run_b"
    args = lambda *extra: ["--config", str(cfg), "--shards", str(out), "--output", str(run), "--device", "cpu", *extra]  # noqa: E731
    res = train_v3.main(args())
    assert res["step"] == 2 and "last_eval" in res
    assert {"val_crohme", "val_mw", "val_crohme_stroke_only", "val_crohme_vision_only"} <= set(res["last_eval"])
    rec = torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)
    assert rec["format"] == CHECKPOINT_FORMAT_V3 and rec["global_step"] == 2 and rec["ema_updates"] == 2
    assert {"live_state_dict", "optimizer_state_dict", "model_state_dict"} <= set(rec)
    assert (run / "best.pt").is_file() and (run / "snapshot_step0000001.pt").is_file()

    res2 = train_v3.main(args("--resume", str(run / "recovery.pt"), "--total-steps", "3"))
    assert res2["start_step"] == 2 and res2["step"] == 3
    rec3 = torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)
    assert rec3["global_step"] == 3 and rec3["ema_updates"] == 3

    with pytest.raises(FileNotFoundError):
        train_v3.main(args("--resume", str(run / "nope.pt")))
    wrong_stage = _write_cfg(tmp_path / "c.yaml", "stage_c_human")
    with pytest.raises(ValueError, match="stage"):
        train_v3.main(["--config", str(wrong_stage), "--shards", str(out), "--output", str(tmp_path / "x"),
                       "--device", "cpu", "--resume", str(run / "recovery.pt")])

    # Stage A (stroke-only) runs and freezes the vision branch; Stage B0 init skips vision weights.
    cfg_a = _write_cfg(tmp_path / "a.yaml", "stage_a_stroke", modality_mode="stroke", total_steps=1, eval_every_steps=1,
                       train_splits=[{"split": "train_online_human", "weight": 1.0}])
    run_a = tmp_path / "run_a"
    train_v3.main(["--config", str(cfg_a), "--shards", str(out), "--output", str(run_a), "--device", "cpu"])
    a_ck = torch.load(run_a / "recovery.pt", map_location="cpu", weights_only=False)
    vis_key = "vision_encoder.global_blocks.0.qkv.weight"
    assert torch.equal(a_ck["live_state_dict"][vis_key], a_ck["model_state_dict"][vis_key])
    cfg_b0 = _write_cfg(tmp_path / "b0.yaml", "stage_b0_vision", total_steps=1, eval_every_steps=1,
                        train_splits=[{"split": "train_offline", "weight": 0.5}, {"split": "train_online_human", "weight": 0.5}])
    res_b0 = train_v3.main(["--config", str(cfg_b0), "--shards", str(out), "--output", str(tmp_path / "run_b0"),
                            "--device", "cpu", "--init-from", str(run_a / "best.pt")])
    assert res_b0["step"] == 1 and "val_crohme_stroke_only" not in res_b0["last_eval"]

    # Eval: paired_eval_v2-compatible JSON, scored under both standardizers.
    model, tok, payload = load_v3_checkpoint(run / "best.pt", "cpu")
    rows = load_locked_val_v3(out, "val_crohme", tok, need_vision=True, need_strokes=True)
    rows.append({"id": "raw0", "target": "x+1", "strokes": glyph_strokes(9), "times": None})
    for mode in ("stroke", "vision", "bimodal"):
        r = evaluate_rows_v3(model, tok, rows, torch.device("cpu"), mode=mode, decode="beam_r2l", beam_size=2,
                             max_tokens=12, batch_size=2, is_mathwriting=True, seen_labels={"x+1"})
        m = r["metrics"]
        assert r["examples"] == len(rows) == len(r["predictions"])
        for key in ("std_v2_exact", "std_v3_exact", "oracle_k_std_v3_exact", "reference_token_cer", "long40_examples",
                    "greek_examples", "seen_examples", "unseen_examples"):
            assert key in m, key
        assert {"id", "target", "prediction", "terminated", "beam_predictions", "l2r_prediction"} <= set(r["predictions"][0])
    from v2 import paired_eval_v2 as pe
    run_json = {"checkpoint": "a", "mode": "bimodal", "decode": "beam_r2l", "beam_size": 2, "r2l_alpha": 0.4,
                "length_penalty": 0.6, "split": "test", "datasets": {"val_crohme": r}}
    report = pe.compare_runs({"a": run_json, "b": copy.deepcopy(run_json)}, baseline="a")
    assert report["per_dataset"]["val_crohme"]

    sc = score_predictions_v3([{"id": "1", "target": r"a\cdots b", "prediction": r"a\ldots b"}])
    assert sc["std_v2_exact"] == 1.0 and sc["std_v3_exact"] == 0.0

    # Soup two EMA checkpoints -> loadable eval checkpoint with exact float64 averaging.
    soup_path = tmp_path / "soup.pt"
    info = train_v3.main(["soup", "--checkpoint", str(run / "snapshot_step0000001.pt"),
                          "--checkpoint", str(run / "snapshot_step0000002.pt"), "--output", str(soup_path)])
    assert len(info["sources"]) == 2
    s1 = torch.load(run / "snapshot_step0000001.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    s2 = torch.load(run / "snapshot_step0000002.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    souped, _, sp = load_v3_checkpoint(soup_path, "cpu")
    k = "decoder.layers.0.ffn.w12.weight"
    assert torch.allclose(souped.state_dict()[k], ((s1[k].double() + s2[k].double()) / 2).float())
    assert sp["soup"]["weights"] == [0.5, 0.5]
    with pytest.raises(ValueError):
        train_v3.soup_v3_checkpoints([soup_path, run / "best.pt"], tmp_path / "soup2.pt")
