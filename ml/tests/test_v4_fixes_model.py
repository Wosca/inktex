"""CPU tests for the InkTeX model fixes: beam search without per-beam memory copies, no encoding of the
modality that modality dropout discards, and per-block ConvNeXt gradient checkpointing."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.model_v3 import InkTeXV3Model, get_v3_config  # noqa: E402

NO_DROP = dict(stroke_dropout=0.0, stroke_drop_path=0.0, vision_dropout=0.0, vision_drop_path=0.0,
               fusion_dropout=0.0, decoder_dropout=0.0)
BSZ = 6


def tiny_model(**over) -> InkTeXV3Model:
    torch.manual_seed(0)
    model = InkTeXV3Model(get_v3_config("inktex_v3_tiny", vocab_size=64, **{**NO_DROP, **over}))
    with torch.no_grad():  # open the zero-init gates (and FiLM) so that the two modalities really interact
        for layer in model.fusion.blocks:
            for blk in (layer.s2v, layer.v2s):
                blk.gate_attn.fill_(0.7)
                blk.gate_ffn.fill_(0.5)
        for blk in model.stroke_encoder.blocks:
            if blk.has_film:
                blk.film.weight.normal_(std=0.5)
    return model


def inputs_(n_chunks: int = 24, width: int = 128) -> dict[str, torch.Tensor]:
    """Rows 0, 1, 4, 5 have both modalities (differently padded), row 2 has no image, row 3 has no ink."""
    g = torch.Generator().manual_seed(1)
    ck = torch.arange(n_chunks)[None] >= torch.tensor([n_chunks, 10, 17, 0, 5, 20])[:, None]
    return {
        "images": torch.rand(BSZ, 2, 192, width, generator=g),
        "image_widths": torch.tensor([width, 60, 0, 90, width, 33]),
        "chunk_points": torch.randn(BSZ, n_chunks, 8, 20, generator=g),
        "chunk_point_mask": torch.rand(BSZ, n_chunks, 8, generator=g) < 0.2,
        "chunk_meta": torch.randn(BSZ, n_chunks, 10, generator=g),
        "chunk_mask": ck,
        "writer_style": torch.randn(BSZ, 16, generator=g),
    }


# --------------------------------------------------------------------------- beam search


@pytest.fixture(scope="module")
def beam_setup():
    """Random decoder driven hard by random memory: rows decode differently, and beams end at different steps."""
    dec = tiny_model().eval().decoder
    with torch.no_grad():
        for layer in dec.layers:
            layer.cross_q.weight.mul_(6.0)
            layer.cross_out.weight.mul_(8.0)
            layer.self_out.weight.mul_(8.0)
        emb = dec.token_embedding.weight
        emb[3] += 0.2 * emb[5:30].sum(0)
    mem = 3.0 * torch.randn(BSZ, 30, 64, generator=torch.Generator().manual_seed(4))
    mask = torch.arange(30)[None] >= torch.tensor([30, 4, 12, 2, 7, 20])[:, None]
    return dec, mem, mask


def repeat_memory_per_beam(dec, monkeypatch) -> None:
    """The old decoder: one memory copy per beam (step_cached then sees n // b == 1)."""
    step = dec._step

    def old_step(cur, step_idx, past_k, past_v, mem_kv, mem_bias):
        reps = cur.shape[0] // mem_kv[0][0].shape[0]
        kv = [(k.repeat_interleave(reps, 0), v.repeat_interleave(reps, 0)) for k, v in mem_kv]
        return step(cur, step_idx, past_k, past_v, kv, mem_bias.repeat_interleave(reps, 0))

    monkeypatch.setattr(dec, "_step", old_step)


@pytest.mark.parametrize("beam", [1, 5, 8])
@pytest.mark.parametrize(("direction", "alpha"), [("l2r", 0.0), ("l2r", 0.4), ("r2l", 0.0)])
def test_beam_search_equals_per_beam_memory_copies(beam_setup, monkeypatch, beam, direction, alpha):
    dec, mem, mask = beam_setup
    kw = dict(beam_size=beam, max_tokens=20, r2l_alpha=alpha, direction=direction)
    new = dec.decode_beam_cached(mem, mask, **kw)
    kv, bias = dec._prepare_memory(mem, mask)
    shared = dec.decode_beam_cached(mem, mask, mem_kv=kv, mem_bias=bias, **kw)  # as the rerankers call it
    repeat_memory_per_beam(dec, monkeypatch)
    old = dec.decode_beam_cached(mem, mask, **kw)
    for got in (new, shared):
        for key in ("best_tokens", "beam_tokens", "l2r_top1_tokens", "best_terminated"):
            assert got[key] == old[key], key
        assert torch.allclose(torch.tensor(got["beam_scores"]), torch.tensor(old["beam_scores"]), atol=2e-5, rtol=1e-5)
    # The comparison is only worth something if rows decode differently.
    assert len({tuple(r) for r in old["best_tokens"]}) >= 4


def test_beam_rows_only_see_their_own_memory(beam_setup):
    dec, mem, mask = beam_setup
    full = dec.decode_beam_cached(mem, mask, beam_size=5, max_tokens=16)
    fin = [t for row in full["beam_tokens"] for t in row]
    assert any(3 in t for t in fin) and any(3 not in t for t in fin)  # finished and unfinished beams both occur
    for i in range(BSZ):
        keep = ~mask[i]
        one = dec.decode_beam_cached(mem[i:i + 1, keep], mask[i:i + 1, keep], beam_size=5, max_tokens=16)
        strip = [[t for t in row if t != 0] for row in full["beam_tokens"][i]]
        assert [[t for t in row if t != 0] for row in one["beam_tokens"][0]] == strip
        assert one["beam_scores"][0] == pytest.approx(full["beam_scores"][i], abs=2e-4)


def test_beam_search_hands_the_step_unrepeated_memory(beam_setup, monkeypatch):
    dec, mem, mask = beam_setup
    kv, bias = dec._prepare_memory(mem, mask)
    step, seen = dec._step, []

    def spy(cur, step_idx, past_k, past_v, mem_kv, mem_bias):
        seen.append(cur.shape[0])
        assert all(a is c and b is d for (a, b), (c, d) in zip(mem_kv, kv, strict=True)) and mem_bias is bias
        return step(cur, step_idx, past_k, past_v, mem_kv, mem_bias)

    monkeypatch.setattr(dec, "_step", spy)
    dec.decode_beam_cached(mem, mask, beam_size=5, max_tokens=8, mem_kv=kv, mem_bias=bias)
    assert seen[0] == BSZ and len(seen) > 2 and set(seen[1:]) == {BSZ * 5}


# --------------------------------------------------------------------------- modality dropout


def reference_encode(model: InkTeXV3Model, x: dict[str, torch.Tensor], p_v: float, p_s: float):
    """Encode every row of both modalities, then draw and mask."""
    raw = model.stroke_encoder(x["chunk_points"], x["chunk_meta"], x["chunk_mask"], writer_style=x["writer_style"],
                               chunk_point_mask=x["chunk_point_mask"])
    s, s_mask = model.fusion.project_stroke(raw), x["chunk_mask"]
    tok, v_mask = model.vision_encoder(x["images"], x["image_widths"])
    v = model.fusion.project_vision(tok)
    both = (~s_mask).any(1) & (~v_mask).any(1)
    draw = torch.rand(both.shape)
    drop_v = both & draw.lt(p_v)
    drop_s = both & draw.ge(p_v) & draw.lt(p_v + p_s)
    mem, mask = model.fusion.fuse(s, s_mask | drop_s[:, None], v, v_mask | drop_v[:, None])
    aux = {"stroke_raw": raw, "stroke_mem": s, "stroke_mask": s_mask, "vision_mem": v, "vision_mask": v_mask,
           "undropped_both": both & ~drop_v & ~drop_s}
    return mem, mask, aux, drop_v, drop_s


def loss_(model: InkTeXV3Model, mem, mask, aux) -> torch.Tensor:
    """L2R + R2L cross entropy and the trainer's mutual KD on ``undropped_both`` rows."""
    toks = torch.randint(5, 64, (BSZ, 9), generator=torch.Generator().manual_seed(2))
    loss = torch.zeros(())
    for ids in (toks, toks.flip(1)):
        loss = loss + F.cross_entropy(model.decoder(ids[:, :-1], mem, mask).float().flatten(0, 1), ids[:, 1:].flatten())
    rows = aux["undropped_both"]
    if rows.any():
        for k in ("stroke", "vision"):
            logits = model.decoder(toks[rows, :-1], aux[f"{k}_mem"][rows], aux[f"{k}_mask"][rows])
            loss = loss + 0.3 * F.cross_entropy(logits.float().flatten(0, 1), toks[rows, 1:].flatten())
    return loss


def count_rows(module: torch.nn.Module) -> list[int]:
    seen: list[int] = []
    module.register_forward_pre_hook(lambda _m, args: seen.append(args[0].shape[0]))
    return seen


DRAWS = {  # p_vision, p_stroke, seed
    "mixed": (0.4, 0.4, 9),
    "all_vision": (1.0, 0.0, 0),
    "all_stroke": (0.0, 1.0, 0),
    "none": (1e-9, 1e-9, 0),
}


@pytest.mark.parametrize("ckpt", [False, True])
@pytest.mark.parametrize("all_paired", [False, True])
@pytest.mark.parametrize("case", list(DRAWS))
def test_modality_dropout_skips_encoding_with_identical_gradients(case, all_paired, ckpt):
    p_v, p_s, seed = DRAWS[case]
    new = tiny_model().train()
    new.set_grad_checkpointing(ckpt)
    ref = copy.deepcopy(new)
    x = inputs_()
    if all_paired:  # with p = 1 not a single row keeps the dropped side
        x["image_widths"][2] = 77
        x["chunk_mask"][3, :9] = False
    v_rows, s_rows = count_rows(new.vision_encoder), count_rows(new.stroke_encoder)

    torch.manual_seed(seed)
    mem_r, mask_r, aux_r, drop_v, drop_s = reference_encode(ref, x, p_v, p_s)
    after_ref = torch.rand(1)
    torch.manual_seed(seed)
    mem, mask, aux = new.encode(vision_drop_prob=p_v, stroke_drop_prob=p_s, **x)
    assert torch.equal(torch.rand(1), after_ref)  # exactly one draw of the same shape
    if case == "mixed":
        assert drop_v.any() and drop_s.any() and aux_r["undropped_both"].any()

    assert v_rows == [max(BSZ - int(drop_v.sum()), 1)] and s_rows == [max(BSZ - int(drop_s.sum()), 1)]
    if case == "all_vision":
        assert v_rows == [1 if all_paired else 2]

    assert torch.equal(mask, mask_r) and torch.allclose(mem, mem_r, atol=1e-5)
    assert aux.keys() == aux_r.keys() and torch.equal(aux["undropped_both"], aux_r["undropped_both"])
    for side, drop in (("stroke", drop_s), ("vision", drop_v)):
        assert aux[f"{side}_mask"][drop].all() and torch.equal(aux[f"{side}_mask"][~drop], aux_r[f"{side}_mask"][~drop])
        for key in [f"{side}_mem"] + (["stroke_raw"] if side == "stroke" else []):
            assert aux[key].shape == aux_r[key].shape and aux[key].dtype == aux_r[key].dtype
            assert torch.allclose(aux[key][~drop], aux_r[key][~drop], atol=1e-5)

    loss_r, loss = loss_(ref, mem_r, mask_r, aux_r), loss_(new, mem, mask, aux)
    assert loss.item() == pytest.approx(loss_r.item(), abs=1e-5)
    loss_r.backward()
    loss.backward()
    want = dict(ref.named_parameters())
    for name, p in new.named_parameters():
        g = want[name].grad
        assert (p.grad is None) == (g is None), name  # None would make AdamW skip decay and momentum
        if g is not None:
            assert (p.grad - g).norm() <= 1e-4 * g.norm() + 1e-6, name
    if all_paired and case in ("all_vision", "all_stroke"):
        enc = new.vision_encoder if case == "all_vision" else new.stroke_encoder
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert len(grads) > 20 and all(not g.any() for g in grads)


def test_modality_dropout_skip_under_autocast_and_shared_writer_style():
    model = tiny_model().train()
    model.set_grad_checkpointing(True)
    x = inputs_()
    x["writer_style"] = x["writer_style"][:1]  # one style for the whole batch
    v_rows, s_rows = count_rows(model.vision_encoder), count_rows(model.stroke_encoder)
    p_v, p_s, seed = DRAWS["mixed"]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.manual_seed(seed)
        mem_r, mask_r, aux_r, *_ = reference_encode(model, x, p_v, p_s)
        torch.manual_seed(seed)
        mem, mask, aux = model.encode(vision_drop_prob=p_v, stroke_drop_prob=p_s, **x)
        loss = loss_(model, mem, mask, aux)
    assert v_rows[1] < BSZ and s_rows[1] < BSZ
    assert mem.dtype == mem_r.dtype and torch.equal(mask, mask_r)
    for key in ("stroke_raw", "stroke_mem", "vision_mem"):
        assert aux[key].dtype == aux_r[key].dtype, key
    assert torch.allclose(mem.float(), mem_r.float(), atol=0.1)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_modality_dropout_inactive_in_eval_and_at_zero_prob():
    model = tiny_model()
    x = inputs_()
    v_rows, s_rows = count_rows(model.vision_encoder), count_rows(model.stroke_encoder)
    with torch.no_grad():
        for train, p in ((False, 1.0), (True, 0.0)):
            model.train(train)
            state = torch.get_rng_state()
            mem, mask, aux = model.encode(vision_drop_prob=p, **x)
            assert torch.equal(torch.get_rng_state(), state)
            ref, ref_mask, ref_aux, *_ = reference_encode(model, x, 0.0, 0.0)
            assert torch.equal(mem, ref) and torch.equal(mask, ref_mask)
            assert aux["undropped_both"].tolist() == [True, True, False, False, True, True]
            assert all(torch.equal(aux[k], ref_aux[k]) for k in ref_aux)
    assert set(v_rows) == set(s_rows) == {BSZ}


def test_symbol_head_still_sees_every_stroke_row():
    model = tiny_model(structure_symbol_classes=7).train()
    x = inputs_()
    s_rows = count_rows(model.stroke_encoder)
    toks = torch.randint(5, 64, (BSZ, 5))
    want = model.stroke_encoder.symbol_head(model.stroke_encoder(
        x["chunk_points"], x["chunk_meta"], x["chunk_mask"], writer_style=x["writer_style"],
        chunk_point_mask=x["chunk_point_mask"]))
    out = model(toks, stroke_drop_prob=1.0, **x)
    assert s_rows == [BSZ, BSZ] and torch.allclose(out["symbol_logits"], want, atol=1e-5)
    assert out["aux"]["stroke_mask"][[0, 1, 4, 5]].all()


# --------------------------------------------------------------------------- ConvNeXt checkpointing


def test_convnext_is_checkpointed_per_block_with_bit_identical_gradients():
    model = tiny_model(vision_dropout=0.1).train()
    enc = model.vision_encoder
    names = {m: n for n, m in enc.backbone.named_modules() if type(m).__name__ == "ConvNeXtBlock"}
    assert len(names) >= 8
    calls: list[str] = []
    for m in names:
        m.register_forward_pre_hook(lambda mod, _a: calls.append(names[mod]))
    x = inputs_()

    def run(enabled: bool) -> tuple[list[str], list[str], list[torch.Tensor]]:
        model.set_grad_checkpointing(enabled)
        enc.zero_grad(set_to_none=True)
        calls.clear()
        torch.manual_seed(3)
        tok, _ = enc(x["images"], x["image_widths"])
        fwd = list(calls)
        calls.clear()
        tok.square().sum().backward()
        return fwd, list(calls), [p.grad.clone() for p in enc.parameters() if p.grad is not None]

    order = list(names.values())
    fwd, recomputed, plain = run(False)
    assert fwd == order and recomputed == []
    fwd, recomputed, ckpt = run(True)
    # One segment per block: each block is recomputed when backward reaches it, i.e. strictly last to first.
    # A whole-stage segment would replay the blocks of a stage first to last, holding all their activations.
    assert fwd == order and recomputed == order[::-1]
    assert len(plain) == len(ckpt) > 40 and all(torch.equal(a, b) for a, b in zip(plain, ckpt))
    fwd, recomputed, again = run(False)
    assert recomputed == [] and all(torch.equal(a, b) for a, b in zip(plain, again))
