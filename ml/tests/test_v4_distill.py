"""CPU tests for InkTeX v4-Mini: the ``v4_mini`` preset, 2-teacher KD loss, teacher modes, warm start and the trainer."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
import yaml

from tests.test_v3_core import NO_DROP, mini_pack, tiny_inputs, tiny_model  # noqa: F401  (mini_pack is a fixture)
from v3.model_v3 import InkTeXV3Config, InkTeXV3Model, get_v3_config, load_v3_checkpoint
from v3.tokenizer_v3 import LatexTokenizerV3
from v3.train_v3 import save_v3_checkpoint
from v4 import distill_mini as dm
from v4.latex_prior_v4 import LATEX_PRIOR_PRESETS, LatexPriorV4, LatexPriorV4Config, load_latex_prior_v4, pack_l2r_r2l_batch
from v4.train_latex_prior_v4 import lm_kd_loss, save_ckpt

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("v4_mini_distill*.yaml"))
VOCAB = 64


@pytest.fixture(scope="module")
def mini() -> InkTeXV3Model:
    torch.manual_seed(0)
    return InkTeXV3Model(get_v3_config("v4_mini", vocab_size=443, vision_pretrained=False)).eval()


def tiny_teachers(**over) -> list[InkTeXV3Model]:
    """Two different, sharpened tiny teachers without dropout."""
    out = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        t = InkTeXV3Model(get_v3_config("inktex_v3_tiny", vocab_size=VOCAB, **{**NO_DROP, **over}))
        with torch.no_grad():
            t.decoder.token_embedding.weight.mul_(10.0)
        out.append(t)
    return out


def tiny_batch(bsz: int = 2, length: int = 9) -> dict:
    g = torch.Generator().manual_seed(5)
    body = torch.randint(5, VOCAB, (bsz, length), generator=g)
    l2r = torch.cat([torch.full((bsz, 1), 1), body, torch.full((bsz, 1), 3)], 1)
    r2l = torch.cat([torch.full((bsz, 1), 2), body.flip(1), torch.full((bsz, 1), 3)], 1)
    for seq in (l2r, r2l):  # last row is 3 tokens shorter: EOS then padding
        seq[-1, -4] = 3
        seq[-1, -3:] = 0
    return {**tiny_inputs(bsz=bsz), "l2r_tokens": l2r, "l2r_mask": l2r.eq(0), "r2l_tokens": r2l, "r2l_mask": r2l.eq(0)}


# --------------------------------------------------------------------------- preset


def test_v4_mini_size_and_teacher_compatible_geometry(mini):
    assert mini.parameter_summary()["total"] == 84_354_780  # 168.7 MB in FP16
    cfg, tea = mini.config, get_v3_config("inktex_v3_125m")
    assert (cfg.stroke_layers, cfg.vision_global_layers, cfg.fusion_layers, cfg.decoder_layers) == (8, 2, 2, 4)
    assert (cfg.film_layers, cfg.lora_layers) == ((4, 7), (4, 5, 6, 7))
    blocks = mini.stroke_encoder.blocks
    assert len(blocks) == 8 and [i for i, b in enumerate(blocks) if b.has_film] == [4, 7]
    assert [i for i, b in enumerate(blocks) if b.q_proj.lora_rank > 0] == [4, 5, 6, 7]
    for field in ("d_model", "stroke_dim", "stroke_ffn_dim", "decoder_ffn_dim", "decoder_heads", "vision_height", "vision_max_width"):
        assert getattr(cfg, field) == getattr(tea, field)
    assert InkTeXV3Config.from_dict(cfg.to_dict()) == cfg


def test_existing_presets_are_unchanged():
    assert InkTeXV3Config(vocab_size=448) == get_v3_config("inktex_v3_125m")
    base = get_v3_config("inktex_v3_base_170m")
    assert (base.stroke_layers, base.decoder_layers, base.fusion_layers, base.vision_fpn_dim) == (14, 6, 2, 320)


def test_v4_mini_apache_backbone_is_a_drop_in(mini):
    swap = InkTeXV3Model(get_v3_config("v4_mini", vocab_size=443, vision_pretrained=False, vision_backbone="convnext_nano.in12k_ft_in1k"))
    shapes = lambda m: {k: v.shape for k, v in m.state_dict().items() if ".backbone." not in k}  # noqa: E731
    assert shapes(swap) == shapes(mini)
    tokens, _ = swap.eval().vision_encoder(torch.rand(1, 2, 192, 256))
    assert tokens.shape == (1, 24 * 16, 512)


def test_v4_mini_forward_decode_and_checkpoint_roundtrip(mini, tmp_path: Path, mini_pack):  # noqa: F811
    inputs = tiny_inputs(bsz=1, width=256)
    toks = torch.randint(5, 443, (1, 7))
    with torch.no_grad():
        out = mini(toks, None, toks, None, **inputs)
        mem, mask, _ = mini.encode(**inputs)
    assert out["logits"].shape == out["r2l_logits"].shape == (1, 7, 443)
    assert mem.shape == (1, 128 + 24 * 16, 512) and mask.shape == mem.shape[:2]
    ids = mini.decoder.decode_greedy_cached(mem, mask, bos_id=1, eos_id=-1, pad_id=0, max_tokens=6)
    assert ids.shape == (1, 5)

    tok = LatexTokenizerV3.load(mini_pack["out"] / "tokenizer_v3.json")
    student = InkTeXV3Model(get_v3_config("v4_mini", vocab_size=len(tok), vision_pretrained=False)).eval()
    save_v3_checkpoint(tmp_path / "mini.pt", student, tok, stage=dm.STAGE, step=7, epoch=1, metrics={})
    again, tok2, payload = load_v3_checkpoint(tmp_path / "mini.pt")
    assert payload["model_config"]["preset"] == "v4_mini" and payload["global_step"] == 7 and tok2.tokens == tok.tokens
    toks = toks.clamp_max(len(tok) - 1)
    with torch.no_grad():
        assert torch.equal(again(toks, None, **inputs)["logits"], student(toks, None, **inputs)["logits"])


# --------------------------------------------------------------------------- loss


def test_kd_loss_matches_manual_sum_with_t_squared():
    torch.manual_seed(0)
    s, t = torch.randn(2, 4, 11), torch.randn(2, 4, 11)
    tgt = torch.tensor([[5, 6, 7, 3], [5, 3, 0, 0]])
    temp, alpha = 2.0, 0.7
    loss, kl, ce = dm.kd_ce_loss(s, F.softmax(t / temp, -1), tgt, pad_id=0, alpha=alpha, temperature=temp)
    want_kl = want_ce = 0.0
    valid = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
    for b, i in valid:
        p, q = F.softmax(t[b, i] / temp, -1), F.softmax(s[b, i] / temp, -1)
        want_kl += float((p * (p.log() - q.log())).sum()) * temp ** 2 / len(valid)
        want_ce += -float(F.log_softmax(s[b, i], -1)[tgt[b, i]]) / len(valid)
    assert float(kl) == pytest.approx(want_kl, rel=1e-4) and float(ce) == pytest.approx(want_ce, rel=1e-4)
    assert float(loss) == pytest.approx(alpha * want_kl + (1 - alpha) * want_ce, rel=1e-4)


def test_kd_loss_ignores_padding_exactly():
    torch.manual_seed(1)
    s = torch.randn(2, 4, 11, requires_grad=True)
    p = F.softmax(torch.randn(2, 4, 11), -1)
    tgt = torch.tensor([[5, 6, 7, 3], [5, 3, 0, 0]])
    kw = dict(pad_id=0, alpha=0.5, temperature=2.0, label_smoothing=0.1)
    loss, _, _ = dm.kd_ce_loss(s, p, tgt, **kw)
    loss.backward()
    loss = loss.detach()
    assert bool(s.grad[1, 2:].eq(0).all()) and bool(s.grad[1, :2].ne(0).any())
    s2, p2 = s.detach().clone(), p.clone()
    s2[1, 2:], p2[1, 2:] = 1e3, 1 / 11
    assert float(dm.kd_ce_loss(s2, p2, tgt, **kw)[0]) == float(loss)


def test_kd_loss_is_zero_with_zero_grad_when_student_equals_teacher():
    logits = torch.randn(2, 3, 11, requires_grad=True)
    p = F.softmax(logits.detach() / 2.0, -1)
    loss, kl, _ = dm.kd_ce_loss(logits, p, torch.full((2, 3), 5), pad_id=0, alpha=1.0, temperature=2.0)
    loss.backward()
    assert abs(float(kl)) < 1e-6 and float(logits.grad.abs().max()) < 1e-6


def test_alternating_and_ensemble_have_the_same_expected_kl_gradient():
    torch.manual_seed(3)
    p1, p2 = F.softmax(torch.randn(2, 3, 11) * 3, -1), F.softmax(torch.randn(2, 3, 11) * 3, -1)
    base, tgt = torch.randn(2, 3, 11), torch.full((2, 3), 5)

    def run(p):
        x = base.clone().requires_grad_(True)
        loss = dm.kd_ce_loss(x, p, tgt, pad_id=0, alpha=1.0, temperature=2.0)[0]
        loss.backward()
        return float(loss), x.grad

    (l1, g1), (l2, g2), (lm, gm) = run(p1), run(p2), run(0.5 * (p1 + p2))
    assert torch.allclose(0.5 * (g1 + g2), gm, atol=1e-6)
    m = 0.5 * (p1 + p2)
    jsd = 0.5 * sum((p * (p / m).log()).sum(-1).mean() for p in (p1, p2)) * 4.0
    assert 0.5 * (l1 + l2) == pytest.approx(lm + float(jsd), rel=1e-4) and float(jsd) > 0  # the losses differ by a constant


# --------------------------------------------------------------------------- teachers


def test_teacher_selection():
    ens, alt = (dm.TeacherPair(tiny_teachers(), m) for m in dm.TEACHER_MODES)
    assert ens.select(3, 1) == [0, 1]
    assert [alt.select(0, m)[0] for m in range(4)] == [0, 1, 0, 1]
    odd = [alt.select(s, m)[0] for s in range(2) for m in range(3)]  # odd accumulation still balances over two steps
    assert odd.count(0) == odd.count(1) == 3
    with pytest.raises(ValueError):
        dm.TeacherPair(tiny_teachers(), "both")
    with pytest.raises(ValueError):
        dm.TeacherPair(tiny_teachers()[:1], "ensemble")


@pytest.mark.parametrize("mode", dm.TEACHER_MODES)
def test_micro_loss_uses_the_right_teachers_and_only_trains_the_student(mode):
    teachers = dm.TeacherPair(tiny_teachers(), mode)
    before = [copy.deepcopy(t.state_dict()) for t in teachers.teachers]
    student = tiny_model(VOCAB, **NO_DROP).train()
    batch, cfg = tiny_batch(), {"alpha": 1.0, "temperature": 2.0, "r2l_weight": 0.0}
    dev = torch.device("cpu")
    keys = ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
    with torch.no_grad():
        per = [F.softmax(t(batch["l2r_tokens"][:, :-1], batch["l2r_mask"][:, :-1], **{k: batch[k] for k in keys})["logits"] / 2.0, -1)
               for t in teachers.teachers]
        s_logits = student(batch["l2r_tokens"][:, :-1], batch["l2r_mask"][:, :-1], **{k: batch[k] for k in keys})["logits"]
    assert not torch.allclose(per[0], per[1], atol=1e-3)
    for micro in range(2):
        which = teachers.select(0, micro)
        want = 0.5 * (per[0] + per[1]) if mode == "ensemble" else per[micro]
        loss, _ = dm.micro_loss(student, teachers, which, batch, dev, cfg, 0)
        ref = dm.kd_ce_loss(s_logits, want, batch["l2r_tokens"][:, 1:], pad_id=0, alpha=1.0, temperature=2.0)[0]
        assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-4)
    loss.backward()
    assert student.decoder.layers[0].self_qkv.weight.grad.abs().sum() > 0
    for t, sd in zip(teachers.teachers, before):
        assert not t.training and all(p.grad is None and not p.requires_grad for p in t.parameters())
        assert all(torch.equal(v, sd[k]) for k, v in t.state_dict().items())


def test_micro_loss_adds_weighted_r2l():
    teachers = dm.TeacherPair(tiny_teachers(), "ensemble")
    student = tiny_model(VOCAB, **NO_DROP).eval()
    args = (student, teachers, [0, 1], tiny_batch(), torch.device("cpu"))
    vals = [float(dm.micro_loss(*args, {"alpha": 0.5, "temperature": 2.0, "r2l_weight": w}, 0)[0].detach()) for w in (0.0, 0.5, 1.0)]
    assert vals[1] > vals[0] and vals[2] - vals[1] == pytest.approx(vals[1] - vals[0], rel=1e-3)


def test_contiguous_depthwise_hook_changes_layout_only():
    plain = tiny_model(VOCAB, **NO_DROP).eval()
    hooked = dm.force_contiguous_depthwise(copy.deepcopy(plain))
    assert plain.state_dict().keys() == hooked.state_dict().keys()
    seen: list[bool] = []
    convs = [m for m in copy.deepcopy(hooked).modules() if isinstance(m, torch.nn.Conv2d) and m._forward_pre_hooks]  # EMA deepcopies
    assert convs
    for m in hooked.vision_encoder.backbone.modules():
        if isinstance(m, torch.nn.Conv2d) and m.groups > 1:
            m.register_forward_hook(lambda _m, args, _out: seen.append(args[0].is_contiguous()))
    img = torch.rand(1, 2, 192, 256)
    with torch.no_grad():
        assert torch.allclose(hooked.vision_encoder(img)[0], plain.vision_encoder(img)[0], atol=1e-5)
    assert seen and all(seen)


# --------------------------------------------------------------------------- feature KD


FEAT_CFG = {"alpha": 0.7, "temperature": 2.0, "r2l_weight": 0.5, "vision_feat_weight": 1.0, "fused_feat_weight": 0.5}


def open_gates(model: InkTeXV3Model) -> InkTeXV3Model:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate_" in name:
                p.fill_(0.7)
    return model


def encoder_inputs(batch: dict) -> dict:
    return {k: batch[k] for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")}


def test_masked_feature_loss_matches_manual_value_and_ignores_scale_and_masked_positions():
    torch.manual_seed(0)
    s, t = torch.randn(2, 3, 8, requires_grad=True), torch.randn(2, 3, 8)
    valid = torch.tensor([[True, True, False], [False, True, False]])
    want = 0.0
    for b, i in ((0, 0), (0, 1), (1, 1)):
        a, c = s[b, i].detach(), t[b, i]
        norm = lambda x: (x - x.mean()) / (x.var(unbiased=False) + 1e-5).sqrt()  # noqa: E731
        want += float(1 - (a @ c) / (a.norm() * c.norm()) + 0.5 * (norm(a) - norm(c)).pow(2).mean()) / 3
    loss = dm.masked_feature_loss(s, t, valid)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(want, rel=1e-4) and loss.dtype == torch.float32
    assert bool(s.grad[~valid].eq(0).all()) and bool(s.grad[valid].abs().sum(-1).gt(0).all())
    s2, t2 = s.detach().clone(), t.clone()
    s2[~valid], t2[~valid] = 1e6, float("nan")
    assert float(dm.masked_feature_loss(s2, t2, valid)) == float(loss.detach())
    assert float(dm.masked_feature_loss(s2 * 50, t2 * 0.2, valid)) == pytest.approx(want, rel=1e-3)
    assert float(dm.masked_feature_loss(t.bfloat16(), t.bfloat16(), valid)) == pytest.approx(0.0, abs=1e-6)
    assert float(dm.masked_feature_loss(s, t, torch.zeros_like(valid)).detach()) == 0.0
    with pytest.raises(ValueError, match="shapes differ"):
        dm.masked_feature_loss(s, t[:, :2], valid)


def test_return_features_exposes_encoder_tokens_and_memory_without_changing_anything():
    model = open_gates(tiny_model(VOCAB, **NO_DROP)).eval()
    x = tiny_inputs(bsz=2)
    with torch.no_grad():
        mem, mask, aux = model.encode(**x)
        mem2, mask2, aux2 = model.encode(**x, return_features=True)
        tokens, v_mask = model.vision_encoder(x["images"], x["image_widths"])
        vision_only = model.encode(images=x["images"], image_widths=x["image_widths"], return_features=True)
        stroke_only = model.encode(**x, modality_mode="stroke", return_features=True)
    assert "features" not in aux and aux2.keys() - aux.keys() == {"features"}
    assert torch.equal(mem, mem2) and torch.equal(mask, mask2)
    f = aux2["features"]
    assert torch.equal(f["vision_mem"], tokens) and torch.equal(f["vision_mask"], v_mask)
    assert f["fused_mem"] is mem2 and f["fused_mask"] is mask2 and mem2.shape[1] == x["chunk_mask"].shape[1] + tokens.shape[1]
    assert torch.equal(vision_only[2]["features"]["vision_mem"], tokens) and vision_only[2]["features"]["fused_mem"] is vision_only[0]
    assert stroke_only[2]["features"]["vision_mem"] is None
    for single in (vision_only, stroke_only):  # a batch without both modalities has no fused loss
        _, fused = dm.feature_kd_losses(single[2], single[2]["features"])
        assert float(fused) == 0.0


def test_feature_kd_reads_teacher_0_only():
    teachers = dm.TeacherPair([open_gates(t) for t in tiny_teachers()], "alternating")
    student = open_gates(tiny_model(VOCAB, **NO_DROP)).eval()
    batch, dev = tiny_batch(), torch.device("cpu")
    with torch.no_grad():
        run = lambda which, cfg: dm.micro_loss(student, teachers, which, batch, dev, cfg, 0)  # noqa: E731
        plain = {k: v for k, v in FEAT_CFG.items() if "feat" not in k}
        (l0, p0), (l1, p1), (l01, p01) = run([0], FEAT_CFG), run([1], FEAT_CFG), run([0, 1], FEAT_CFG)
        assert float(p0[2]) > 0.05 and float(p0[3]) > 0.05
        assert p1[2:].tolist() == [0.0, 0.0] and float(l1) == float(run([1], plain)[0])
        assert torch.equal(p01[2:], p0[2:])  # the ensemble does not mix teacher 1's hidden states in
        for loss, parts, which in ((l0, p0, [0]), (l01, p01, [0, 1])):
            assert float(loss) == pytest.approx(float(run(which, plain)[0]) + float(parts[2]) + 0.5 * float(parts[3]), rel=1e-5)
        same = open_gates(copy.deepcopy(teachers.teachers[0])).eval()
        _, parts = dm.micro_loss(same, teachers, [0], batch, dev, FEAT_CFG, 0)
    assert parts.abs().tolist()[2:] == pytest.approx([0.0, 0.0], abs=1e-5) and abs(float(parts[0])) < 1e-5


@pytest.mark.parametrize("drop", ["none", "vision", "stroke", "mixed"])
def test_feature_kd_masks_follow_modality_dropout(drop, monkeypatch):
    """Vision loss: rows whose image was encoded. Fused loss: rows that kept both. The model's own drop masks are the reference."""
    teacher = open_gates(tiny_teachers()[0]).eval()
    student = open_gates(tiny_model(VOCAB, **NO_DROP)).train()
    x = tiny_inputs(bsz=4)
    p_v, p_s = {"none": (0.0, 0.0), "vision": (1.0, 0.0), "stroke": (0.0, 1.0), "mixed": (0.3, 0.3)}[drop]
    draws = torch.tensor([0.1, 0.4, 0.9, 0.95])  # mixed: row 0 loses the image, row 1 the ink, rows 2 and 3 keep both
    monkeypatch.setattr(torch, "rand", lambda *a, **k: draws.clone())
    _, _, aux = student.encode(**x, vision_drop_prob=p_v, stroke_drop_prob=p_s, return_features=True)
    monkeypatch.undo()
    with torch.no_grad():
        t = teacher.encode(**x, return_features=True)[2]["features"]
    has_image = {"none": [1, 1, 1, 1], "vision": [0, 0, 0, 0], "stroke": [1, 1, 1, 1], "mixed": [0, 1, 1, 1]}[drop]
    has_both = {"none": [1, 1, 1, 1], "vision": [0, 0, 0, 0], "stroke": [0, 0, 0, 0], "mixed": [0, 0, 1, 1]}[drop]
    s = aux["features"]
    assert s["vision_mem"].shape == t["vision_mem"].shape and s["fused_mem"].shape == t["fused_mem"].shape
    v_ok = ~t["vision_mask"] & torch.tensor(has_image).bool()[:, None]
    f_ok = ~t["fused_mask"] & torch.tensor(has_both).bool()[:, None]
    vision, fused = dm.feature_kd_losses(aux, t)
    assert float(vision.detach()) == float(dm.masked_feature_loss(s["vision_mem"], t["vision_mem"], v_ok).detach())
    assert float(fused.detach()) == float(dm.masked_feature_loss(s["fused_mem"], t["fused_mem"], f_ok).detach())
    assert (float(vision.detach()) > 0) == any(has_image) and (float(fused.detach()) > 0) == any(has_both)
    (vision + fused).backward()
    assert all(bool(p.grad.isfinite().all()) for p in student.parameters() if p.grad is not None)


def test_feature_kd_gradients_reach_the_student_encoders_only():
    teacher = open_gates(tiny_teachers()[0]).eval().requires_grad_(False)
    student = open_gates(tiny_model(VOCAB, **NO_DROP)).train()
    x = tiny_inputs(bsz=2)
    with torch.no_grad():
        t = teacher.encode(**x, return_features=True)[2]["features"]

    def touched(pick: int) -> set[str]:
        student.zero_grad(set_to_none=True)
        dm.feature_kd_losses(student.encode(**x, return_features=True)[2], t)[pick].backward()
        return {n.split(".")[0] for n, p in student.named_parameters() if p.grad is not None and bool(p.grad.ne(0).any())}

    assert touched(0) == {"vision_encoder"}
    assert touched(1) == {"vision_encoder", "fusion", "stroke_encoder"}  # the fused memory also holds the stroke tokens
    assert all(p.grad is None for p in teacher.parameters())


# --------------------------------------------------------------------------- warm start / optimizer


def test_layer_map():
    assert dm.layer_map(14, 4) == [0, 4, 9, 13] and dm.layer_map(6, 4) == [0, 2, 3, 5]
    assert dm.layer_map(14, 8) == [0, 2, 4, 6, 7, 9, 11, 13] and dm.layer_map(2, 2) == [0, 1]
    assert dm.layer_map(2, 1) == [1] and dm.layer_map(3, 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        dm.layer_map(2, 3)


def test_warm_start_copies_subsampled_layers_only():
    teacher = tiny_teachers(decoder_layers=3)[0]
    student = tiny_model(VOCAB, stroke_layers=2, film_layers=(1,), lora_layers=(1,), decoder_layers=2, vision_fpn_dim=16)
    backbone = copy.deepcopy(student.vision_encoder.backbone.state_dict())
    info = dm.warm_start_from_teacher(student, teacher)
    assert info["layers"]["stroke_encoder.blocks"] == [0, 3] and info["layers"]["decoder.layers"] == [0, 2]
    assert torch.equal(student.decoder.layers[1].ffn.w3.weight, teacher.decoder.layers[2].ffn.w3.weight)
    assert torch.equal(student.stroke_encoder.blocks[1].ffn.w3.weight, teacher.stroke_encoder.blocks[3].ffn.w3.weight)
    assert torch.equal(student.decoder.output.weight, teacher.decoder.token_embedding.weight)
    assert all(torch.equal(v, backbone[k]) for k, v in student.vision_encoder.backbone.state_dict().items())
    assert "vision_encoder.lat3.weight" in info["fresh_outside_backbone"]  # fpn 16 != 32
    assert 0 < info["copied_params"] < info["total_params"]


def test_v4_mini_warm_start_copies_every_global_and_fusion_layer(mini):
    student = copy.deepcopy(mini)
    torch.manual_seed(9)
    # v4 Base widths and depths. Only the ConvNeXt is swapped for a small one: warm start never copies the backbone
    teacher = InkTeXV3Model(get_v3_config("inktex_v3_base_170m", vocab_size=443, vision_pretrained=False, vision_backbone="convnext_atto"))
    info = dm.warm_start_from_teacher(student, teacher)
    assert info["layers"] == {"stroke_encoder.blocks": [0, 2, 4, 6, 7, 9, 11, 13], "vision_encoder.global_blocks": [0, 1],
                              "fusion.blocks": [0, 1], "decoder.layers": [0, 2, 3, 5]}
    src, dst = teacher.state_dict(), student.state_dict()
    for stack, picks in info["layers"].items():
        names = [n for n in dst if n.startswith(f"{stack}.") and "lora_" not in n and ".film" not in n]
        assert {int(n[len(stack) + 1:].split(".")[0]) for n in names} == set(range(len(picks)))
        for n in names:
            i, rest = n[len(stack) + 1:].split(".", 1)
            assert torch.equal(dst[n], src[f"{stack}.{picks[int(i)]}.{rest}"]), n
    # fresh: the ConvNeXt, the FPN tensors sized by it, LoRA, and the zero-init FiLM of block 4 (teacher block 7 has none)
    assert all(n.startswith(("vision_encoder.lat", "vision_encoder.aniso_", "stroke_encoder.blocks.4.film")) for n in info["fresh_outside_backbone"])
    assert info["total_params"] == 84_354_780 and info["copied_params"] > 68e6


def test_stroke_grad_checkpointing_is_selective():
    student = tiny_model(VOCAB)
    dm.prepare_student(student, {"train": {"lr": 1e-3, "stroke_grad_checkpointing": True}}, torch.device("cpu"))
    assert student.stroke_encoder.grad_checkpointing
    assert not (student.vision_encoder.grad_checkpointing or student.fusion.grad_checkpointing or student.decoder.grad_checkpointing)


def test_optimizer_step_averages_per_sample_and_skips_non_finite():
    m = tiny_model(VOCAB)
    p = m.decoder.norm.weight
    opt = torch.optim.SGD([{"params": [p], "lr": 1.0, "base_lr": 1.0}])
    start = p.detach().clone()
    p.grad = torch.full_like(p, 0.04)
    assert dm.optimizer_step(m, opt, 4, 0.5, 100.0) == pytest.approx(0.01 * math.sqrt(p.numel()), rel=1e-4)
    assert torch.allclose(p, start - 0.005) and not p.grad.any()
    p.grad = torch.full_like(p, float("nan"))
    assert dm.optimizer_step(m, opt, 4, 0.5, 100.0) is None and torch.allclose(p, start - 0.005)


# --------------------------------------------------------------------------- configs / trainer


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_are_valid_and_never_name_a_test_set(path):
    cfg = dm.load_config(path)
    assert cfg["model"]["preset"] == "v4_mini" and len(cfg["teachers"]) == 2
    tr = cfg["train"]
    assert not any("test" in str(s["split"]) or str(s["split"]).startswith("val") for s in tr["train_splits"])
    assert tr["vision_feat_weight"] > 0 and tr["fused_feat_weight"] > 0 and 0 < tr["vram_cap_gb"] <= 10.5


def test_stage_2_config_uses_the_stage_c_clean_human_data():
    root = CONFIGS[0].parent
    s2 = dm.load_config(root / "v4_mini_distill_stage2_cooldown.yaml")
    ref = yaml.safe_load((root / "v4_base170m_stage_c_human_local4070ti.yaml").read_text(encoding="utf-8"))["train"]
    for key in ("train_splits", "allowed_sources", "clean_human_only", "source_upsample", "augment", "total_steps"):
        assert s2["train"][key] == ref[key], key
    assert s2["train"]["teacher_mode"] == "ensemble" and s2["init_from"].endswith("stage1/best.pt")
    assert s2["train"]["total_steps"] // s2["train"]["snapshot_every_steps"] == 6


def test_only_locked_validation_splits_can_be_loaded():
    with pytest.raises(ValueError, match="locked validation"):
        dm.make_val_loader({"shards": "x", "train": {}}, "test_crohme", None, "auto")
    with pytest.raises(ValueError, match="training splits"):
        dm.make_train_loader({"shards": "x", "train": {"train_splits": [{"split": "val_mw"}]}}, None, torch.device("cpu"))


def tiny_run_config(mini_pack, tmp_path: Path, mode: str) -> dict:  # noqa: F811
    shards = mini_pack["out"]
    tok = LatexTokenizerV3.load(shards / "tokenizer_v3.json")
    paths = []
    for i in range(2):
        torch.manual_seed(i)
        t = InkTeXV3Model(get_v3_config("inktex_v3_tiny", vocab_size=len(tok)))
        save_v3_checkpoint(tmp_path / f"t{i}.pt", t, tok, stage="stage_c_human", step=1, epoch=1, metrics={})
        paths.append(str(tmp_path / f"t{i}.pt"))
    cfg = {
        "seed": 3, "shards": str(shards), "teachers": paths, "model": {"preset": "inktex_v3_tiny", "decoder_layers": 1},
        "train": {"teacher_mode": mode, "alpha": 0.7, "temperature": 2.0, "warm_start": True, "total_steps": 3, "samples_per_step": 4,
                  "batch_size": 2, "lr": 1e-3, "warmup_steps": 1, "num_workers": 0, "shuffle_buffer": 8, "eval_every_steps": 2,
                  "save_every_steps": 1, "log_every_steps": 1, "val_batch_size": 4, "val_max_samples": 4,
                  "vision_drop_prob": 0.3, "stroke_drop_prob": 0.1, "vision_feat_weight": 1.0, "fused_feat_weight": 0.5, "final_eval_modes": ["stroke"],
                  "train_splits": [{"split": "train_online_human", "weight": 0.7}, {"split": "train_offline", "weight": 0.3}]},
    }
    return cfg


@pytest.mark.parametrize("mode", dm.TEACHER_MODES)
def test_train_and_resume_on_a_mini_pack(mini_pack, tmp_path: Path, mode):  # noqa: F811
    cfg = tiny_run_config(mini_pack, tmp_path, mode)
    paths = cfg["teachers"]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = tmp_path / "run"
    args = ["--config", str(tmp_path / "c.yaml"), "--output", str(run), "--device", "cpu"]
    res = dm.main([*args, "--max-steps", "2"])
    assert res["step"] == 2 and res["skipped"] == 0
    a, b = res["samples_per_teacher"]
    assert (a == b == res["samples_seen"]) if mode == "ensemble" else (a > 0 and b > 0 and a + b == res["samples_seen"])
    rec = torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)
    assert rec["global_step"] == 2 and rec["ema_updates"] == 2 and len(rec["train_config"]["teacher_sha256"]) == 2

    with pytest.raises(FileExistsError):
        dm.main(args)
    res2 = dm.main([*args, "--resume", str(run / "recovery.pt")])
    assert res2["start_step"] == 2 and res2["step"] == 3 and "val_mw_stroke_only" in res2["last_eval"]
    assert torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)["ema_updates"] == 3
    lines = [json.loads(x) for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in lines] == [2, 3]
    for name in ("best.pt", "latest.pt"):
        assert load_v3_checkpoint(run / name)[2]["stage"] == dm.STAGE

    cfg["teachers"] = paths[::-1]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="teachers differ"):
        dm.main([*args, "--resume", str(run / "recovery.pt")])


def test_init_from_snapshots_and_soup(mini_pack, tmp_path: Path):  # noqa: F811
    cfg, dev = tiny_run_config(mini_pack, tmp_path, "ensemble"), torch.device("cpu")
    cfg["train"]["eval_at_start"] = True
    one = tmp_path / "stage1"
    dm.train(cfg, one, device=dev)
    prev = load_v3_checkpoint(one / "best.pt")[0].state_dict()
    assert not list(one.glob("snapshot_step*.pt"))  # off by default

    seen = {}
    real = dm.ModelEMA

    def spy(student, decay):
        seen["live"], ema = copy.deepcopy(student.state_dict()), real(student, decay)
        seen["ema"], seen["updates"] = copy.deepcopy(ema.shadow.state_dict()), ema.updates
        return ema

    two, cfg2 = tmp_path / "stage2", copy.deepcopy(cfg)
    cfg2["init_from"] = str(tmp_path / "missing.pt")  # the argument wins over the config
    cfg2["train"].update(total_steps=4, snapshot_every_steps=1, eval_every_steps=100, lr=1e-2)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dm, "ModelEMA", spy)
        mp.setattr(dm, "warm_start_from_teacher", lambda *a: pytest.fail("--init-from must not warm start"))
        res = dm.train(cfg2, two, init_from=one / "best.pt", device=dev, max_steps=3)
    assert seen["updates"] == 0 and res["start_step"] == 0 and res["init_from"]["sha256"] == dm.sha256_file(one / "best.pt")
    for k, v in prev.items():
        assert torch.equal(v, seen["live"][k]) and torch.equal(v, seen["ema"][k]), k

    snaps = {n: torch.load(two / f"snapshot_step{n}.pt", map_location="cpu", weights_only=False) for n in (1, 2, 3)}
    for n, snap in snaps.items():
        assert snap["global_step"] == snap["ema_updates"] == n and "score" in snap["metrics"]
        assert "optimizer_state_dict" not in snap and "live_state_dict" not in snap
    assert not torch.equal(snaps[1]["model_state_dict"]["decoder.norm.weight"], snaps[3]["model_state_dict"]["decoder.norm.weight"])

    res = dm.train(cfg2, two, resume=two / "recovery.pt", device=dev)  # resuming ignores init_from and keeps its record
    assert res["start_step"] == 3 and res["init_from"]["path"] == str(one / "best.pt")

    for n, score in ((1, 0.5), (2, 0.1), (3, 0.9), (4, 0.7)):  # known ranking
        snap = torch.load(two / f"snapshot_step{n}.pt", map_location="cpu", weights_only=False)
        snap["metrics"]["score"] = score
        torch.save(snap, two / f"snapshot_step{n}.pt")
    rep = dm.main(["soup", "--run", str(two), "--top", "3", "--output", str(two / "soup_top3.pt"), "--device", "cpu"])
    assert [r["step"] for r in rep["snapshots"]] == [3, 4, 1, 2] and [r["global_step"] for r in rep["soup"]["sources"]] == [3, 4, 1]
    assert rep["beats_best_snapshot"] == (rep["score"] > 0.9) and "val_mw_stroke_only" in rep and (two / "soup_top3.json").is_file()
    load = lambda n: torch.load(two / f"snapshot_step{n}.pt", weights_only=False)["model_state_dict"]["decoder.norm.weight"].double()  # noqa: E731
    got = load_v3_checkpoint(two / "soup_top3.pt")[0].decoder.norm.weight
    assert torch.allclose(got.double(), (load(3) + load(4) + load(1)) / 3, atol=1e-7)
    with pytest.raises(ValueError, match="needs at least"):
        dm.soup_snapshots(one, one / "soup.pt", device=dev)

    with pytest.raises(ValueError, match="only one"):
        dm.train(cfg, tmp_path / "x", resume=two / "recovery.pt", init_from=one / "best.pt", device=dev)
    cfg["model"]["decoder_layers"] = 2
    with pytest.raises(ValueError, match="model_config differs"):
        dm.train(cfg, tmp_path / "y", init_from=one / "best.pt", device=dev)


# --------------------------------------------------------------------------- distilled LaTeX prior


def test_lm_kd_loss_matches_compute_lm_loss_and_vanishes_at_the_teacher():
    torch.manual_seed(0)
    small = {"vocab_size": VOCAB, "max_seq_len": 32, "n_heads": 4, "rerank_layers": 1, "rerank_heads": 4, "dropout": 0.0}
    teacher = LatexPriorV4(LatexPriorV4Config(**small, d_model=48, n_layers=2, d_ff=96)).eval().requires_grad_(False)
    student = LatexPriorV4(LatexPriorV4Config(**small, d_model=32, n_layers=1, d_ff=64))
    ids = torch.cat(pack_l2r_r2l_batch([[7, 8, 9], [10, 11, 12, 13, 14]], max_seq_len=32))
    w = torch.tensor([1.0, 0.5, 1.0, 0.5])
    for weights in (None, w):
        ce = lm_kd_loss(student, teacher, ids, weights, alpha=0.0, temperature=2.0)
        assert float(ce) == pytest.approx(float(student.compute_lm_loss(ids, weights)), rel=1e-5)
        assert abs(float(lm_kd_loss(copy.deepcopy(teacher), teacher, ids, weights, alpha=1.0, temperature=2.0))) < 1e-5
    lm_kd_loss(student, teacher, ids, w, alpha=1.0, temperature=2.0).backward()
    assert student.tok_emb.weight.grad.abs().sum() > 0 and all(p.grad is None for p in teacher.parameters())


def test_mini_latex_prior_exports_to_onnx(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    from v3 import export_onnx_v3 as ex

    torch.manual_seed(0)
    cfg = LatexPriorV4Config(vocab_size=443, **LATEX_PRIOR_PRESETS["mini"])
    lm = LatexPriorV4(cfg)
    used = lm.parameter_count() - sum(p.numel() for p in lm.rerank_head.parameters())
    assert 7.5e6 < used < 8.5e6
    save_ckpt(tmp_path / "lm.pt", lm, cfg, {})
    lm, _ = load_latex_prior_v4(tmp_path / "lm.pt", torch.device("cpu"))
    ex.export_lm(lm, tmp_path / "lm.onnx")
    ex.convert_fp16(tmp_path / "lm.onnx", tmp_path / "lm_fp16.onnx")
    assert 15e6 < (tmp_path / "lm_fp16.onnx").stat().st_size < 18e6
    ids = pack_l2r_r2l_batch([[7, 8, 9], list(range(10, 60))])[0]
    with torch.no_grad():
        ref = lm.encode_and_score_sequences(ids)
    for name, tol in (("lm.onnx", ex.FP32_ATOL), ("lm_fp16.onnx", ex.FP16_LM_ATOL)):
        got = ort.InferenceSession(str(tmp_path / name), providers=["CPUExecutionProvider"]).run(None, {"seq_ids": ids.numpy()})
        assert all(float(abs(g - ref[k].numpy()).max()) < tol for k, g in zip(ex.LM_OUTPUTS, got))
