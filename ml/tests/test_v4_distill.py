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
    total = mini.parameter_summary()["total"]
    assert 40e6 <= total <= 60e6 and 80 <= total * 2 / 1e6 <= 120
    cfg, tea = mini.config, get_v3_config("inktex_v3_125m")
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
        loss, _, _ = dm.micro_loss(student, teachers, which, batch, dev, cfg, 0)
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


# --------------------------------------------------------------------------- warm start / optimizer


def test_layer_map():
    assert dm.layer_map(14, 4) == [0, 4, 9, 13] and dm.layer_map(6, 4) == [0, 2, 3, 5]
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
    assert not any("test" in str(s["split"]) or str(s["split"]).startswith("val") for s in cfg["train"]["train_splits"])


def test_only_locked_validation_splits_can_be_loaded():
    with pytest.raises(ValueError, match="locked validation"):
        dm.make_val_loader({"shards": "x", "train": {}}, "test_crohme", None, "auto")
    with pytest.raises(ValueError, match="training splits"):
        dm.make_train_loader({"shards": "x", "train": {"train_splits": [{"split": "val_mw"}]}}, None, torch.device("cpu"))


@pytest.mark.parametrize("mode", dm.TEACHER_MODES)
def test_train_and_resume_on_a_mini_pack(mini_pack, tmp_path: Path, mode):  # noqa: F811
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
                  "vision_drop_prob": 0.3, "stroke_drop_prob": 0.1, "final_eval_modes": ["stroke"],
                  "train_splits": [{"split": "train_online_human", "weight": 0.7}, {"split": "train_offline", "weight": 0.3}]},
    }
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
