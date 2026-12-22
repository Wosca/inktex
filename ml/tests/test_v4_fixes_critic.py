"""Audit fixes: InkForgeCriticV4 (mask, pixel scale, bucketing, AUROC, token labels, calibration) + Phase 1 LM prep."""
from __future__ import annotations

import io
import itertools
import json
from pathlib import Path
import random
import sys
import tarfile

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from v3.tokenizer_v3 import LatexTokenizerV3, safe_standardize_v3
from v3.vision_raster_v3 import WIDTH_BUCKETS_V3, render_strokes_to_strip_v3, select_width_bucket_v3, strip_to_array
from v4.critic_v4 import (
    CRITIC_FORMAT,
    VALID_DOMAIN,
    InkForgeCriticV4,
    InkForgeCriticV4Config,
    load_critic_v4,
    prior_correct_probs,
    score_rollouts_with_critic_v4,
    strips_to_unit_range,
)
from v4.prepare_critic_v4_data import TOK_IGNORE, has_token_labels, token_defect_labels
from v4.train_critic_v4 import (
    CriticV4Dataset,
    WidthBucketBatchSampler,
    build_critic_checkpoint,
    collate_critic_batch,
    compute_auroc,
    compute_critic_loss,
    compute_row_buckets,
)

VISION_CFG = {
    "preset": "inktex_v3_125m",
    "vision_backbone": "convnextv2_tiny.fcmae_ft_in22k_in1k_384",
    "vision_pretrained": False,
    "vision_in_chans": 2,
    "vision_fpn_dim": 64,
    "vision_height": 192,
    "vision_max_width": 512,
    "vision_global_layers": 1,
    "vision_global_heads": 4,
    "vision_global_ffn_dim": 128,
    "d_model": 64,
}


def _tiny_cfg(vocab: int = 64) -> InkForgeCriticV4Config:
    return InkForgeCriticV4Config(
        vocab_size=vocab, d_model=64, critic_layers=1, critic_heads=4, critic_ffn_dim=128, dropout=0.0, vision_cfg=dict(VISION_CFG)
    )


@pytest.fixture(scope="module")
def tok() -> LatexTokenizerV3:
    return LatexTokenizerV3.build(["x+1", "a+b=c", r"\frac{x}{y}"], min_frequency=1)


@pytest.fixture(scope="module")
def critic(tok: LatexTokenizerV3) -> InkForgeCriticV4:
    torch.manual_seed(0)
    return InkForgeCriticV4(_tiny_cfg(len(tok)), vision_pretrained=False).eval()


def _strokes(n_chars: int = 3, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for c in range(n_chars):
        t = np.linspace(0, 2 * np.pi, 20)
        out.append(np.stack([c * 1.2 + 0.4 * np.cos(t), 0.5 * np.sin(t) + 0.02 * rng.standard_normal(20)], axis=1))
    return out


# ----------------------------------------------------------------- 1. vision padding mask


class _StubEncoder(nn.Module):
    """Stands in for VisionFPNEncoderV3 with fixed memory; mask uses the v3 convention (True = PADDING)."""

    def __init__(self, mem: torch.Tensor, pad: torch.Tensor) -> None:
        super().__init__()
        self.mem, self.pad = mem, pad

    def forward(self, images: torch.Tensor, image_widths: torch.Tensor):  # noqa: ARG002
        return self.mem, self.pad


def _run_with_memory(model: InkForgeCriticV4, mem: torch.Tensor, pad: torch.Tensor) -> dict[str, torch.Tensor]:
    real = model.vision_encoder
    model.vision_encoder = _StubEncoder(mem, pad)
    try:
        with torch.no_grad():
            return model(torch.zeros(mem.shape[0], 2, 192, 256, dtype=torch.uint8), torch.full((mem.shape[0],), 100), torch.tensor([[1, 5, 6, 0]] * mem.shape[0]))
    finally:
        model.vision_encoder = real


def test_v3_encoder_mask_marks_padding_true(critic: InkForgeCriticV4) -> None:
    enc = critic.vision_encoder
    mask = enc.valid_column_mask(torch.tensor([40, 256]), 2, 3, 16, torch.device("cpu"))
    assert mask[0].any() and not mask[0, 0]  # narrow strip: trailing columns are padding (True)
    assert not mask[1].any()  # full-width strip: nothing is padding


@pytest.mark.parametrize("key", ["verdict_logits", "tok_defect_logits", "defect_cat_logits", "quality_out"])
def test_padding_tokens_do_not_change_output_but_ink_tokens_do(critic: InkForgeCriticV4, key: str) -> None:
    g = torch.Generator().manual_seed(1)
    mem = torch.randn(2, 12, 64, generator=g)
    pad = torch.zeros(2, 12, dtype=torch.bool)
    pad[:, 5:] = True  # tokens 5.. are padding
    base = _run_with_memory(critic, mem, pad)[key]

    junk = mem.clone()
    junk[:, 5:] = 50.0 * torch.randn(2, 7, 64, generator=g)  # cross-attention AND mean pooling must ignore these
    assert torch.allclose(_run_with_memory(critic, junk, pad)[key], base, atol=1e-5)

    ink = mem.clone()
    ink[:, :5] = torch.randn(2, 5, 64, generator=g)  # different ink -> different verdict
    assert not torch.allclose(_run_with_memory(critic, ink, pad)[key], base, atol=1e-4)


def test_real_encoder_ink_change_changes_verdict(critic: InkForgeCriticV4) -> None:
    g = torch.Generator().manual_seed(2)
    imgs = torch.zeros(1, 2, 192, 256, dtype=torch.uint8)
    imgs[..., 60:120, 20:90] = torch.randint(0, 256, (1, 2, 60, 70), generator=g, dtype=torch.uint8)
    toks = torch.tensor([[1, 5, 6, 7]])
    with torch.no_grad():
        a = critic(imgs, torch.tensor([120]), toks)["verdict_logits"]
        imgs2 = imgs.clone()
        imgs2[..., 60:120, 20:90] = 255 - imgs2[..., 60:120, 20:90]
        b = critic(imgs2, torch.tensor([120]), toks)["verdict_logits"]
    assert not torch.allclose(a, b, atol=1e-5)


# ----------------------------------------------------------------- 2. pixel scale + format guard


def test_strip_scaling_single_place(critic: InkForgeCriticV4) -> None:
    u8 = torch.randint(0, 256, (2, 2, 192, 256), dtype=torch.uint8)
    assert torch.allclose(strips_to_unit_range(u8), u8.float() / 255.0)
    unit = u8.float() / 255.0
    assert torch.equal(strips_to_unit_range(unit), unit)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        strips_to_unit_range(u8.float())  # 0-255 floats: scaling skipped somewhere
    with pytest.raises(ValueError):
        strips_to_unit_range(unit - 0.5)
    with pytest.raises(TypeError):
        strips_to_unit_range(u8.long())
    toks = torch.tensor([[1, 5, 6, 0], [1, 7, 8, 9]])
    w = torch.tensor([200, 256])
    with torch.no_grad():
        assert torch.allclose(critic(u8, w, toks)["verdict_logits"], critic(unit, w, toks)["verdict_logits"], atol=1e-5)
        with pytest.raises(ValueError):
            critic(u8.float(), w, toks)


def test_collate_and_strip_to_array_deliver_uint8() -> None:
    strip = render_strokes_to_strip_v3(_strokes())
    arr = strip_to_array(strip)
    assert arr.dtype == np.uint8 and arr.max() > 1
    item = _item(torch.from_numpy(arr), int(strip.image_width), [5, 6])
    b = collate_critic_batch([item])
    assert b["images"].dtype == torch.uint8


@pytest.mark.parametrize("fmt", ["inkforge-critic-v4", None])
def test_old_checkpoint_refused(tmp_path: Path, critic: InkForgeCriticV4, fmt: str | None) -> None:
    ck = {"config": critic.cfg.to_dict(), "model_state_dict": critic.state_dict()}
    if fmt is not None:
        ck["format"] = fmt
    p = tmp_path / "old.pt"
    torch.save(ck, p)
    with pytest.raises(ValueError, match="retrain"):
        load_critic_v4(p, torch.device("cpu"))


def test_new_checkpoint_carries_domain_and_class_weights(tmp_path: Path, critic: InkForgeCriticV4) -> None:
    ck = build_critic_checkpoint(critic.cfg, critic.state_dict(), {"epoch": 1}, torch.tensor([1.0, 1.0, 2.0]))
    assert ck["format"] == CRITIC_FORMAT and ck["valid_domain"] == VALID_DOMAIN == "inkforge_synthetic"
    p = tmp_path / "new.pt"
    torch.save(ck, p)
    model, loaded = load_critic_v4(p, torch.device("cpu"))
    assert loaded["class_weights"] == [1.0, 1.0, 2.0]
    assert model.train_class_weights == (1.0, 1.0, 2.0)


# ----------------------------------------------------------------- 3. width-bucketed batching


def test_bucket_sampler_val_covers_every_row_once_in_single_buckets() -> None:
    rng = np.random.default_rng(0)
    buckets = rng.choice(WIDTH_BUCKETS_V3, size=203)
    s = WidthBucketBatchSampler(buckets, 8, shuffle=False)
    batches = list(s)
    assert len(batches) == len(s)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(203))
    assert all(len({int(buckets[i]) for i in b}) == 1 for b in batches)


def test_bucket_sampler_train_seeded_shuffle() -> None:
    buckets = np.random.default_rng(1).choice(WIDTH_BUCKETS_V3, size=300)
    a = WidthBucketBatchSampler(buckets, 8, shuffle=True, seed=7, drop_last=True)
    b = WidthBucketBatchSampler(buckets, 8, shuffle=True, seed=7, drop_last=True)
    a.set_epoch(3)
    b.set_epoch(3)
    ba, bb = list(a), list(b)
    assert ba == bb and len(ba) == len(a)
    assert all(len(x) == 8 and len({int(buckets[i]) for i in x}) == 1 for x in ba)
    flat = [i for x in ba for i in x]
    assert len(set(flat)) == len(flat)  # no row twice per epoch
    a.set_epoch(4)
    assert list(a) != ba
    # batch order is shuffled across buckets, not bucket after bucket
    seq = [int(buckets[x[0]]) for x in ba]
    assert seq != sorted(seq)


def test_compute_row_buckets_caches(tmp_path: Path) -> None:
    class _DS:
        calls = 0

        def __len__(self) -> int:
            return 5

        def width_bucket(self, i: int) -> int:
            _DS.calls += 1
            return WIDTH_BUCKETS_V3[i % 2]

    p = tmp_path / "b.npz"
    b1 = compute_row_buckets(_DS(), cache_path=p, cache_key="k1")
    assert b1.tolist() == [256, 512, 256, 512, 256] and _DS.calls == 5
    b2 = compute_row_buckets(_DS(), cache_path=p, cache_key="k1")
    assert b2.tolist() == b1.tolist() and _DS.calls == 5
    compute_row_buckets(_DS(), cache_path=p, cache_key="k2")
    assert _DS.calls == 10


def _item(img: torch.Tensor, w: int, body: list[int], labels: list[float] | None = None, has_tok: float = 1.0) -> dict:
    return {
        "img": img, "img_w": w, "body_ids": body, "tok_labels": labels if labels is not None else [0.0] * len(body),
        "verdict_cls": 0, "cat_vec": np.zeros(9, dtype=np.float32), "has_cat": 1.0, "has_tok": has_tok,
        "legibility": 0.8, "naturalness": 0.8, "overlap": 0.0, "drift": 0.0, "origin": "t",
    }


def test_training_batch_matches_deployment_scoring(critic: InkForgeCriticV4, tok: LatexTokenizerV3) -> None:
    """A strip scored through the training collate gets exactly the deployment probabilities."""
    from inkforge.composer import smooth_strokes_catmull_rom

    rows = [{"strokes": _strokes(3, 0), "latex": "x+1"}, {"strokes": _strokes(4, 1), "latex": "a+b=c"}]
    dep = score_rollouts_with_critic_v4(critic, tok, rows, [0, 1], torch.device("cpu"))
    for i, r in enumerate(rows):
        strip = render_strokes_to_strip_v3(smooth_strokes_catmull_rom(r["strokes"], subdivisions=2))
        img = torch.from_numpy(strip_to_array(strip))
        body = tok.encode_body(safe_standardize_v3(r["latex"]))
        b = collate_critic_batch([_item(img, int(strip.image_width), body)])
        assert b["images"].shape[-1] == select_width_bucket_v3(int(strip.image_width))
        with torch.no_grad():
            p = F.softmax(critic(b["images"], b["image_widths"], b["tok_ids"])["verdict_logits"], -1)[0]
        assert dep[i] == pytest.approx((float(p[0]), float(p[2])), abs=1e-5)


# ----------------------------------------------------------------- 4. AUROC with ties


def _auroc_brute(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    tot = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg))
    return tot / (len(pos) * len(neg))


def test_auroc_ties_match_brute_force() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(5, 60))
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        s = np.round(rng.random(n), 1)  # heavy ties
        assert compute_auroc(y, s) == pytest.approx(_auroc_brute(y, s), abs=1e-12)
    assert compute_auroc(np.array([0, 1, 0, 1]), np.full(4, 0.3)) == 0.5
    assert compute_auroc(np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9])) == 0.5
    assert compute_auroc(np.array([0, 0]), np.array([0.1, 0.5])) == 0.5


# ----------------------------------------------------------------- 5. token labels


def _row(**kw) -> dict:
    base = {"has_tok_label": True, "verdict_cls": 2, "defect_categories": ["glyph_confusion"], "offending_tokens": []}
    base.update(kw)
    return base


def test_token_labels_rules() -> None:
    body = ["x", "+", "x", "=", "k"]
    assert token_defect_labels(_row(offending_tokens=["k"]), body) == [0, 0, 0, 0, 1]  # unique occurrence
    assert token_defect_labels(_row(offending_tokens=["x", "x"]), body) == [1, 0, 1, 0, 0]  # flagged as often as it occurs
    assert token_defect_labels(_row(offending_tokens=["x"]), body) == [TOK_IGNORE, 0, TOK_IGNORE, 0, 0]  # which x? ignore
    assert token_defect_labels(_row(offending_tokens=["x", "k"]), body) == [TOK_IGNORE, 0, TOK_IGNORE, 0, 1]
    assert token_defect_labels(_row(offending_tokens=[r"\kappa"]), body) is None  # flagged token not in body
    assert token_defect_labels(_row(offending_tokens=[]), body) is None  # defective, nothing flagged
    # manifests written before the fix carry has_tok_label=True on such rows: still no token loss
    assert token_defect_labels(_row(verdict_cls=1, defect_categories=["baseline_drift"]), body) is None
    assert token_defect_labels(_row(verdict_cls=2, defect_categories=["clean"]), body) is None
    clean = _row(verdict_cls=0, defect_categories=["clean"])
    assert token_defect_labels(clean, body) == [0.0] * 5
    assert token_defect_labels(_row(verdict_cls=1, defect_categories=["clean"]), body) == [0.0] * 5
    assert token_defect_labels(dict(clean, has_tok_label=False), body) is None
    assert has_token_labels(0, ["clean"], []) and has_token_labels(2, ["glyph_confusion"], ["x"])
    assert not has_token_labels(2, ["glyph_confusion"], []) and not has_token_labels(1, [], [])


def test_dataset_and_loss_mask_ambiguous_tokens(tmp_path: Path, tok: LatexTokenizerV3) -> None:
    bank = tmp_path / "bank"
    (bank / "d").mkdir(parents=True)
    rec_lines, offs = [], []
    off = 0
    for i in range(3):
        line = json.dumps({"id": f"r{i}", "strokes": [s.tolist() for s in _strokes(3, i)]}) + "\n"
        offs.append(off)
        off += len(line.encode("utf-8"))
        rec_lines.append(line)
    (bank / "d" / "s.jsonl").write_text("".join(rec_lines), encoding="utf-8", newline="\n")
    std = safe_standardize_v3("x+x+1")
    rows = [
        _row(offending_tokens=["x"]),  # ambiguous
        _row(offending_tokens=["1"]),  # unique
        _row(offending_tokens=["y"]),  # no match
    ]
    man = tmp_path / "m.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            r.update(kind="inkforge", file_rel="d/s.jsonl", byte_offset=offs[i], std_v3=std, origin="b0_rejected_hires")
            f.write(json.dumps(r) + "\n")
    ds = CriticV4Dataset(man, bank, tmp_path / "nohuman", tok)
    batch = collate_critic_batch([ds[i] for i in range(3)])
    body_toks = [tok.tokens[i] for i in tok.encode_body(std)]
    xs = [i for i, t in enumerate(body_toks) if t == "x"]
    one = body_toks.index("1")
    assert batch["tok_mask"][0, xs].eq(0).all() and batch["tok_mask"][0].sum() == len(body_toks) - 2
    assert batch["tok_labels"].min() >= 0
    assert batch["tok_labels"][1, one] == 1 and batch["tok_mask"][1].sum() == len(body_toks)
    assert batch["tok_mask"][2].sum() == 0
    # the loss really ignores masked positions: flipping their logits changes nothing
    out = {
        "verdict_logits": torch.zeros(3, 3), "defect_cat_logits": torch.zeros(3, 9), "quality_out": torch.zeros(3, 4),
        "tok_defect_logits": torch.zeros(3, len(body_toks)),
    }
    _, a = compute_critic_loss(out, batch, torch.tensor([1.0, 1.0, 2.0]))
    out["tok_defect_logits"][0, xs] = 9.0
    out["tok_defect_logits"][2] = -9.0
    _, b = compute_critic_loss(out, batch, torch.tensor([1.0, 1.0, 2.0]))
    assert a["l_tok"] == pytest.approx(b["l_tok"])


# ----------------------------------------------------------------- 5/6. prep end to end


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def _run_prep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, out: str, limit: int, seed: int | None) -> list[dict]:
    from v4 import prepare_critic_v4_data as prep

    bank = tmp_path / "bank"
    if not bank.exists():
        strokes = [[[0, 0], [1, 1]]]
        hires = [
            {"id": "A", "verdict": "true_defect", "label": "x+1"},
            {"id": "B", "verdict": "borderline_minor", "is_defective": True, "label": "x+2"},
            {"id": "C", "verdict": "true_defect", "label": "x+3"},
        ]
        _write_jsonl(bank / "hires_reaudit/b0_rejected_hires.jsonl", hires)
        _write_jsonl(bank / "hires_reaudit/adv_gold_hires.jsonl", [])
        _write_jsonl(bank / "hires_reaudit/defects_79k_hires.jsonl", [])
        _write_jsonl(bank / "stage_b0_bank/b0_rejected_from_79k_agree.jsonl", [{"id": h["id"], "strokes": strokes} for h in hires])
        _write_jsonl(bank / "stage_b0_bank/b0_verified_from_79k_agree.jsonl", [{"id": "D", "latex": "x+4", "strokes": strokes}])
        _write_jsonl(bank / "defect_critic/defect_critic_40k.jsonl", [
            {"id": "A", "defect_categories": ["baseline_drift"], "offending_tokens": []},
            {"id": "B", "defect_categories": ["glyph_confusion"], "offending_tokens": ["x"]},
        ])
        _write_jsonl(bank / "personalization_dna/handwriting_dna_60k.jsonl", [
            {"id": f"h{i}", "sample_idx": i, "writer_id": i % 7, "source": "crohme" if i < 25 else "mathwriting", "latex": "y+1"}
            for i in range(50)
        ])
    argv = ["prep", "--bank-root", str(bank), "--out-dir", str(tmp_path / out), "--human-dna-limit", str(limit)]
    monkeypatch.setattr(sys, "argv", argv + ([] if seed is None else ["--seed", str(seed)]))
    prep.main()
    rows = []
    for name in ("critic_train.jsonl", "critic_val.jsonl"):
        rows += [json.loads(x) for x in (tmp_path / out / name).read_text(encoding="utf-8").splitlines()]
    return rows


def test_prep_token_label_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _run_prep(tmp_path, monkeypatch, "o0", 10, None)
    has_tok = {r["id"]: r["has_tok_label"] for r in rows if r["kind"] == "inkforge"}
    assert has_tok == {"A": False, "B": True, "C": False, "D": True}  # A: defective, nothing flagged -> not all-clean


def test_prep_seeded_human_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _run_prep(tmp_path, monkeypatch, "o1", 10, 5)
    human = sorted(r["sample_idx"] for r in rows if r["kind"] == "human_cache")
    assert len(human) == 10 and human != list(range(10))  # not just the head of the file
    assert human == sorted(r["sample_idx"] for r in _run_prep(tmp_path, monkeypatch, "o2", 10, 5) if r["kind"] == "human_cache")
    assert human != sorted(r["sample_idx"] for r in _run_prep(tmp_path, monkeypatch, "o3", 10, 6) if r["kind"] == "human_cache")


def test_reservoir_sample_is_uniform_and_ordered() -> None:
    from v4.prepare_critic_v4_data import reservoir_sample

    hits = np.zeros(100)
    for s in range(400):
        picked = reservoir_sample(iter(range(100)), 10, random.Random(s))
        idx = [i for i, _ in picked]
        assert idx == sorted(idx) and len(set(idx)) == 10
        hits[idx] += 1
    assert hits[:50].sum() == pytest.approx(hits[50:].sum(), rel=0.15)
    assert [i for i, _ in reservoir_sample(iter(range(4)), 10, random.Random(0))] == [0, 1, 2, 3]


# ----------------------------------------------------------------- 7. scoring failures


def test_scoring_failures_logged_and_absent(critic: InkForgeCriticV4, tok: LatexTokenizerV3, capsys: pytest.CaptureFixture) -> None:
    rows = [{"strokes": _strokes(), "latex": "x+1"}, {"strokes": [], "latex": "x"}, {"strokes": ["garbage"], "latex": "x"}]
    sc = score_rollouts_with_critic_v4(critic, tok, rows, [0, 1, 2], torch.device("cpu"))
    assert set(sc) == {0}
    log = capsys.readouterr().out
    assert "idx=1" in log and "idx=2" in log and "ValueError" in log and "2/3" in log
    with pytest.raises(RuntimeError, match="could not score any"):
        score_rollouts_with_critic_v4(critic, tok, rows, [1, 2], torch.device("cpu"))


# ----------------------------------------------------------------- 8. calibration


def test_prior_correction_arithmetic() -> None:
    w = (1.0, 1.0, 2.0)
    for p_raw, p_true in ((0.30, 0.30 / 1.70), (0.12, 0.12 / 1.88)):
        probs = np.array([[0.5 * (1 - p_raw), 0.5 * (1 - p_raw), p_raw]])
        got = prior_correct_probs(probs, w)
        assert got[0, 2] == pytest.approx(p_true) and got.sum() == pytest.approx(1.0)
    assert 0.30 / 1.70 == pytest.approx(0.176, abs=1e-3) and 0.12 / 1.88 == pytest.approx(0.064, abs=1e-3)
    t = torch.softmax(torch.randn(5, 3), -1)
    assert torch.allclose(prior_correct_probs(t, w), torch.as_tensor(prior_correct_probs(t.numpy(), w), dtype=t.dtype), atol=1e-6)
    assert np.allclose(prior_correct_probs(t.numpy(), (1.0, 1.0, 1.0)), t.numpy(), atol=1e-6)


def test_calibrated_scoring_is_opt_in(critic: InkForgeCriticV4, tok: LatexTokenizerV3) -> None:
    rows = [{"strokes": _strokes(), "latex": "x+1"}]
    raw = score_rollouts_with_critic_v4(critic, tok, rows, [0], torch.device("cpu"))
    with pytest.raises(ValueError, match="class_weights"):
        score_rollouts_with_critic_v4(critic, tok, rows, [0], torch.device("cpu"), calibrated=True)
    cal = score_rollouts_with_critic_v4(critic, tok, rows, [0], torch.device("cpu"), calibrated=True, class_weights=(1.0, 1.0, 2.0))
    p_c, p_d = raw[0]
    full = np.array([[p_c, 1 - p_c - p_d, p_d]])
    exp = prior_correct_probs(full, (1.0, 1.0, 2.0))[0]
    assert cal[0] == pytest.approx((exp[0], exp[2]), abs=1e-5)
    assert cal[0][1] < p_d


# ----------------------------------------------------------------- 9. eval deny-list


def _tar_with_json(path: Path, metas: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tf:
        for i, m in enumerate(metas):
            data = json.dumps(m).encode()
            ti = tarfile.TarInfo(f"{i:05d}.json")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def _deny_sources(tmp_path: Path, *, empty_eval: bool = False, empty_split: str | None = None) -> tuple[Path, Path]:
    shards = tmp_path / "shards"
    for split, tex in (("val_crohme", "a+b"), ("val_mw", "c+d")):
        _tar_with_json(shards / split / "shard-00000.tar", [] if split == empty_split else [{"latex": tex}])
    ev = tmp_path / "eval.json"
    preds = [] if empty_eval else [{"target": "x^{2}"}]
    ev.write_text(json.dumps({"datasets": {"crohme2019": {"predictions": preds}}}), encoding="utf-8")
    return shards, ev


def test_denylist_raises_on_missing_and_empty_sources(tmp_path: Path) -> None:
    from v4.prepare_phase1_lm_data import build_eval_denylist

    with pytest.raises(FileNotFoundError) as ei:
        build_eval_denylist(tmp_path / "nope", tmp_path / "nope.json")
    msg = str(ei.value)
    assert "nope.json" in msg and "val_crohme" in msg and "val_mw" in msg
    assert build_eval_denylist(tmp_path / "nope", tmp_path / "nope.json", allow_missing=True) == set()

    shards, ev = _deny_sources(tmp_path / "ok")
    deny = build_eval_denylist(shards, ev)
    assert {"a+b", "c+d", "x^{2}"} <= deny
    shards, ev = _deny_sources(tmp_path / "e1", empty_eval=True)
    with pytest.raises(FileNotFoundError, match="zero targets"):
        build_eval_denylist(shards, ev)
    shards, ev = _deny_sources(tmp_path / "e2", empty_split="val_mw")
    with pytest.raises(FileNotFoundError, match="val_mw"):
        build_eval_denylist(shards, ev)


def test_phase1_main_fails_before_any_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from v4 import prepare_phase1_lm_data as lm

    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["p", "--v3-shards", str(tmp_path / "s"), "--eval-json", str(tmp_path / "e.json"), "--out-dir", str(out)])
    with pytest.raises(SystemExit):
        lm.main()
    assert not out.exists()


# ----------------------------------------------------------------- rare human boost


def test_rare_human_regex() -> None:
    from v4.prepare_phase1_lm_data import RARE_HUMAN_RE

    for s in (r"\lim_{x\to0}f(x)", r"a\rightarrow b", "-x+1", r"f:A\mapsto B", r"p\Rightarrow q"):
        assert RARE_HUMAN_RE.search(safe_standardize_v3(s)), s
    for s in ("x-1", r"\tau+1", r"\top", r"\limsup_{n}a_{n}", "a+b"):
        assert not RARE_HUMAN_RE.search(safe_standardize_v3(s)), s


def test_rare_human_boost_default_off(tmp_path: Path) -> None:
    from v4.prepare_phase1_lm_data import build_generative_corpus

    texs = [r"\lim_{x\to0}x", "-x+1", "a+b", "x^{2}+y"]
    shards = tmp_path / "shards"
    _tar_with_json(shards / "train_online_human" / "s.tar", [{"id": str(i), "source": "crohme_train", "latex": t} for i, t in enumerate(texs)])
    tk = LatexTokenizerV3.build([safe_standardize_v3(t) for t in texs], min_frequency=1)

    def weights(boost: float | None, name: str) -> list[float]:
        out = tmp_path / name
        out.mkdir()
        kw = {} if boost is None else {"rare_human_boost": boost}
        build_generative_corpus(tk, set(), tmp_path / "bank", tmp_path / "t75.jsonl", shards, tmp_path / "tri.jsonl", out, **kw)
        return sorted(np.concatenate([np.load(out / "lm_train_weights.npy"), np.load(out / "lm_dev_weights.npy")]).tolist())

    assert weights(None, "d") == weights(1.0, "one") == [2.5] * 4
    assert weights(3.0, "b") == [2.5, 2.5, 7.5, 7.5]


# ----------------------------------------------------------------- 10. reranker winner encoded once


def test_rerank_loss_single_encode_matches_double_encode() -> None:
    from v4.latex_prior_v4 import LatexPriorV4, LatexPriorV4Config, pack_l2r_r2l_batch
    from v4.train_latex_prior_v4 import rerank_batch_loss

    torch.manual_seed(0)
    cfg = LatexPriorV4Config(vocab_size=40, d_model=32, n_layers=2, n_heads=4, d_ff=64, rerank_layers=1, rerank_heads=4, dropout=0.0)
    model = LatexPriorV4(cfg).train()
    rng = random.Random(0)
    groups = [[[rng.randrange(4, 40) for _ in range(rng.randint(1, 9))] for _ in range(rng.randint(3, 5))] for _ in range(4)]
    winners = [rng.randrange(len(g)) for g in groups]
    flat = [c for g in groups for c in g]
    gsizes = [len(g) for g in groups]
    l2r, r2l = pack_l2r_r2l_batch(flat, max_seq_len=cfg.max_seq_len)
    w_t = torch.tensor(winners)
    anchor = 0.3

    # The pre-fix computation: winners packed and encoded a second time
    logits, pad_mask, _ = model.score_candidate_groups(l2r, r2l, gsizes)
    old_rr = F.cross_entropy(logits.float().masked_fill(pad_mask, -1e9), w_t)
    wl2r, wr2l = pack_l2r_r2l_batch([g[w] for g, w in zip(groups, winners)], max_seq_len=cfg.max_seq_len)
    old_anc = 0.5 * model.compute_lm_loss(wl2r) + 0.5 * model.compute_lm_loss(wr2l)
    old = old_rr + anchor * old_anc
    old.backward()
    g_old = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    model.zero_grad(set_to_none=True)

    new, new_rr, new_anc, _ = rerank_batch_loss(model, l2r, r2l, gsizes, w_t, anchor)
    new.backward()
    assert new.item() == pytest.approx(old.item(), rel=1e-5)
    assert new_anc.item() == pytest.approx(old_anc.item(), rel=1e-5) and new_rr.item() == pytest.approx(old_rr.item(), rel=1e-6)
    for go, p in zip(g_old, model.parameters()):
        if go is None:
            assert p.grad is None or not p.grad.any()
        else:
            assert torch.allclose(p.grad, go, atol=1e-6, rtol=1e-4)
    _, _, z, _ = rerank_batch_loss(model, l2r, r2l, gsizes, w_t, 0.0)
    assert z.item() == 0.0


def test_bucket_sampler_never_starves_a_small_bucket() -> None:
    buckets = [256] * 6 + [512] * 20
    s = WidthBucketBatchSampler(buckets, 8, shuffle=True, drop_last=True)
    assert len(s) == len(list(s)) == 3 and sorted(i for b in s for i in b if i < 6) == list(range(6))
