"""CPU tests for v2.soup_v2 (EMA checkpoint soup) and v2.paired_eval_v2 (paired eval_v2 comparison)."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
import torch

from v2 import paired_eval_v2 as pe
from v2 import soup_v2
from v2.model import InkTeXV2Model, get_v2_config


# --------------------------------------------------------------------------- soup


def _tiny_payload(seed: int, *, step: int = 1000, ema: bool = True) -> dict:
    torch.manual_seed(seed)
    cfg = get_v2_config("inktex_v2_tiny", vocab_size=64, vision_pretrained=False)
    model = InkTeXV2Model(cfg)
    p = {
        "format": soup_v2.CHECKPOINT_FORMAT_V2,
        "stage": "stage_c_cooldown",
        "global_step": step,
        "epoch": 0,
        "model_config": cfg.to_dict(),
        "tokenizer": {"vocab": ["a", "b"]},
        "model_state_dict": model.state_dict(),
        "live_state_dict": model.state_dict(),
        "optimizer_state_dict": {"state": {}},
        "lora_enabled": False,
        "metrics": {},
    }
    if ema:
        p["ema_updates"] = step
    return p


def _save(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / f"{name}.pt"
    torch.save(payload, path)
    return path


def test_format_constant_matches_trainer():
    from v2.train_v2 import CHECKPOINT_FORMAT_V2

    assert soup_v2.CHECKPOINT_FORMAT_V2 == CHECKPOINT_FORMAT_V2


def test_soup_is_exact_mean_and_eval_loadable(tmp_path):
    a, b = _tiny_payload(1), _tiny_payload(2)
    pa, pb = _save(tmp_path, "a", a), _save(tmp_path, "b", b)
    sha_a, sha_b = soup_v2.sha256_file(pa), soup_v2.sha256_file(pb)
    out = tmp_path / "soup" / "soup.pt"
    report = soup_v2.soup_checkpoints([("human", pa), ("synth20", pb)], out, expect_step=1000)

    assert soup_v2.sha256_file(pa) == sha_a and soup_v2.sha256_file(pb) == sha_b
    soup = torch.load(out, map_location="cpu", weights_only=False)
    assert not ({"optimizer_state_dict", "live_state_dict", "scaler_state_dict", "ema_updates"} & set(soup))
    assert soup["soup"]["weights"] == [0.5, 0.5]
    assert [s["sha256"] for s in soup["soup"]["sources"]] == [sha_a, sha_b]
    for k, t in a["model_state_dict"].items():
        got = soup["model_state_dict"][k]
        if t.is_floating_point():
            want = ((t.double() + b["model_state_dict"][k].double()) / 2).to(t.dtype)
            assert torch.equal(got, want), k
        else:
            assert torch.equal(got, t), k
    # same strict load that eval_v2.load_v2_checkpoint performs on model_state_dict
    model = InkTeXV2Model(get_v2_config("inktex_v2_tiny", vocab_size=64, vision_pretrained=False))
    model.load_state_dict(soup["model_state_dict"], strict=True)
    assert soup["format"] == a["format"] and soup["model_config"] == a["model_config"]
    assert report["n_tensors"] == len(a["model_state_dict"])
    assert out.with_suffix(".json").is_file()


def test_soup_of_identical_checkpoints_is_identity(tmp_path):
    a = _tiny_payload(3)
    pa, pb = _save(tmp_path, "a", a), _save(tmp_path, "b", a)
    out = tmp_path / "s.pt"
    soup_v2.soup_checkpoints([("x", pa), ("y", pb)], out)
    soup = torch.load(out, map_location="cpu", weights_only=False)
    for k, t in a["model_state_dict"].items():
        assert torch.equal(soup["model_state_dict"][k], t), k


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda p: p.update(global_step=999), "global_step"),
        (lambda p: p["model_config"].update(decoder_layers=p["model_config"]["decoder_layers"] + 1), "model_config"),
        (lambda p: p.update(tokenizer={"vocab": ["a", "c"]}), "tokenizer"),
        (lambda p: p.update(stage="stage_b_joint"), "stage"),
        (lambda p: p.pop("ema_updates"), "ema_updates"),
        (lambda p: p.update(lora_enabled=True), "LoRA"),
        (lambda p: p["model_state_dict"].pop(next(iter(p["model_state_dict"]))), "state keys"),
    ],
)
def test_soup_refuses_mismatches(tmp_path, mutate, match):
    a, b = _tiny_payload(1), _tiny_payload(2)
    mutate(b)
    pa, pb = _save(tmp_path, "a", a), _save(tmp_path, "b", b)
    with pytest.raises(soup_v2.SoupError, match=match):
        soup_v2.soup_checkpoints([("a", pa), ("b", pb)], tmp_path / "out.pt", verify_model=False)
    assert not (tmp_path / "out.pt").exists()


def test_soup_refuses_differing_integer_buffer_and_shape(tmp_path):
    a, b = _tiny_payload(1), _tiny_payload(2)
    a["model_state_dict"]["extra_counter"] = torch.tensor(3)
    b["model_state_dict"]["extra_counter"] = torch.tensor(4)
    with pytest.raises(soup_v2.SoupError, match="non-floating"):
        soup_v2.check_compatible([a, b], ["a", "b"])
    b["model_state_dict"]["extra_counter"] = torch.tensor([3, 3])
    with pytest.raises(soup_v2.SoupError, match="extra_counter"):
        soup_v2.check_compatible([a, b], ["a", "b"])


def test_soup_protects_inputs_and_existing_output(tmp_path):
    a, b = _tiny_payload(1), _tiny_payload(2)
    pa, pb = _save(tmp_path, "a", a), _save(tmp_path, "b", b)
    with pytest.raises(soup_v2.SoupError, match="overwrite an input"):
        soup_v2.soup_checkpoints([("a", pa), ("b", pb)], pa, overwrite=True)
    with pytest.raises(soup_v2.SoupError, match="twice"):
        soup_v2.soup_checkpoints([("a", pa), ("b", pa)], tmp_path / "o.pt")
    existing = tmp_path / "o.pt"
    existing.write_bytes(b"keep")
    with pytest.raises(soup_v2.SoupError, match="exists"):
        soup_v2.soup_checkpoints([("a", pa), ("b", pb)], existing, verify_model=False)
    assert existing.read_bytes() == b"keep"
    with pytest.raises(soup_v2.SoupError, match="already a soup"):
        soup_v2.check_compatible([a, {**b, "soup": {}}], ["a", "b"])


def test_unverified_ema_opt_in(tmp_path):
    a, b = _tiny_payload(1, ema=False), _tiny_payload(2, ema=False)
    soup_v2.check_compatible([a, b], ["a", "b"], allow_unverified_ema=True)


def test_weights_validation():
    sd = {"w": torch.ones(2)}
    with pytest.raises(soup_v2.SoupError):
        soup_v2.average_state_dicts([sd, sd], [0.7, 0.7])
    out = soup_v2.average_state_dicts([{"w": torch.zeros(2)}, {"w": torch.ones(2)}], [0.25, 0.75])
    assert torch.allclose(out["w"], torch.full((2,), 0.75))


# --------------------------------------------------------------------------- paired comparison


def _run(preds: dict[str, list[tuple[str, str, str]]], **settings) -> dict:
    base = {"mode": "bimodal", "decode": "beam_r2l", "beam_size": 5, "r2l_alpha": 0.4,
            "length_penalty": 0.6, "split": "test", "checkpoint": "x", "checkpoint_step": 1000}
    base.update(settings)
    base["datasets"] = {
        ds: {"metrics": {}, "predictions": [{"id": i, "target": t, "prediction": p, "terminated": True} for i, t, p in rows]}
        for ds, rows in preds.items()
    }
    return base


def test_row_features_slices():
    assert pe.row_features(r"\alpha + 1")["greek"]
    assert pe.row_features(r"\text{if } x > 0")["text"]
    assert not pe.row_features(r"\mathrm{d} x")["text"]          # single letter: notation, not text
    assert pe.row_features(r"\mathrm{max}")["text"]
    assert pe.row_features("{x}")["single_symbol"]
    assert pe.row_features(r"\pi")["single_symbol"] and pe.row_features(r"\pi")["greek"]
    assert not pe.row_features("x+1")["single_symbol"]
    long = "+".join(["x"] * 20)                                   # 39 tokens
    assert not pe.row_features(long)["long40"] and pe.row_features(long + "+y")["long40"]


def test_scoring_matches_eval_v2_score_predictions():
    from v2.eval_v2 import score_predictions

    rows = [{"id": str(i), "target": t, "prediction": p} for i, (t, p) in enumerate([
        (r"\frac{a}{b}", r"\frac{a}{b}"), (r"\text{if } x", "ifx"), ("x^{2}", "x^2"), ("a+b", "a-b"),
        (r"\operatorname{sin} x", r"\sin x"),
    ])]
    m = score_predictions(rows)
    mine = [pe.score_row(r["prediction"], pe.row_features(r["target"])["t_toks"]) for r in rows]
    assert sum(ok for ok, _ in mine) / len(rows) == m["std_v2_exact"]


def test_compare_runs_counts_and_seen():
    ds = {"val_crohme": [("1", "x+1", "x+1"), ("2", r"\alpha", r"\alpha"), ("3", "y", "z"), ("4", "a+b", "a+c")]}
    base = _run(ds)
    cand = _run({"val_crohme": [("1", "x+1", "x+1"), ("2", r"\alpha", "a"), ("3", "y", "y"), ("4", "a+b", "a+b")]})
    seen = {"human": {"x+1", r"\alpha"}, "synth": {"y", "x+1"}}
    rep = pe.compare_runs({"human": base, "synth20": cand}, baseline="human", seen=seen)
    allp = rep["per_dataset"]["val_crohme"]["all"]["vs_baseline"]["synth20"]
    assert (allp["wins"], allp["losses"], allp["both_right"], allp["both_wrong"]) == (2, 1, 1, 0)
    assert rep["per_dataset"]["val_crohme"]["seen"]["runs"]["human"]["n"] == 3
    assert rep["per_dataset"]["val_crohme"]["unseen"]["runs"]["human"]["n"] == 1
    assert rep["per_dataset"]["val_crohme"]["synth_only_seen"]["runs"]["human"]["n"] == 1
    assert rep["per_dataset"]["val_crohme"]["greek"]["vs_baseline"]["synth20"]["losses"] == 1
    assert rep["pooled"]["all"]["runs"]["synth20"]["exact"] == 3
    assert len(rep["discordant_examples"]["synth20"]) == 3
    assert "POOLED" in pe.render_markdown(rep)


def test_compare_runs_rejects_mismatches():
    a = _run({"d": [("1", "x", "x")]})
    with pytest.raises(ValueError, match="settings"):
        pe.compare_runs({"a": a, "b": _run({"d": [("1", "x", "x")]}, r2l_alpha=0.0)}, baseline="a")
    pe.compare_runs({"a": a, "b": _run({"d": [("1", "x", "x")]}, r2l_alpha=0.0)}, baseline="a", allow_setting_diff=True)
    with pytest.raises(ValueError, match="identical rows"):
        pe.compare_runs({"a": a, "b": _run({"d": [("2", "x", "x")]})}, baseline="a")
    with pytest.raises(ValueError, match="target differs"):
        pe.compare_runs({"a": a, "b": _run({"d": [("1", "y", "x")]})}, baseline="a")


def test_mcnemar():
    assert pe.mcnemar_exact_p(0, 0) == 1.0
    assert pe.mcnemar_exact_p(5, 5) == 1.0
    assert abs(pe.mcnemar_exact_p(10, 0) - 2 / 1024) < 1e-12
    assert pe.mcnemar_exact_p(900, 900) == 1.0            # large n must not overflow
    assert 0.0 <= pe.mcnemar_exact_p(1500, 1300) < 1e-3


def _write_shard(path: Path, metas: list[dict]) -> None:
    with tarfile.open(path, "w") as tf:
        for i, m in enumerate(metas):
            data = json.dumps(m).encode()
            info = tarfile.TarInfo(f"{i:06d}.json")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
            blob = b"\x00" * 4
            info = tarfile.TarInfo(f"{i:06d}.npz")
            info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))


def test_seen_index_uses_manifest_and_allowed_sources(tmp_path):
    human_dir = tmp_path / "elsewhere" / "train_online"     # absolute path, like the Stage C manifest
    human_dir.mkdir(parents=True)
    _write_shard(human_dir / "shard-000000.tar", [
        {"source": "crohme_train", "normalized_latex": "x+1"},
        {"source": "mathwriting_synthetic", "normalized_latex": "q+q"},
    ])
    root = tmp_path / "stage_c"
    (root / "train_synth").mkdir(parents=True)
    _write_shard(root / "train_synth" / "shard-000000.tar", [{"source": "inkforge_v3_synth", "normalized_latex": "y"}])
    manifest = {"stages": {
        "train_online": {"directory": str(human_dir), "shards": [{"file": "shard-000000.tar"}]},
        "train_synth": {"directory": "train_synth", "shards": [{"file": "shard-000000.tar"}]},
    }}
    (root / "manifest_v2.json").write_text(json.dumps(manifest), encoding="utf-8")
    idx = pe.build_seen_index(root, ["train_online"], ["train_synth"], ["crohme_train", "inkforge_v3_synth"])
    assert idx["human"] == ["x+1"] and idx["synth"] == ["y"]
    assert idx["stats"]["human"]["excluded_by_source"] == {"mathwriting_synthetic": 1}
    # eval_v2's own seen-check cannot see manifest-relocated human splits and raises
    from v2.eval_v2 import _build_seen_train_labels

    with pytest.raises(ValueError, match="0 training labels"):
        _build_seen_train_labels(root, ("train_online", "train_offline"))
