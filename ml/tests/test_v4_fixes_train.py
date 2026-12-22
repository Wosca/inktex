"""Regression tests for the v4 trainer / shard / uploader audit fixes (CPU only, random weights, no network)."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import zlib

import numpy as np
import pytest
import torch
import yaml

from tests.test_v3_core import _write_cfg, glyph_strokes, mini_pack  # noqa: F401  (mini_pack is a fixture)
from v3 import shards_v3, train_v3
from v3.shards_v3 import AugmentV3Config, InkTeXV3ShardDataset, resolve_v3_shards
from v3.tokenizer_v3 import LatexTokenizerV3
from v4 import build_v4_shards as bld
from v4 import upload_shards_batched as up

LOCAL_CFG = Path(__file__).resolve().parents[1] / "configs/v4_base170m_stage_c_human_local4070ti.yaml"


# --------------------------------------------------------------------------- Resume hyperparameters


def _toy_opt(lr: float = 1e-3, wd: float = 0.05, betas=(0.9, 0.98), no_decay_first: bool = False):
    torch.manual_seed(0)
    w, b = torch.nn.Parameter(torch.randn(4, 3)), torch.nn.Parameter(torch.randn(3))
    groups = [{"params": [w], "lr": lr, "base_lr": lr, "weight_decay": wd},
              {"params": [b], "lr": lr, "base_lr": lr, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups[::-1] if no_decay_first else groups, betas=betas), (w, b)


def _stepped_state() -> dict:
    opt, ps = _toy_opt()
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * 0.5  # mid-schedule
    for _ in range(3):
        for p in ps:
            p.grad = torch.ones_like(p)
        opt.step()
    return opt.state_dict()


def test_resume_config_wins_and_keeps_moments():
    state = _stepped_state()
    same, _ = _toy_opt()
    assert train_v3.load_optimizer_config_wins(same, state) == []
    assert [g["lr"] for g in same.param_groups] == [5e-4, 5e-4]  # an unedited resume restores the checkpoint verbatim

    opt, (w, b) = _toy_opt(lr=2e-3, wd=0.1, betas=(0.8, 0.95))
    notes = train_v3.load_optimizer_config_wins(opt, state)
    assert [g["base_lr"] for g in opt.param_groups] == [2e-3, 2e-3] == [g["lr"] for g in opt.param_groups]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]
    assert all(tuple(g["betas"]) == (0.8, 0.95) for g in opt.param_groups)
    assert len(notes) == 5 and any("weight_decay: checkpoint 0.05 -> config 0.1" in n for n in notes)
    assert float(opt.state[w]["step"]) == 3 and torch.equal(opt.state[w]["exp_avg"], state["state"][0]["exp_avg"])
    assert torch.equal(opt.state[b]["exp_avg_sq"], state["state"][1]["exp_avg_sq"])


def test_resume_group_mismatch_raises():
    state = _stepped_state()
    merged = torch.optim.AdamW([{"params": list(_toy_opt()[1]), "lr": 1e-3, "base_lr": 1e-3, "weight_decay": 0.05}])
    with pytest.raises(ValueError, match="groups differ"):
        train_v3.load_optimizer_config_wins(merged, state)
    with pytest.raises(ValueError, match="order"):  # same count and sizes: plain load_state_dict accepts this one
        train_v3.load_optimizer_config_wins(_toy_opt(no_decay_first=True)[0], state)


# --------------------------------------------------------------------------- Bucketed batching + logging


def test_local_config_keeps_schedule_and_batch_sizes_average_128():
    tr = yaml.safe_load(LOCAL_CFG.read_text(encoding="utf-8"))["train"]
    assert (tr["total_steps"], tr["lr"], tr["warmup_steps"], tr["min_lr_ratio"], tr["eval_every_steps"]) == (2400, 5e-5, 150, 0.05, 400)
    assert tr["batch_size"] * tr["grad_accum"] == 128 and tr["val_batch_size"] == 4 and tr["save_every_steps"] == 100
    widths, sizes = zip(*tr["batch_size_by_width"].items())
    rng = np.random.default_rng(0)
    # Shares of the draws: measured v4-shards width mix x source_upsample, then a wide and a narrow variant
    for share, tol in (((.342, .415, .176, .043, .024), 2.0), ((.1, .25, .3, .2, .15), 3.0), ((.6, .3, .08, .015, .005), 4.0)):
        per_batch = np.array(share) / np.array(sizes)
        acc, steps = 0, []
        for i in rng.choice(len(widths), size=20000, p=per_batch / per_batch.sum()):
            acc += sizes[i]
            if acc >= tr["samples_per_step"]:
                steps.append(acc)
                acc = 0
        assert abs(np.mean(steps) - 128) < tol, (share, np.mean(steps))


def test_bucket_sizes_are_validated():
    with pytest.raises(ValueError, match="batch_size_by_width"):
        train_v3.WidthBucketBatchIterable(None, 4, list, {250: 8})
    with pytest.raises(ValueError, match="batch_size_by_width"):
        train_v3.WidthBucketBatchIterable(None, 4, list, {256: 0})


def test_vram_report_labels_allocated_and_reserved(monkeypatch):
    for name, gb in (("max_memory_allocated", 7), ("max_memory_reserved", 11), ("memory_reserved", 9)):
        monkeypatch.setattr(torch.cuda, name, lambda gb=gb: gb * 1024**3)
    assert train_v3._vram_report(torch.device("cuda")) == "peak_alloc=7.00GB peak_reserved=11.00GB reserved_now=9.00GB"
    assert train_v3._vram_report(torch.device("cpu")) == "vram=n/a"


def test_bucketed_training_resumes_end_to_end(mini_pack, tmp_path, monkeypatch, capsys):  # noqa: F811
    """samples_per_step + batch_size_by_width through train(): window sizes, per-sample gradient mean, resume, bench."""
    windows: list[list[int]] = [[]]
    grads: list[float] = []
    real_collate, real_clip = train_v3.collate_v3_batch, torch.nn.utils.clip_grad_norm_

    def collate(batch, **kw):
        out = real_collate(batch, **kw)
        assert len({shards_v3.select_width_bucket_v3(int(s["image"].shape[2])) for s in batch}) == 1
        if len(batch) and train_seen[0]:
            windows[-1].append(len(batch))
        return out

    def clip(params, max_norm):
        windows.append([])
        g = real_clip(params, max_norm)
        grads.append(float(g))
        return g

    train_seen = [True]
    real_eval = train_v3.greedy_eval_v3

    def evaluate(*a, **k):
        train_seen[0] = False
        try:
            return real_eval(*a, **k)
        finally:
            train_seen[0] = True

    monkeypatch.setattr(train_v3, "collate_v3_batch", collate)
    monkeypatch.setattr(train_v3, "greedy_eval_v3", evaluate)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    common = dict(bucket_train_batches=True, batch_size=2, batch_size_by_width={"256": 4, "512": 3}, samples_per_step=6,
                  extra_eval_modes=[], val_max_samples=2, val_batch_size=2, snapshot_every_steps=0, vision_drop_prob=0.0,
                  stroke_drop_prob=0.0)
    cfg = _write_cfg(tmp_path / "c.yaml", "stage_c_human", **common)
    run = tmp_path / "run"
    args = lambda c, o, *x: ["--config", str(c), "--shards", str(mini_pack["out"]), "--output", str(o), "--device", "cpu", *x]  # noqa: E731
    assert train_v3.main(args(cfg, run))["step"] == 2
    log = capsys.readouterr().out
    assert len(grads) == 2 and all(sum(w) >= 6 > sum(w[:-1]) for w in windows[:2]), windows
    assert re.search(r"step 2/2 .*kd=\d+\.\d% of \d+ micro ", log) and "eval-only" in log and "override" not in log

    # Resume with an edited config: the edit wins, is logged, and training continues from the same step.
    cfg2 = _write_cfg(tmp_path / "c2.yaml", "stage_c_human", **common, weight_decay=0.2, betas=[0.85, 0.97])
    res = train_v3.main(args(cfg2, run, "--resume", str(run / "recovery.pt"), "--total-steps", "3"))
    log = capsys.readouterr().out
    assert res["start_step"] == 2 and res["step"] == 3 and "[resume] override group 0" in log
    ck = torch.load(run / "recovery.pt", map_location="cpu", weights_only=False)
    pg = ck["optimizer_state_dict"]["param_groups"]
    assert {g["weight_decay"] for g in pg} == {0.0, 0.2} and all(tuple(g["betas"]) == (0.85, 0.97) for g in pg)
    assert ck["global_step"] == 3 and float(ck["optimizer_state_dict"]["state"][0]["step"]) == 3

    # Bench: honours the wall clock and writes nothing.
    bench = train_v3.main(args(cfg, tmp_path / "bench", "--resume", str(run / "recovery.pt"), "--bench-steps", "50",
                               "--max-wall-minutes", "1e-9"))
    assert bench["step"] == 4 and bench["paused"] and not list((tmp_path / "bench").iterdir())


def test_samples_per_step_matches_one_big_equal_split(mini_pack, tmp_path, monkeypatch):  # noqa: F811
    """With equal micro-batches, the sample-weighted path must produce the same update as classic grad_accum."""
    common = dict(vision_drop_prob=0.0, stroke_drop_prob=0.0, total_steps=1, eval_every_steps=1, val_max_samples=1, val_batch_size=1,
                  extra_eval_modes=[], batch_size=2, grad_clip=1e9,  # clipping would hide a wrong scale
                  train_splits=[{"split": "train_online_human", "weight": 1.0}])
    out = []
    for name, over in (("accum", {"grad_accum": 3}), ("samples", {"samples_per_step": 5})):
        cfg = _write_cfg(tmp_path / f"{name}.yaml", "stage_c_human", **common, **over)
        train_v3.main(["--config", str(cfg), "--shards", str(mini_pack["out"]), "--output", str(tmp_path / name), "--device", "cpu"])
        out.append(torch.load(tmp_path / name / "recovery.pt", map_location="cpu", weights_only=False)["optimizer_state_dict"]["state"])
    assert out[0].keys() == out[1].keys()
    for k in out[0]:
        assert torch.allclose(out[0][k]["exp_avg"], out[1][k]["exp_avg"], rtol=1e-4, atol=1e-7), k


def test_unequal_micro_batches_are_weighted_per_sample(mini_pack, tmp_path, monkeypatch):  # noqa: F811
    """Micro-batch i has loss c_i * w, so the step's gradient on w must be sum(n_i * c_i) / sum(n_i)."""
    window: list[tuple[int, float]] = []
    checked: list[list[int]] = []
    probe: dict[str, torch.Tensor] = {}
    real_init = train_v3.InkTeXV3Model.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        probe["w"] = self.decoder.norm.bias

    def ce(logits, targets, *_a):
        c = float(3 ** len(window))
        window.append((len(targets), c))
        return logits.sum() * 0 + c * probe["w"][0]

    def clip(_params, _max_norm):
        n, c = np.array(window, dtype=float).T
        assert float(probe["w"].grad[0]) == pytest.approx((n * c).sum() / n.sum(), rel=1e-5)
        checked.append(n.astype(int).tolist())
        window.clear()
        return torch.zeros(())

    monkeypatch.setattr(train_v3.InkTeXV3Model, "__init__", init)
    monkeypatch.setattr(train_v3, "compute_seq_ce", ce)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    monkeypatch.setattr(train_v3, "greedy_eval_v3", lambda *a, **k: {"exact": 0.0, "token_cer": 1.0, "samples": 1})
    cfg = _write_cfg(tmp_path / "c.yaml", "stage_c_human", bucket_train_batches=True, batch_size=2, batch_size_by_width={"256": 5},
                     samples_per_step=12, total_steps=6, eval_every_steps=6,  # epoch tails are smaller than 5
                     extra_eval_modes=[], r2l_weight=0.0, mutual_kd_weight=0.0,
                     mutual_kd_vision_weight=0.0, vision_drop_prob=0.0, stroke_drop_prob=0.0)
    train_v3.main(["--config", str(cfg), "--shards", str(mini_pack["out"]), "--output", str(tmp_path / "run"), "--device", "cpu"])
    assert len(checked) == 6 and any(len(set(w)) > 1 for w in checked), checked


# --------------------------------------------------------------------------- Augmentation seed


def _write_split(root: Path, split: str, metas: list[dict]) -> None:
    (root / split).mkdir(parents=True, exist_ok=True)
    strokes = glyph_strokes(1)
    strip = bld.render_strokes_to_strip_v3(strokes)
    w = bld.ShardWriter(root / split / "shard-00000.tar")
    for i, m in enumerate(metas):
        w.write(f"{i:08d}", {"source": "crohme_train", "latex": "x+1", "normalized_latex": "x+1", "has_strokes": True,
                             "image_width": int(strip.image_width), **m},
                bld.encode_png(strip.image), bld.pack_raw_strokes_npz(strokes, None))
    w.close()


def test_hard_clean_dup_gets_its_own_augmentation(mini_pack, tmp_path):  # noqa: F811
    _write_split(tmp_path, "train_online_human", [{"id": "a"}, {"id": "a", "hard_clean_dup": True}, {"id": "a"}])
    tok = LatexTokenizerV3.load(mini_pack["out"] / "tokenizer_v3.json")
    ds = InkTeXV3ShardDataset(tmp_path, "train_online_human", tok, shuffle_buffer=1, augment=AugmentV3Config(rotation_degrees=8.0), seed=7)
    first, dup, plain = [s["chunk_points"] for s in ds]
    differs = lambda a, b: a.shape != b.shape or not torch.equal(a, b)  # noqa: E731
    assert differs(first, dup)
    assert not differs(first, plain)
    # The historical seed formula, spelled out: anything else would change every other row's augmentation stream
    assert shards_v3._aug_seed(7, 3, {"id": "a"}, 2) == [7, 3, zlib.crc32(b"a"), 2]
    assert shards_v3._aug_seed(7, 3, {"id": "a", "hard_clean_dup": False}, 2) == [7, 3, zlib.crc32(b"a"), 2]


# --------------------------------------------------------------------------- v4 shard build


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _ink(rid: str | None, **extra) -> dict:
    return {**({"id": rid} if rid else {}), "latex": "x+1", "strokes": [s.tolist() for s in glyph_strokes(2)], **extra}


def _build_argv(v3: Path, root: Path) -> list[str]:
    bank = root / "bank"
    _jsonl(bank / "hme100k_audit/hme100k_reclassified.jsonl", [])
    _jsonl(bank / "hires_reaudit/hme100k_disputed_hires.jsonl", [])
    _jsonl(bank / "hires_reaudit/adv_gold_hires.jsonl", [{"id": "ok", "verdict": "verified_clean"}])
    _jsonl(bank / "hires_reaudit/defects_79k_hires.jsonl", [])
    _jsonl(bank / "hires_reaudit/b0_rejected_hires.jsonl", [])
    _jsonl(bank / "adversarial_gold/adv_gold_from_79k.jsonl", [_ink("ok")])
    _jsonl(bank / "adversarial_gold/inkforge_defects_from_79k.jsonl", [])
    # Harvested rows appended to the bank file whose own ids count as wanted
    _jsonl(bank / "stage_b0_bank/b0_verified_from_79k_agree.jsonl",
           [_ink("b0"), _ink("star_dpo:r:1", vlm_verified=False), _ink("star_dpo:r:2")])
    _jsonl(bank / "stage_b0_bank/b0_rejected_from_79k_agree.jsonl", [])
    eval_json = root / "eval.json"
    eval_json.write_text('{"datasets": {}}', encoding="utf-8")
    triage = _jsonl(root / "triage.jsonl", [{"id": "crohme23/train/r0", "triage": {"category": "confirmed_hard_clean"}}])
    return ["--v3-shards", str(v3), "--bank-root", str(bank), "--hme-examples", str(_jsonl(root / "hme.jsonl", [])),
            "--triage-jsonl", str(triage), "--eval-json", str(eval_json), "--out-dir", str(root / "v4")]


def test_interrupted_rebuild_leaves_no_valid_manifest(mini_pack, tmp_path, monkeypatch):  # noqa: F811
    v3, out = mini_pack["out"], tmp_path / "v4"
    monkeypatch.setattr(bld, "build_eval_denylist", lambda *_: set())  # the bank labels here are also val labels
    argv = _build_argv(v3, tmp_path)
    v3_manifest = (v3 / "manifest_v3.json").read_bytes()
    bld.main(argv)
    good = (out / "manifest_v3.json").read_bytes()
    stages = json.loads(good)["stages"]
    assert stages["train_b0_gold_v4"]["samples"] == 1
    assert stages["train_b0_gold_v4"]["dropped_by_reason"] == {"harvested:not_vlm_verified": 2}
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == ["manifest_v3.json", "tokenizer_v3.json"]
    assert resolve_v3_shards(out, "train_online_human")

    # A bad argument fails before the good build is touched.
    for flag in ("--hme-examples", "--triage-jsonl"):
        with pytest.raises(FileNotFoundError):
            bld.main([*argv, flag, str(tmp_path / "missing.jsonl")])
    assert (out / "manifest_v3.json").read_bytes() == good and resolve_v3_shards(out, "train_offline")

    def crash(src_dir, dst_dir, **_):
        assert not (out / "manifest_v3.json").exists()
        raise KeyboardInterrupt

    real_filter = bld.filter_tar_split
    monkeypatch.setattr(bld, "filter_tar_split", crash)
    for _ in range(2):  # a second interrupted attempt must not resurrect anything either
        with pytest.raises(KeyboardInterrupt):
            bld.main(argv)
        for split in ("train_online_human", "val_crohme"):  # shards are on disk; the glob fallback must not serve them
            with pytest.raises(FileNotFoundError, match="rebuild did not finish"):
                resolve_v3_shards(out, split)
    monkeypatch.setattr(bld, "filter_tar_split", real_filter)
    bld.main(argv)
    assert json.loads((out / "manifest_v3.json").read_bytes())["stages"] == stages and not list(out.glob("*.stale"))
    assert (v3 / "manifest_v3.json").read_bytes() == v3_manifest and resolve_v3_shards(v3, "val_crohme")

    with pytest.raises(SystemExit, match="must differ"):
        bld.main([*argv, "--out-dir", str(v3)])


def test_manifest_write_failure_keeps_target_absent(tmp_path, monkeypatch):
    (tmp_path / "manifest_v3.json").write_text('{"old": 1}', encoding="utf-8")
    bld.invalidate_manifest(tmp_path)
    monkeypatch.setattr(bld.os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        bld.write_manifest_atomic(tmp_path, {"new": 1})
    assert not (tmp_path / "manifest_v3.json").exists() and (tmp_path / "manifest_v3.json.stale").exists()


def test_harvested_rows_need_a_vlm_verdict(tmp_path, capsys):
    rows = [_ink("star_dpo:run:r1:0", vlm_verified=False), _ink("star_dpo:run:r1:1", vlm_verified=False),
            _ink(None, inktex_pred="x", p_clean=0.99), _ink("old", inktex_pred="x", p_clean=0.99), _ink("bank")]
    src = _jsonl(tmp_path / "rows.jsonl", rows)
    wanted = {"star_dpo:run:r1:0", "star_dpo:run:r1:1", "old", "bank"}
    res = bld.pack_verified_inkforge_split(tmp_path / "out", "gold", wanted, [src], set(), vlm_verified_ids={"star_dpo:run:r1:1"})
    assert res["samples"] == 2  # the ordinary row and the harvested row that a VLM verified afterwards
    assert res["dropped_by_reason"] == {"harvested:not_vlm_verified": 2, "harvested:no_id": 1}
    assert "REFUSED 3" in capsys.readouterr().out


# --------------------------------------------------------------------------- Uploader


class NotFoundError(Exception):
    """Same class name as modal.exception.NotFoundError."""


class FakeVolume:
    def __init__(self) -> None:
        self.files: dict[str, tuple[bytes, int]] = {}
        self.puts: Counter[str] = Counter()
        self.now = 2_000_000_000
        self.fail: Exception | None = None

    def listdir(self, path: str):
        if self.fail:
            raise self.fail
        hits = [SimpleNamespace(path=k.lstrip("/"), size=len(v), mtime=t) for k, (v, t) in self.files.items() if k.startswith(path + "/")]
        if not hits:
            raise NotFoundError(path)
        return hits

    def read_file(self, path: str):
        yield self.files[path][0]

    @contextmanager
    def batch_upload(self, force: bool = False):
        staged: dict[str, bytes] = {}
        yield SimpleNamespace(put_file=lambda src, dst: staged.__setitem__(dst, Path(src).read_bytes() if isinstance(src, str) else src.read()))
        for dst, data in staged.items():
            self.files[dst] = (data, self.now)
            self.puts[dst.rsplit("/", 1)[1]] += 1


def test_uploader_compares_content_not_size(tmp_path, monkeypatch):
    split = tmp_path / "train_x"
    split.mkdir()
    for i in range(3):
        (split / f"shard-{i:05d}.tar").write_bytes(bytes([i]) * 64)
    vol = FakeVolume()
    up.upload_split(vol, split, "/train_x", files_per_batch=2)
    assert set(vol.files) == {f"/train_x/shard-{i:05d}.tar" for i in range(3)} | {"/train_x/.sha256.json"}
    assert len(json.loads(vol.files["/train_x/.sha256.json"][0])) == 3

    # Nothing changed: no upload, and the cache spares re-reading the files
    vol.puts.clear()
    monkeypatch.setattr(up.hashlib, "sha256", lambda: pytest.fail("cached file was re-hashed"))
    up.upload_split(vol, split, "/train_x")
    monkeypatch.undo()
    assert not vol.puts

    # Rebuilt shard, same size, and an mtime older than the upload (copy2/hardlink): only the hash can tell
    changed = split / "shard-00001.tar"
    changed.write_bytes(b"\x09" * 64)
    os.utime(changed, (1_000_000_000, 1_000_000_000))
    up.upload_split(vol, split, "/train_x")
    assert vol.puts["shard-00001.tar"] == 1 and vol.puts["shard-00000.tar"] == 0
    assert vol.files["/train_x/shard-00001.tar"][0] == b"\x09" * 64
    assert [p.name for p in split.iterdir()] == [f"shard-{i:05d}.tar" for i in range(3)]  # no sidecar inside the split


def test_uploader_without_remote_hashes_uses_mtime(tmp_path):
    split = tmp_path / "s"
    split.mkdir()
    for name, mtime in (("old.tar", 1_000_000_000), ("rebuilt.tar", 1_900_000_000)):
        (split / name).write_bytes(b"a" * 8)
        os.utime(split / name, (mtime, mtime))
    vol = FakeVolume()
    vol.files = {"/s/old.tar": (b"a" * 8, 1_500_000_000), "/s/rebuilt.tar": (b"b" * 8, 1_500_000_000)}
    up.upload_split(vol, split, "/s")
    assert vol.puts["old.tar"] == 0 and vol.puts["rebuilt.tar"] == 1
    assert set(json.loads(vol.files["/s/.sha256.json"][0])) == {"rebuilt.tar"}  # never claim a hash that was not uploaded


def test_uploader_does_not_mistake_an_error_for_an_empty_volume(tmp_path, capsys):
    split = tmp_path / "s"
    split.mkdir()
    (split / "a.tar").write_bytes(b"a")
    vol = FakeVolume()
    vol.fail = ConnectionError("no route")
    with pytest.raises(ConnectionError):
        up.upload_split(vol, split, "/s")
    assert "listdir failed" in capsys.readouterr().out and not vol.puts
