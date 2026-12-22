"""Regression tests for the InkForge v4 DPO, miner, pre-scorer and fine-tuning fixes (CPU, random weights)."""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge import generate_overnight, mine_vlm_dpo_pairs as miner, star_dpo  # noqa: E402
from inkforge.composer import passes_geometry_gate  # noqa: E402
from inkforge.dataset import InkForgeDataset, _write_packed_split, collate_inkforge_batch  # noqa: E402
from inkforge.tokenizer import InkForgeTokenizer  # noqa: E402
from inkforge.v3 import CHECKPOINT_FORMAT, InkForgeV3Config, InkForgeV3Model  # noqa: E402

CPU = torch.device("cpu")
PROMPTS = [f"{a}+{b}={c}" for a in "abcxyz" for b in "123456" for c in "uvw"]


def _tiny_model(seed: int = 0, **overrides) -> tuple[InkForgeTokenizer, InkForgeV3Model]:
    tok = InkForgeTokenizer.default()
    torch.manual_seed(seed)
    cfg = InkForgeV3Config(vocab_size=len(tok), d_model=32, n_heads=4, d_ff=64, enc_layers=1, dec_layers=1,
                           token_roles=InkForgeV3Config.roles_for_tokens(tok.tokens), **overrides)
    return tok, InkForgeV3Model(cfg).eval()


def _set_pen_bias(model: torch.nn.Module, bias: tuple[float, float, float]) -> None:
    with torch.no_grad():
        model.mdn_head.weight[-3:] = 0
        model.mdn_head.bias[-3:] = torch.tensor(bias)


def _save_ckpt(path: Path, tok, model, ema=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": CHECKPOINT_FORMAT, "arch": "inkforge_v3", "step": 777, "config": model.cfg.to_dict(), "tokenizer": tok.to_dict(),
        "model_state_dict": model.state_dict(), "ema_state_dict": (ema or model).state_dict(), "best_val_mdn": -99.0,
    }, path)
    return path


def _write_bank(path: Path, dim: int, n: int = 40) -> Path:
    np.savez(path, mu_bank=np.random.default_rng(1).normal(size=(n, dim)).astype(np.float32))
    return path


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    tok = InkForgeTokenizer.default()
    rng = np.random.default_rng(5)

    def rows(n, writers):
        out = []
        for i in range(n):
            xy = np.cumsum(rng.normal(0.1, 0.15, size=(int(rng.integers(8, 20)), 2)), axis=0)
            xy = (xy - xy[0]).astype(np.float16)
            pen = np.zeros(len(xy), dtype=np.uint8)
            pen[[len(xy) // 2, -1]] = 1
            out.append((tok.encode(PROMPTS[i % len(PROMPTS)]), f"w{i % writers}", i % 3, xy, pen))
        return out

    _write_packed_split(root / "train", rows(48, 6))
    _write_packed_split(root / "val", rows(6, 2))
    tok.save(root / "tokenizer.json")
    return root


# --------------------------------------------------------------------------- star_dpo run loop


class _Run:
    """Drives run_star_dpo with a real tiny policy and replay cache, and scripted rollouts, judge, critic and eval."""

    def __init__(self, monkeypatch, tmp_path, cache_dir):
        tok, model = _tiny_model()
        self.init = _save_ckpt(tmp_path / "init" / "best.pt", tok, model)
        _write_bank(tmp_path / "init" / "writer_styles.npz", model.cfg.style_dim)
        self.model, self.tok, self.out = model, tok, tmp_path / "run"
        self.rounds: list[tuple[list, bytes]] = []
        self.evals: list[float] = []
        self.verdict = lambda i: (True, "x", "ok") if i % 2 == 0 else (False, "y", "wrong_latex")
        self.critic = None
        self.pools: list = []
        self.args = dict(
            init_ckpt=self.init, out_dir=self.out, cache_dir=cache_dir, judge_ckpt=Path("unused"), critic_v4_ckpt=None, v3_tok=None,
            critic_batch_size=4, critic_defect_thresh=0.3, critic_clean_min=0.45, adv_gold_clean_min=0.72, adv_gold_defect_max=0.12,
            adv_gold_out=tmp_path / "gold.jsonl", prompt_bank_jsonl=None, rounds=1, prompts_per_round=6, rollouts_per_prompt=2,
            gen_batch_size=100, judge_batch_size=4, min_judge_prob=0.6, train_batch_size=2, max_updates_per_round=1, rollout_temp=0.4,
            cfg_scale=1.5, dpo_beta=0.003, dpo_pen_weight=1.0, ema_decay=0.5, sft_weight=0.25, replay_weight=0.35, lr=1e-3,
            prompt_mode="mixed", grad_checkpoint=False, seed=42, style_bank=None, prep_workers=0,
        )
        monkeypatch.setattr(star_dpo, "_load_judge_checkpoint", lambda path: (torch.nn.Linear(1, 1), SimpleNamespace(), True))
        monkeypatch.setattr(star_dpo, "build_hard_prompt_pool", lambda *a, **k: list(PROMPTS))
        monkeypatch.setattr(star_dpo, "render_preview_sheets", lambda *a, **k: None)
        monkeypatch.setattr(star_dpo, "_evaluate_fixed_prompts", lambda *a, **k: (self.evals.pop(0), {}))
        monkeypatch.setattr(star_dpo, "_generate_rollouts_chunked", self._generate)
        monkeypatch.setattr(star_dpo, "judge_rollouts_with_inktex", lambda _m, _t, rows, *a, **k: [self.verdict(i) for i in range(len(rows))])

        from v4 import critic_v4

        monkeypatch.setattr(critic_v4, "load_critic_v4", lambda *a, **k: (torch.nn.Linear(1, 1), {}))
        monkeypatch.setattr(critic_v4, "score_rollouts_with_critic_v4", lambda _c, _t, _r, idxs, *a, **k: self.critic(idxs))

    def _generate(self, _model, _tok, enc, zs, *a, **k):
        self.rounds.append((enc, zs.tobytes()))
        t = 5
        s_in = np.zeros((t, 7), dtype=np.float32)
        s_in[0, 6] = 1
        s_in[1:, 5] = 1
        pen = np.array([1, 1, 1, 1, 2])
        d = np.random.default_rng(len(self.rounds)).normal(0, 0.1, size=(2, t)).astype(np.float32)
        trace = {"stroke_inputs": s_in, "target_dx": d[0], "target_dy": d[1], "target_pen": pen}
        ink = [np.cumsum(d.T, axis=0)]
        return [ink] * len(enc), [{"finished": True, "hit_cap": False, "steps": t, "raw_trace": trace}] * len(enc)

    def __call__(self, evals, **overrides):
        self.evals = list(evals)
        star_dpo.run_star_dpo(argparse.Namespace(**{**self.args, **overrides}))


@pytest.fixture
def run(monkeypatch, tmp_path, cache):
    return _Run(monkeypatch, tmp_path, cache)


def test_resumed_round_uses_new_prompts_styles_and_torch_stream(run, monkeypatch):
    torch_draws = []
    real_move = star_dpo._move_optimizer_state

    def spy(optimizer, device):  # called right before the updates of each round
        torch_draws.append(torch.get_rng_state().numpy().tobytes())
        real_move(optimizer, device)

    monkeypatch.setattr(star_dpo, "_move_optimizer_state", spy)
    run([0.1, 0.2], rounds=1)
    before = len(torch_draws)
    run([0.3], rounds=2)
    assert len(run.rounds) == 2
    assert run.rounds[0][0] != run.rounds[1][0], "resume replayed round 1's prompts"
    assert run.rounds[0][1] != run.rounds[1][1], "resume replayed round 1's styles"
    assert torch_draws[0] != torch_draws[before], "resume replayed round 1's torch stream"


def test_worse_round_never_replaces_best_even_after_resume(run):
    run([0.9, 0.1], rounds=1)
    best = torch.load(run.out / "best.pt", weights_only=True)
    assert best["step"] == 0 and best["best_val_mdn"] == -0.9
    for name, weight in run.model.state_dict().items():
        torch.testing.assert_close(best["ema_state_dict"][name], weight, rtol=0, atol=0)
    assert json.loads((run.out / "star_dpo_state.json").read_text())["best_eval_pass"] == 0.9

    run([0.5], rounds=2)
    assert torch.load(run.out / "best.pt", weights_only=True)["step"] == 0
    run([0.95], rounds=3)
    assert torch.load(run.out / "best.pt", weights_only=True)["step"] == 3


def test_harvested_gold_is_labelled_unverified_and_unscored_rows_are_not_used(run):
    from v4.critic_v4 import CRITIC_FORMAT

    # Per prompt pair: InkTeX ok (critic clean), InkTeX wrong. Critic: row 1 crisp, row 3 unscored, row 5 NaN, row 7 ugly.
    def critic(idxs):
        scores = {i: (0.9, 0.01) for i in idxs if i % 2 == 0} | {1: (0.9, 0.01), 5: (float("nan"), 0.0), 7: (0.1, 0.8)}
        del scores[2]
        return scores

    run.critic = critic
    run([0.1, 0.2], critic_v4_ckpt=Path("unused"))
    rows = [json.loads(line) for line in run.args["adv_gold_out"].read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["id"].startswith("star_dpo:run:r1:1:")
    assert row["vlm_verified"] is False and row["critic_format"] == CRITIC_FORMAT
    metrics = [json.loads(line) for line in (run.out / "star_dpo_metrics.jsonl").read_text().splitlines()][-1]
    # Rows 2, 3, 5, 9, 11 have no usable score, so only row 7 is a loser and row 2 is no winner.
    assert metrics["rollout_reasons"] == {"ok": 5, "adv_gold": 1, "critic_unscored": 5, "wrong_latex": 1}
    assert metrics["winners"] == 5 and metrics["dpo_pairs"] == 1


def test_gating_never_approves_a_missing_or_non_finite_critic_score():
    verdicts = [(True, "x", "ok"), (False, "y", "wrong_latex"), (True, "x", "ok"), (False, "", "hit_cap"), (False, "x", "low_conf")]
    fused = star_dpo.apply_critic_v4_gating(verdicts, {2: (float("nan"), float("nan"))})
    assert [r[2] for r in fused] == ["critic_unscored"] * 3 + ["hit_cap", "low_conf"]
    assert not any(ok for ok, _, _ in fused)


@pytest.mark.parametrize("problem", ["missing", "wrong_dim", "explicit_missing", "explicit_wrong_dim"])
def test_v3_policy_rejects_missing_or_mismatched_style_bank(run, tmp_path, problem):
    beside = tmp_path / "init" / "writer_styles.npz"
    explicit = None
    if problem == "missing":
        beside.unlink()
    elif problem == "wrong_dim":
        _write_bank(beside, 7)
    else:
        explicit = tmp_path / "other.npz"
        if problem == "explicit_wrong_dim":
            _write_bank(explicit, 7)
    with pytest.raises((FileNotFoundError, ValueError), match="--style-bank") as err:
        run([0.1, 0.2], style_bank=explicit)
    assert str(explicit or beside) in str(err.value)


def test_v2_policy_keeps_its_style_bank_fallback(tmp_path, monkeypatch):
    fallback = _write_bank(tmp_path / "v2.npz", 64)
    monkeypatch.setattr(star_dpo, "V2_FALLBACK_STYLE_BANK", fallback)
    ckpt = tmp_path / "elsewhere" / "best.pt"
    assert star_dpo._load_style_bank(ckpt, 64, v3=False).shape == (40, 64)
    np.testing.assert_array_equal(star_dpo._load_style_bank(ckpt, 32, v3=False), np.zeros((1, 32)))
    monkeypatch.setattr(star_dpo, "V2_FALLBACK_STYLE_BANK", tmp_path / "none.npz")
    np.testing.assert_array_equal(star_dpo._load_style_bank(ckpt, 64, v3=False), np.zeros((1, 64)))


# --------------------------------------------------------------------------- Rollouts


def test_rollouts_are_length_sorted_within_budget_and_returned_in_caller_order():
    calls = []

    class Fake:
        cfg = SimpleNamespace(max_stroke_points=512)

        def generate_batch(self, tok_t, *, style_z, max_steps, **kwargs):
            lengths = tok_t.ne(0).sum(1).tolist()
            calls.append((lengths, max_steps))
            return [(n, float(z)) for n, z in zip(lengths, style_z[:, 0])], [{"id": float(z)} for z in style_z[:, 0]]

    lengths = np.random.default_rng(0).integers(3, 45, size=300).tolist()
    zs = np.arange(300, dtype=np.float32)[:, None]
    strokes, meta = star_dpo._generate_rollouts_chunked(
        Fake(), SimpleNamespace(pad_id=0), [[7] * n for n in lengths], zs, CPU, temperature=0.4, cfg_scale=1.5)
    assert strokes == [(n, float(i)) for i, n in enumerate(lengths)]
    assert [m["id"] for m in meta] == list(range(300))
    assert [n for chunk, _ in calls for n in chunk] == sorted(lengths)
    assert all(len(chunk) * cap <= 45056 and cap == min(512, 30 * max(chunk) + 96) for chunk, cap in calls)


def test_rollout_stopped_by_the_per_prompt_cap_is_a_hit_cap():
    tok, model = _tiny_model()
    _set_pen_bias(model, (50.0, 0.0, -50.0))  # never ends
    enc = [tok.encode("x"), tok.encode("y")]
    strokes, meta = star_dpo._generate_rollouts_chunked(
        model, tok, enc, np.zeros((2, model.cfg.style_dim), dtype=np.float32), CPU, temperature=0.4, cfg_scale=1.0)
    cap = 30 * len(enc[0]) + 96
    assert cap < model.cfg.max_stroke_points
    assert all(m["steps"] == cap and m["hit_cap"] and not m["finished"] for m in meta)
    rows = [{"latex": "x", "strokes": s, "finished": m["finished"]} for s, m in zip(strokes, meta)]
    verdicts = star_dpo.judge_rollouts_with_inktex(torch.nn.Linear(1, 1), None, rows, CPU)
    assert [v[2] for v in verdicts] == ["hit_cap", "hit_cap"]


# --------------------------------------------------------------------------- Parallel ink prep


def _ink_rows(n: int, seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        strokes, x = [], 0.0
        for _ in range(int(rng.integers(1, 5))):
            pts = np.cumsum(rng.normal(0, 0.12, size=(int(rng.integers(1, 40)), 2)), axis=0) + (x, 0)
            strokes.append(pts.astype(np.float64))
            x += float(rng.uniform(0.6, 1.4))
        rows.append({"id": f"row{i}", "latex": "x+1=y", "strokes": strokes, "finished": i % 7 != 3})
    if n > 2:
        rows[1]["strokes"] = [np.zeros((0, 2)), rows[1]["strokes"][0], np.zeros((2, 2))]
        rows[2]["strokes"] = []  # fails the geometry gate
    return rows


class _RecordingJudge(torch.nn.Module):
    """Stands in for InkTeX v2/v3: records every input batch and decodes a digest of the ink."""

    def __init__(self):
        super().__init__()
        self.decoder = SimpleNamespace(decode_greedy_cached=self._decode)
        self.batches = []

    def encode(self, **inputs):
        inputs.pop("modality_mode")
        self.batches.append({k: v.clone() for k, v in inputs.items()})
        return inputs["images"], None, None

    def _decode(self, mem, _mask, **kwargs):
        return (mem.flatten(1).sum(1).long() % 50 + 3).unsqueeze(1).repeat(1, 2)


_TOK = SimpleNamespace(bos_l2r_id=1, eos_id=2, pad_id=0, decode=lambda ids: " ".join(map(str, ids)))


@pytest.fixture(scope="module")
def pool():
    from inkforge.ink_prep import InkPrepPool

    with InkPrepPool(2, min_items=4, chunk_items=3) as shared:
        yield shared


def _assert_same_batches(a: list[dict], b: list[dict]) -> None:
    assert len(a) == len(b) > 1
    for left, right in zip(a, b):
        assert left.keys() == right.keys()
        for key in left:
            assert left[key].dtype == right[key].dtype and torch.equal(left[key], right[key]), key


@pytest.mark.parametrize("judge_v3", [True, False])
def test_parallel_judge_matches_serial(pool, judge_v3):
    rows = _ink_rows(20)
    assert sum(passes_geometry_gate(r["latex"], r["strokes"]) for r in rows) > 8
    results = []
    for prep_pool in (None, pool):
        judge = _RecordingJudge()
        out = star_dpo.judge_rollouts_with_inktex(judge, _TOK, rows, CPU, batch_size=4, judge_v3=judge_v3, prep_pool=prep_pool)
        results.append((out, judge.batches))
    assert results[0][0] == results[1][0]
    assert {"hit_cap", "geom_fail", "wrong_latex"} <= {v[2] for v in results[0][0]}
    _assert_same_batches(results[0][1], results[1][1])


def test_parallel_prescore_matches_serial_with_time_key(pool):
    from inkforge import score_synth_with_v3 as scorer

    recs = []
    for r in _ink_rows(12):
        if r["strokes"]:
            strokes = [{"points": [{"x": float(x), "y": float(y), "time": 7.0 * j + 100 * s} for j, (x, y) in enumerate(st)]}
                       for s, st in enumerate(r["strokes"]) if len(st)]
            recs.append({"id": r["id"], "latex": r["latex"], "strokes": strokes})
    assert [t[0] for t in scorer._extract_times(recs[0])] == [100.0 * s for s in range(len(recs[0]["strokes"]))]
    results = []
    for prep_pool in (None, pool):
        judge = _RecordingJudge()
        results.append((scorer.score_chunk(recs, judge, _TOK, CPU, batch_size=4, prep_pool=prep_pool), judge.batches))
    assert results[0][0] == results[1][0]
    _assert_same_batches(results[0][1], results[1][1])


def _worker_state(_item) -> tuple:
    return os.getpid(), os.environ["CUDA_VISIBLE_DEVICES"], torch.get_num_threads(), torch.cuda.is_initialized()


def test_pool_is_reused_isolated_bounded_and_propagates_errors(monkeypatch):
    from inkforge.ink_prep import InkPrepPool, prepare_score_row

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # inherited by the workers unless their initializer hides the GPU
    drawn = []

    class Lazy(list):
        def __iter__(self):
            for i in range(40):
                drawn.append(i)
                yield i

    assert not InkPrepPool(0).use_for(10**6) and not InkPrepPool(4).use_for(3) and InkPrepPool(4).use_for(1000)
    with InkPrepPool(2, chunk_items=1) as fresh:
        stream = fresh.map(_worker_state, Lazy())
        first = next(stream)
        assert len(drawn) <= 6
        states = [first, *stream]
        assert len(states) == 40
        assert {s[1:] for s in states} == {("-1", 1, False)}
        executor = fresh._executor
        with pytest.raises(TypeError):
            list(fresh.map(prepare_score_row, [(None, None)]))
        again = list(fresh.map(_worker_state, range(4)))
        assert fresh._executor is executor
        assert {s[0] for s in states + again} <= set(executor._processes) and os.getpid() not in {s[0] for s in states}
    assert fresh._executor is None


def test_worker_reports_raster_failure_like_the_serial_path(monkeypatch):
    from inkforge.ink_prep import prepare_judge_row
    from v3 import eval_v3

    def broken(_row):
        raise ValueError("raster")

    strokes = _ink_rows(1)[0]["strokes"]
    assert prepare_judge_row((strokes, 5, True)) is not None
    monkeypatch.setattr(eval_v3, "_row_vision", broken)
    assert prepare_judge_row((strokes, 5, True)) is None


# --------------------------------------------------------------------------- Miner


def _verdict(**overrides) -> dict:
    return {"ok": True, "exact": True, "latex": "x", "legibility": 5, "naturalness": 4,
            "overlap_or_clipping": False, "baseline_drift": False, **overrides}


def _judge_args(tmp_path: Path, rollouts: Path) -> argparse.Namespace:
    key = tmp_path / "key.txt"
    key.write_text("test-key", encoding="utf-8")
    return argparse.Namespace(api_key_file=key, out_dir=tmp_path / "judged", rollouts_jsonl=rollouts, max_prompts=0, rpm=1e6,
                              tiles_per_call=2, workers=1, reasoning_effort="minimal", min_legibility=4)


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_vlm(monkeypatch):
    """Answers each tile from `verdicts[stroke marker]`; the marker is the first x coordinate."""
    verdicts: dict[float, object] = {}
    monkeypatch.setattr(miner, "render_blind_audit_grid", lambda tiles: [round(float(t[0][0, 0]), 3) for t in tiles])

    def audit(markers, _targets, _key, **kwargs):
        answers = [verdicts.get(m, _verdict()) for m in markers]
        if any(a is RuntimeError for a in answers):
            raise RuntimeError("grid failed")
        return {i: a for i, a in enumerate(answers, 1) if a is not None}, "fake-vlm"

    monkeypatch.setattr(miner, "call_openrouter_audit_grid", audit)
    return verdicts


def _cand(marker: float, idx: int, **extra) -> dict:
    points = [{"x": round(marker + 0.1 * j, 4), "y": 0.1234 * j, "time": 1.5 * j} for j in range(4)]
    return {"rollout_idx": idx, "temp": 0.4, "passes_geometry": True, "style_z": [0.1], "strokes": [{"id": "0", "points": points}], **extra}


def test_verified_bank_only_accepts_crisp_exact_unclipped_ink(tmp_path, fake_vlm):
    cases = [
        (_verdict(), {}, True),
        (_verdict(legibility=4), {}, True),
        (_verdict(legibility=1), {}, False),
        (_verdict(legibility=3), {}, False),
        (_verdict(legibility=None), {}, False),
        (_verdict(overlap_or_clipping=True), {}, False),
        (_verdict(exact=False, ok=False), {}, False),
        (_verdict(), {"passes_geometry": False}, False),
    ]
    rollouts = tmp_path / "rollouts.jsonl"
    score = {"pred": "y", "vlm_norm_exact": False}
    with rollouts.open("w", encoding="utf-8") as f:
        for i, (verdict, extra, _) in enumerate(cases):
            fake_vlm[float(i + 1)] = verdict
            row = {"prompt_id": f"p{i}", "latex": "x", "candidates": [_cand(float(i + 1), 0, inktex_v3_score=score, **extra)]}
            f.write(json.dumps(row) + "\n")
    args = _judge_args(tmp_path, rollouts)
    miner.run_judge_stage(args)
    expected = [f"p{i}:r0" for i, case in enumerate(cases) if case[2]]
    assert [r["id"] for r in _read(args.out_dir / "verified_bank.jsonl")] == expected
    assert [r["id"] for r in _read(args.out_dir / "adversarial_gold.jsonl")] == expected
    assert len(_read(args.out_dir / "judged_prompts.jsonl")) == len(cases)


@pytest.mark.parametrize("failure", [RuntimeError, None, {**_verdict(ok=False, exact=False, legibility=None), "missing": True}])
def test_unjudged_tile_is_never_a_loser_and_the_prompt_is_retried(tmp_path, fake_vlm, failure):
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(json.dumps({"prompt_id": "p", "latex": "x", "candidates": [_cand(1.0, 0), _cand(2.0, 1)]}) + "\n", encoding="utf-8")
    fake_vlm[2.0] = failure
    args = _judge_args(tmp_path, rollouts)
    miner.run_judge_stage(args)
    for name in ("dpo_pairs", "verified_bank", "judged_prompts"):
        assert _read(args.out_dir / f"{name}.jsonl") == []
    fake_vlm[2.0] = _verdict(ok=False, exact=False, legibility=2)
    miner.run_judge_stage(args)
    pair, = _read(args.out_dir / "dpo_pairs.jsonl")
    assert (pair["chosen"]["rollout_idx"], pair["rejected"]["rollout_idx"]) == (0, 1)


def test_mined_pair_carries_the_exact_sampled_actions_into_the_dpo_loss(tmp_path, monkeypatch, fake_vlm):
    tok, model = _tiny_model()
    _set_pen_bias(model, (2.0, 1.0, 0.0))
    traces, styles = [], []
    real = model.generate_batch

    def spy(tokens, *, style_z, **kwargs):
        strokes, meta = real(tokens, style_z=style_z, **kwargs)
        for i, m in enumerate(meta):
            m["finished"] = True
            traces.append((tokens[i][tokens[i].ne(tok.pad_id)].tolist(), style_z[i].numpy().copy(), copy.deepcopy(m.get("raw_trace"))))
        return strokes, meta

    # A plain attribute keeps the class name that generate_verified_cells uses to detect v3.
    model.generate_batch = spy
    monkeypatch.setattr(miner, "_load_generator_checkpoint", lambda *a: (model, tok, {}))
    monkeypatch.setattr(miner, "sample_writer_latents", lambda n, dim, rng, bank=None: styles.append(rng.normal(size=(n, dim))) or styles[-1].astype(np.float32))
    monkeypatch.setattr(generate_overnight, "passes_geometry_gate", lambda *a, **k: True)
    _write_bank(tmp_path / "writer_styles.npz", model.cfg.style_dim)
    prompts = tmp_path / "prompts.jsonl"
    latex = ["x+y=2", r"\begin{bmatrix} a & b \\ c & 1 \end{bmatrix}"]
    prompts.write_text("".join(json.dumps({"id": f"p{i}", "latex": t}) + "\n" for i, t in enumerate(latex)), encoding="utf-8")
    rollouts = tmp_path / "rollouts.jsonl"
    torch.manual_seed(0)
    miner.run_generate_stage(argparse.Namespace(
        rollouts_jsonl=rollouts, inkforge_ckpt=tmp_path / "ckpt.pt", style_bank=None, prompts_jsonl=prompts, max_prompts=0, seed=1, v3_ckpt=None,
        rollouts_per_prompt=2, prompt_batch_size=8, max_chunk_seqs=64, temp_min=0.3, temp_max=0.5, cfg_scale=1.0))
    rows = _read(rollouts)
    assert {len(r["candidates"][0]["raw_actions"]["cells"]) for r in rows} == {1, 4}
    for r in rows:
        assert len({json.dumps(c["style_z"]) for c in r["candidates"]}) == 1, "candidates of one prompt must share a writer"
        for marker, c in enumerate(r["candidates"], 1):  # tag each rollout for the fake VLM
            c["strokes"][0]["points"][0]["x"] = float(marker)
    rollouts.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fake_vlm[2.0] = _verdict(ok=False, exact=False, legibility=2)
    args = _judge_args(tmp_path, rollouts)
    miner.run_judge_stage(args)
    pairs = _read(args.out_dir / "dpo_pairs.jsonl")
    assert len(pairs) == len(rows) == 2

    def matches(item) -> bool:
        return any(
            ids == item["token_ids"].tolist() and np.array_equal(z, item["style_z"])
            and all(np.array_equal(raw[k], item[k]) and item[k].dtype == raw[k].dtype for k in raw)
            for ids, z, raw in traces)

    items = [it for pair in pairs for it in miner.load_dpo_pair_items(pair)]
    assert items and all(matches(it) for pair in items for it in pair)
    for side in zip(*items):
        batch = star_dpo.collate_rollout_items(side, tok.pad_id)
        assert model.sequence_log_prob(**batch, mask_illegal_eos=True).isfinite().all()


def test_judge_keeps_pending_rollouts_on_disk_and_reads_identical_rows(tmp_path):
    import tracemalloc

    rng = np.random.default_rng(0)

    def cand(i):
        pts = [{"x": round(float(x), 4), "y": round(float(y), 4), "time": round(float(t), 2)} for x, y, t in rng.normal(size=(300, 3))]
        return {"rollout_idx": i, "strokes": [{"id": "0", "points": pts}]}

    n = 25
    path = tmp_path / "rollouts.jsonl"
    with path.open("w", encoding="utf-8", newline="\r\n") as f:
        for i in range(n):
            f.write(json.dumps({"prompt_id": f"p{i}", "latex": r"\alpha é", "candidates": [cand(k) for k in range(4)]}, ensure_ascii=False) + "\n\n")
    parsed = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    with path.open("rb") as f:
        tracemalloc.start()
        nested = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        before = tracemalloc.get_traced_memory()[0] / (4 * n)
        del nested
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        offsets = miner.index_pending_prompts(f, {"p0", "p3"})
        after = (tracemalloc.get_traced_memory()[0] - base) / (4 * n)
        tracemalloc.stop()
        print(f"bytes per pending rollout: {before:,.0f} -> {after:,.1f}")
        assert before > 50_000 and after < 100
        assert miner.read_prompts_at(f, offsets) == [r for r in parsed if r["prompt_id"] not in ("p0", "p3")]
        f.seek(0)
        assert len(miner.index_pending_prompts(f, set(), 3)) == 3
    assert miner.index_pending_prompts(io.BytesIO(b""), set()) == []


# --------------------------------------------------------------------------- Dataset, DNA navigator, fine-tuning


def test_dataset_pickles_without_memmaps_and_workers_match_in_process(cache):
    ds = InkForgeDataset(cache, augment=False)
    blob = pickle.dumps(ds)
    state = pickle.loads(blob).__dict__
    assert ds.points_xy.tobytes() not in blob
    for name in ("points_xy", "points_pen", "tokens"):
        assert isinstance(state[name], np.memmap)
        np.testing.assert_array_equal(state[name], getattr(ds, name))
    batches = [list(DataLoader(ds, batch_size=8, collate_fn=collate_inkforge_batch, num_workers=w)) for w in (0, 2)]
    assert len(batches[0]) == len(batches[1]) == 6
    for a, b in zip(*batches):
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_dna_navigator_encodes_each_rows_own_ink(cache):
    from inkforge.dataset import extract_style_strokes
    from inkforge.train_dna_style_navigator import extract_style_latents

    _, model = _tiny_model()
    ds = InkForgeDataset(cache, augment=False, cfg=model.cfg)
    rows = np.array([3, 11, 20])
    latents, kept = extract_style_latents(model, cache, rows, CPU, batch_size=2)
    np.testing.assert_array_equal(kept, rows)
    parts = [extract_style_strokes(ds._get_raw_strokes(int(i)), max_strokes=model.cfg.style_max_strokes,
                                   points_per_stroke=model.cfg.style_points) for i in rows]
    with torch.inference_mode():
        mu, _ = model.style_encoder(*(torch.from_numpy(np.stack(p)) for p in zip(*parts)))
    np.testing.assert_allclose(latents, mu.numpy(), atol=1e-5)


def _train_v3(monkeypatch, *argv) -> None:
    from inkforge.v3 import train_v3

    monkeypatch.setattr(train_v3, "render_previews", lambda *a, **k: None)
    monkeypatch.setattr(train_v3, "InkForgeV3Model", _spy_model(train_v3))
    monkeypatch.setattr(sys, "argv", ["train_v3", *map(str, argv)])
    train_v3.main()


_LOADED: list[dict] = []


def _spy_model(module):
    base = InkForgeV3Model

    class Spy(base):
        def load_state_dict(self, state, *a, **k):
            _LOADED.append({name: weight.clone() for name, weight in state.items()})
            return super().load_state_dict(state, *a, **k)

    return Spy


def test_init_ckpt_fine_tunes_from_ema_with_a_fresh_run_and_workers(cache, tmp_path, monkeypatch):
    tok, model = _tiny_model(seed=1)
    _, ema = _tiny_model(seed=2)
    ckpt = _save_ckpt(tmp_path / "base" / "best.pt", tok, model, ema)
    out = tmp_path / "ft"
    common = ("--cache-dir", cache, "--batch-size", 4, "--num-workers", 2, "--log-every", 1, "--eval-every", 2, "--warmup-steps", 2,
              "--no-grad-checkpoint", "--lr", 1e-4)
    _LOADED.clear()
    _train_v3(monkeypatch, "--init-ckpt", ckpt, "--out-dir", out, "--total-steps", 2, *common)
    assert all(torch.equal(_LOADED[0][k], v) for k, v in ema.state_dict().items())
    logs = [r for r in _read(out / "metrics.jsonl") if r["split"] == "train"]
    assert [r["step"] for r in logs] == [1, 2] and logs[0]["lr"] == pytest.approx(5e-5)
    saved = torch.load(out / "latest.pt", weights_only=True)
    assert saved["step"] == 2 and (out / "best.pt").is_file(), "the source checkpoint's best score must not carry over"
    assert saved["best_val_mdn"] != -99.0
    assert {int(s["step"]) for s in saved["optimizer_state_dict"]["state"].values()} == {2}

    with pytest.raises(FileExistsError, match="--resume"):
        _train_v3(monkeypatch, "--init-ckpt", ckpt, "--out-dir", out, "--total-steps", 2, *common)
    _train_v3(monkeypatch, "--resume", out / "latest.pt", "--total-steps", 3, *common)
    assert torch.load(out / "latest.pt", weights_only=True)["step"] == 3
    with pytest.raises(SystemExit):
        _train_v3(monkeypatch, "--init-ckpt", ckpt, "--resume", out / "latest.pt", *common)


def test_init_ckpt_rejects_foreign_format_and_tokenizer(cache, tmp_path, monkeypatch):
    tok, model = _tiny_model()
    good = torch.load(_save_ckpt(tmp_path / "good.pt", tok, model), weights_only=True)
    for change, match in (({"format": "inkforge-v2"}, "v3 training checkpoint"),
                          ({"tokenizer": InkForgeTokenizer(tok.tokens[5:-1]).to_dict()}, "tokenizers differ")):
        torch.save({**good, **change}, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match=match):
            _train_v3(monkeypatch, "--init-ckpt", tmp_path / "bad.pt", "--out-dir", tmp_path / "o", "--cache-dir", cache)


def test_judge_index_skips_a_half_written_row(capsys):
    good = b'{"prompt_id":"a"}\n'
    fin = io.BytesIO(good + b'{"prompt_id":"b","cand\n' + b'{"prompt_id":"c"}\n')
    offsets = miner.index_pending_prompts(fin, set())
    assert [r["prompt_id"] for r in miner.read_prompts_at(fin, offsets)] == ["a", "c"]
    assert f"byte {len(good)}" in capsys.readouterr().out


def test_miner_refuses_a_missing_style_bank(tmp_path, monkeypatch):
    tok, model = _tiny_model()
    monkeypatch.setattr(miner, "_load_generator_checkpoint", lambda *a: (model, tok, {}))
    with pytest.raises(FileNotFoundError, match="style bank"):
        miner.run_generate_stage(argparse.Namespace(rollouts_jsonl=tmp_path / "r.jsonl", inkforge_ckpt=tmp_path / "ckpt.pt", style_bank=None))
