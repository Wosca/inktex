"""CPU tests for the B5c + LatexPriorV4 fitting / test-evaluation path: deployed baseline, writer-grouped folds, val/test candidate parity,
canonical LM spelling, per-formula decisions, padded fit, nested L2 and fitted-weights provenance."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3 import eval_v3, rerank_2backbone_v3 as r2  # noqa: E402
from v3.tokenizer_v3 import LatexTokenizerV3, safe_standardize_v3  # noqa: E402
from v4 import eval_latex_prior_oof as oof, eval_test_b5c_lm as ev, latex_prior_v4 as lp  # noqa: E402

CPU = torch.device("cpu")
TEXTS = ["x+1", "x-1", "x^{2}", "x^2", r"\frac{a}{b}", r"a\le b", r"a\leq b", "y=x+1", r"\alpha+\beta", "x_{1}+y", "z", r"\sqrt{x+1}"]


@pytest.fixture(scope="module")
def tok() -> LatexTokenizerV3:
    return LatexTokenizerV3.build(TEXTS + [safe_standardize_v3(t) for t in TEXTS], min_frequency=1)


@pytest.fixture(scope="module")
def lm(tok) -> lp.LatexPriorV4:
    torch.manual_seed(0)
    cfg = lp.LatexPriorV4Config(vocab_size=len(tok), max_seq_len=64, d_model=32, n_layers=2, n_heads=4, d_ff=48, dropout=0.0,
                                rerank_layers=1, rerank_heads=4)
    return lp.LatexPriorV4(cfg).eval()


# --------------------------------------------------------------------------- Fake backbone: real eval code, deterministic per-row outputs


class FakeDecoder:
    """Beams and log-probs are a fixed function of (model seed, row, modality), so batching cannot change them."""

    def __init__(self, tok: LatexTokenizerV3, seed: int) -> None:
        self.seed, self.beam_calls = seed, []
        self.layers = [SimpleNamespace(project_memory=lambda m: (m, m))]
        self.bodies = [[tok.token_to_id[c] for c in seq] for seq in
                       (["x", "+", "1"], ["x", "-", "1"], ["x", "^", "{", "2", "}"], ["x", "^", "2"], ["a", r"\leq", "b"], ["z"],
                        ["y", "=", "x", "+", "1"], ["x", "_", "{", "1", "}", "+", "y"], ["x"], ["x", "+", "y"], ["y"], ["a", "b"])]
        self.eos = tok.eos_id

    def _prepare_memory(self, mem, mask):
        return [(mem, mem)], torch.zeros(mem.shape[0], 1, 1, mem.shape[1])

    def _rng(self, mem_row: torch.Tensor, *extra: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, int(mem_row[0, 0]), int(mem_row[0, 1]), *extra])

    def decode_beam_cached(self, mem, mask, *, beam_size, direction="l2r", **_):
        self.beam_calls.append((int(mem[0, 0, 1]), beam_size, direction))
        # Beam 5 is deliberately NOT a prefix of beam 8 (as for real beam search)
        orders = [self._rng(m, beam_size, direction == "r2l").permutation(len(self.bodies))[:beam_size] for m in mem]
        return {"beam_tokens": [[[*self.bodies[k], self.eos] for k in o] for o in orders]}

    def score_sequences_cached(self, hyps, b_idx, kv, bias, *, direction="l2r", max_chunk=96):
        out = [(-self._rng(kv[0][0][b], direction == "r2l", *h).random(len(h) + 1)).tolist() for h, b in zip(hyps, b_idx)]
        return out, out


class FakeModel:
    def __init__(self, tok, seed: int = 1) -> None:
        self.decoder = FakeDecoder(tok, seed)

    def eval(self):
        return self

    def encode(self, *, chunk_points, **_):
        key = (chunk_points[:, 0, :, 0].abs().sum(-1) * 1000).round()
        mems = [torch.stack([key, torch.full_like(key, m)], -1)[:, None] for m in range(3)]
        mask = torch.zeros(len(key), 1, dtype=torch.bool)
        return mems[0], mask, {"vision_mem": mems[1], "vision_mask": mask, "stroke_mem": mems[2], "stroke_mask": mask}


def _rows(n: int, seed: int = 0, writers: int = 6) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        width = float(rng.uniform(20, 900))
        strokes = [np.column_stack([np.linspace(0, width, 24), 20 * np.sin(np.linspace(0, 6, 24) + rng.uniform(0, 6))]).astype(np.float32)]
        out.append({"id": f"r{seed}_{i}", "target": TEXTS[int(rng.integers(len(TEXTS)))], "strokes": strokes, "times": None,
                    "writer_id": f"w{i % writers}", "ink_hash": f"h{seed}_{i}"})
    return out


def _random_items(n: int, seed: int, d: int = 3, n_std: int = 4) -> list[dict]:
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        k = int(rng.integers(1, 9))
        X = np.concatenate([rng.normal(0, 1.0, (k, 1)), rng.normal(0, 2.0, (k, d))], 1)
        ref = int(rng.integers(k))
        stds = [f"f{j}" for j in rng.integers(0, n_std, k)]
        score = X @ np.array([1.0, 0.3, -0.2, 0.1][: d + 1]) + rng.normal(0, 1.0, k)
        items.append({"id": str(i), "X": X - X[ref], "base_pick": ref, "cand_stds": stds,
                      "target_v3": stds[int(np.argmax(score))] if rng.random() < 0.85 else "absent"})
    return items


# --------------------------------------------------------------------------- Baseline, spelling, decision


def test_reference_is_deployed_pick_with_hysteresis(monkeypatch):
    cand = {"body_ids": [5], "std_v3": "x", "sources": {"t_bi5": 0}, "scores": {"t_bi_l2r": [-1.0, -1.0]}}
    row = {"id": "a", "target_v3": "x", "candidates": [cand, {**cand, "std_v3": "y"}]}
    monkeypatch.setattr(oof, "_single_model_b5c_scores", lambda *a: (np.array([0.0, 0.1]), 0, 0.1, 0))  # +0.1 < 0.15 hysteresis
    it = oof.build_base_and_extra_features([row], None, None)[0]
    assert it["base_pick"] == 0
    assert it["X"][:, 0].tolist() == [0.0, 0.1]


def test_2bb_cascade_parameters_are_applied(tok):
    rows = r2._collect_dataset_2backbone(FakeModel(tok, 1), FakeModel(tok, 2), tok, _rows(12), CPU, batch_size=5)
    build = lambda **k: oof.build_base_and_extra_features(rows, None, None, base_mode="2bb_cascade_vi", **k)  # noqa: E731
    default, explicit = build(), build(b_vi_weight=0.35, cascade_tau=2.5)
    assert all(np.array_equal(a["X"], b["X"]) for a, b in zip(default, explicit))
    tiny = oof.build_base_and_extra_features(rows, None, None)
    for off in (build(b_vi_weight=0.0, b_vi_hysteresis=0.15), build(cascade_tau=-1.0), build(b_vi_hysteresis=1e9)):
        assert [i["base_pick"] for i in off] == [i["base_pick"] for i in tiny]
    assert any(not np.allclose(a["X"], b["X"]) for a, b in zip(default, build(b_vi_weight=2.0)))


def test_lm_input_is_canonical_with_raw_fallback(tok, lm):
    raw = [tok.token_to_id[t] for t in ("x", "^", "2")]
    canon = [tok.token_to_id[t] for t in ("x", "^", "{", "2", "}")]
    cand = {"body_ids": raw, "std_v3": "x^{2}"}
    assert lp.lm_input_body(cand, tok) == canon
    assert lp.lm_input_body(cand, tok, spelling="raw") == raw
    for bad in ({**cand, "std_v3": ""}, {**cand, "std_v3": r"\unknowncmd x"}):
        assert lp.lm_input_body(bad, tok) == raw
    assert lp.lm_input_body(cand, tok, max_seq_len=len(canon) + 1) == raw  # canonical form would be truncated
    with pytest.raises(ValueError):
        lp.lm_input_body(cand, None)
    pair = [{"candidates": [cand, {"body_ids": canon, "std_v3": "x^{2}"}]}]
    s_raw = oof.score_val_rows_with_prior(lm, pair, CPU)[0]["lm_bidi_sum"]
    s_can = oof.score_val_rows_with_prior(lm, pair, CPU, tok=tok, spelling="canonical")[0]["lm_bidi_sum"]
    assert abs(s_raw[0] - s_raw[1]) > 1e-3 and s_can[0] == pytest.approx(s_can[1], abs=1e-5)
    assert s_can[1] == pytest.approx(s_raw[1], abs=1e-5)


def test_formula_decision_sums_spellings_and_keeps_reference():
    w = np.array([1.0])
    item = lambda stds, s, ref: {"X": np.array(s)[:, None] - s[ref], "cand_stds": stds, "target_v3": "B", "base_pick": ref}  # noqa: E731
    split = item(["A", "B", "B"], [0.0, -0.3, -0.2], 0)  # A wins alone, B wins by log(e^-0.3 + e^-0.2) = +0.44
    assert oof.decide_picks([split], w, 0.0, "candidate")[0].tolist() == [0]
    assert oof.decide_picks([split], w, 0.0, "formula")[0].tolist() == [2]
    assert oof.decide_picks([split], w, 0.5, "formula")[0].tolist() == [0]
    same = item(["B", "B", "A"], [0.0, 1.0, 0.5], 0)  # the reference already spells the best formula
    assert oof.decide_picks([same], w, 0.0, "formula")[0].tolist() == [0]
    assert oof.decide_picks([split, same], w, 0.0)[1][0].tolist() == [2, 0, 1]
    assert oof.decide_picks([], w, 0.0)[0].tolist() == []
    # Fit and hysteresis choice use the same rule: the formula win is only visible per formula
    assert oof.eval_items([split], w, 0.0)["wins"] == 1 and oof.eval_items([split], w, 0.0, "candidate")["wins"] == 0


# --------------------------------------------------------------------------- Fit, nested CV, LM batching


def _loop_fit(items: list[dict], l2: float) -> np.ndarray:
    """The pre-vectorisation fit (same optimiser settings): one Python loop iteration per row."""
    w = torch.zeros(items[0]["X"].shape[1] - 1, dtype=torch.float64, requires_grad=True)
    rows = []
    for it in items:
        gold = torch.tensor([st == it["target_v3"] for st in it["cand_stds"]])
        if 0 < int(gold.sum()) < len(gold):
            rows.append((torch.from_numpy(it["X"]), gold))
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = 0.5 * l2 * (w * w).sum()
        for X, gold in rows:
            s = X[:, 0] + X[:, 1:] @ w
            loss = loss + torch.logsumexp(s, 0) - torch.logsumexp(s[gold], 0)
        loss = loss / max(1, len(rows))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def test_padded_fit_matches_loop_reference():
    for l2 in (5.0, 80.0):
        items = _random_items(150, 3)
        w, _ = oof.fit_additive_weights(items, l2=l2)
        assert w[0] == 1.0 and np.abs(w[1:]).max() > 1e-3
        np.testing.assert_allclose(w[1:], _loop_fit(items, l2), atol=1e-6)


def test_fit_edge_cases():
    base = {"X": np.array([[0.0, 0.0], [-1.0, 2.0]]), "base_pick": 0, "cand_stds": ["A", "B"]}
    unusable = [{**base, "target_v3": "none"}, {**base, "cand_stds": ["A", "A"], "target_v3": "A"},
                {**base, "X": np.zeros((1, 2)), "cand_stds": ["A"], "target_v3": "A"}]
    w, h = oof.fit_additive_weights(unusable)
    assert w.tolist() == [1.0, 0.0] and np.isfinite(h)
    one = [*unusable, {**base, "target_v3": "B"}]
    w1, _ = oof.fit_additive_weights(one, l2=5.0)
    assert w1[1] > 0
    np.testing.assert_allclose(w1[1:], _loop_fit(one, 5.0), atol=1e-6)
    w0, h0 = oof.fit_additive_weights([{**base, "X": base["X"][:, :1], "target_v3": "B"}])
    assert w0.tolist() == [1.0] and h0 == 0.0


def test_nested_oof_never_uses_the_test_fold():
    items = _random_items(120, 5)
    folds = np.arange(120) % 5
    res = oof.run_oof_and_xfer(items[:70], items[70:], folds)
    assert set(res["nested_l2_per_fold"]) == set("01234") and res["oof_crohme"].keys() >= {"base", "oof", "W", "S"}
    # L2 of fold 0 must not react to fold 0's labels, and the reported score must equal an independent refit on folds 1-4
    noisy = [{**it, "target_v3": "absent"} if f == 0 else it for it, f in zip(items, folds)]
    res2 = oof.run_oof_and_xfer(noisy[:70], noisy[70:], folds)
    assert res2["nested_l2_per_fold"]["0"] == res["nested_l2_per_fold"]["0"]
    hits = {True: 0, False: 0}
    for f in range(5):
        w, h = oof.fit_additive_weights([it for it, k in zip(items, folds) if k != f], l2=res["nested_l2_per_fold"][str(f)])
        for dom in hits:
            part = [it for i, it in enumerate(items) if folds[i] == f and (i < 70) == dom]
            e = oof.eval_items(part, w, h)
            hits[dom] += round(e["new_exact"] * e["n"] / 100)
    assert res["oof_crohme"]["oof"] == round(100 * hits[True] / 70, 2)
    assert res["oof_mw"]["oof"] == round(100 * hits[False] / 50, 2)
    w, h = oof.fit_additive_weights(items, l2=res["best_l2"])
    np.testing.assert_allclose(res["full_weights"], w)
    assert res["full_hyst"] == h


def test_lm_scoring_sorts_by_length_and_restores_order(tok, lm, monkeypatch):
    rng = np.random.default_rng(1)
    rows = [{"candidates": [{"body_ids": rng.integers(5, len(tok), int(n)).tolist()} for n in rng.integers(0, 5, 3) + (40 if i % 2 else 1)]}
            for i in range(12)]
    alone = [oof.score_val_rows_with_prior(lm, [r], CPU)[0] for r in rows]
    cells = []
    real = lp.LatexPriorV4.score_candidate_groups
    monkeypatch.setattr(lp.LatexPriorV4, "score_candidate_groups", lambda self, a, b, g: cells.append(a.numel()) or real(self, a, b, g))
    batched = oof.score_val_rows_with_prior(lm, rows, CPU, batch_groups=6)
    for a, b in zip(alone, batched):
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=2e-4)
    assert min(cells) < 0.25 * max(cells)  # short rows are no longer padded to the long ones


# --------------------------------------------------------------------------- Writer metadata & folds


def test_locked_val_rows_keep_writer_and_ink(monkeypatch, tok):
    class Fake:
        metas = [{"id": "a", "writer_id": "crohme:w1", "ink_hash": "h1"}, {"id": "b"}]

        def __init__(self, *a, **k):
            pass

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return {"id": self.metas[i]["id"], "latex": "x", "normalized_latex": "x"}

    monkeypatch.setattr(eval_v3, "InkTeXV3EvalDataset", Fake)
    rows = eval_v3.load_locked_val_v3(Path("."), "val_crohme", tok, need_vision=True, need_strokes=True)
    assert [(r.get("writer_id"), r.get("ink_hash")) for r in rows] == [("crohme:w1", "h1"), (None, None)]
    # ... and the 2-backbone cache carries them on into build_grouped_folds
    src = _rows(4)
    cached = r2._collect_dataset_2backbone(FakeModel(tok), FakeModel(tok, 2), tok, src, CPU)
    assert [(r["writer_id"], r["ink_hash"]) for r in cached] == [(r["writer_id"], r["ink_hash"]) for r in src]


def test_join_and_writer_fallback(monkeypatch, capsys):
    cache = {s: [{"id": f"{s}{i}", "writer_id": None, "ink_hash": None, "target_v3": f"f{i % 7}"} for i in range(30)] for s in oof.VAL_SPLITS}

    class Fake:
        def __init__(self, shards, split, tok, **k):
            if split == "val_mw":
                raise FileNotFoundError(split)
            self.metas = [{"id": f"{split}{i}", "writer_id": f"w{i // 3}", "ink_hash": f"h{i}"} for i in range(30)]

    monkeypatch.setattr(oof, "InkTeXV3EvalDataset", Fake)
    val = oof.join_group_metadata(cache, Path("shards"), "tok")
    assert [r["writer_id"] for r in val["val_crohme"][:4]] == ["w0", "w0", "w0", "w1"]
    text = capsys.readouterr().out
    assert "val_mw HAS NO WRITER IDS" in text and "val_crohme IS GROUPED" not in text

    # 7 formulas x 10 writers chain into one component -> writer-only groups
    rows = val["val_crohme"]
    folds, rep = oof.build_oof_folds(["val_crohme"] * 30, rows)
    assert rep["grouping"] == "writer" and max(rep["chained_fold_sizes"]) == 30 and rep["fold_sizes"] == [6] * 5
    assert rep["writers_split_across_folds"] == 0 and rep["formulas_split_across_folds"] > 0
    assert all(len({f for f, r in zip(folds, rows) if r["writer_id"] == w}) == 1 for w in {r["writer_id"] for r in rows})
    # No chain -> the normal grouping is kept
    _, rep = oof.build_oof_folds(["val_crohme"] * 30, [{**r, "target_v3": f"g{r['writer_id']}"} for r in rows])
    assert rep["grouping"] == "writer+ink+formula" and rep["formulas_split_across_folds"] == 0


def test_old_cache_formats_give_clear_errors():
    old = {s: [{"id": "a", "candidates": [{"scores": {"bi_l2r": [0.0]}, "sources": {"bi5": 0}}]}] for s in oof.VAL_SPLITS}
    with pytest.raises(ValueError, match="old eval_test_b5c_lm.py --save-cache"):
        oof.validate_rerank_cache(old)
    with pytest.raises(ValueError, match="val_crohme"):
        oof.validate_rerank_cache({"CROHME2019_test": []})


# --------------------------------------------------------------------------- Test-set evaluator


def test_single_backbone_candidates_equal_val_cache(tok):
    rows, model = _rows(23), FakeModel(tok, 1)
    res, cache = ev.evaluate_b5c_and_lm_rows(model, tok, None, rows, CPU, batch_size=4, keep_cache=True)
    assert {(m, k, d) for m, k, d in model.decoder.beam_calls} == {(0, 8, "l2r"), (1, 5, "l2r"), (0, 3, "r2l")}  # no beam-5 decode
    assert [p["id"] for p in res["b5c_union"]["predictions"]] == [r["id"] for r in rows]

    val = r2._collect_dataset_2backbone(FakeModel(tok, 1), FakeModel(tok, 2), tok, rows, CPU, batch_size=7)
    a = oof.build_base_and_extra_features(cache, None, None)
    b = oof.build_base_and_extra_features(val, None, None)
    for row, c, v, ia, ib in zip(rows, cache, val, a, b):
        assert c["writer_id"] == row["writer_id"] and c["target_v3"] == v["target_v3"]
        assert [x["body_ids"] for x in c["candidates"]] == [v["candidates"][i]["body_ids"] for i in ib["idxs"]]
        np.testing.assert_array_equal(ia["X"], ib["X"])
        assert ia["base_pick"] == ib["base_pick"] and ia["anchor_idx"] == ib["anchor_idx"]


def _args(tmp_path: Path, *extra: str) -> list[str]:
    for name, blob in (("v4.pt", b"v4"), ("other.pt", b"other"), ("base.pt", b"base"), ("lm.pt", b"lm"), ("lm2.pt", b"lm2")):
        (tmp_path / name).write_bytes(blob)
    return ["--checkpoint", str(tmp_path / "v4.pt"), "--lm-ckpt", str(tmp_path / "lm.pt"), "--output-dir", str(tmp_path / "out"),
            "--datasets", "val_crohme", "val_mw", "--device", "cpu", "--batch-size", "5", *extra]


@pytest.fixture()
def patched(monkeypatch, tok, lm, tmp_path):
    """Real mains, fake backbone checkpoints: 'base.pt' is a second backbone, everything else the primary one."""
    data = {"val_crohme": _rows(40, 1, writers=20), "val_mw": _rows(35, 2, writers=35)}
    load = lambda path, device, use_ema=True: (FakeModel(tok, 2 if Path(path).name == "base.pt" else 1), tok, {})  # noqa: E731
    monkeypatch.setattr(ev, "load_v3_checkpoint", load)
    monkeypatch.setattr(ev, "load_locked_val_v3", lambda shards, name, *a, **k: data[name])
    for mod in (ev, oof):
        monkeypatch.setattr(mod, "load_latex_prior_v4", lambda path, device: (lm, {}))
    tok.save(tmp_path / "tokenizer_v3.json")
    return data


def test_refit_roundtrip_and_two_backbones(patched, tmp_path, capsys):
    out = tmp_path / "out"
    # 1) val cache written by the test script itself, in the layout the fitting script reads
    ev.main(_args(tmp_path, "--base-checkpoint", str(tmp_path / "base.pt"), "--no-lm", "--save-cache", "--tag", "val"))
    fit = ["--val-cache", str(out / "val_rerank_cache.pt"), "--lm-ckpt", str(tmp_path / "lm.pt"), "--out-json", str(tmp_path / "oof.json"),
           "--weights-json", str(tmp_path / "w.json"), "--shards-dir", str(tmp_path), "--device", "cpu"]
    results = oof.main([*fit, "--b-vi-weight", "0.5", "--cascade-tau", "3"])
    blob = json.loads((tmp_path / "w.json").read_text())
    assert blob["format"] == oof.WEIGHTS_FORMAT and set(blob["entries"]) == set(oof.BASE_MODES)
    entry = blob["entries"]["2bb_cascade_vi"]
    assert (entry["b_vi_weight"], entry["cascade_tau"], entry["lm_spelling"], entry["decision"]) == (0.5, 3.0, "canonical", "formula")
    assert blob["fitted_on"]["primary_sha256"] == ev.sha256_file(tmp_path / "v4.pt")

    # 2) the test script replays exactly the fitted rule on the same rows, for both base modes
    cache = torch.load(out / "val_rerank_cache.pt", weights_only=False)
    raw = cache["val_crohme"]
    for extra, mode, name in (([], "tiny_b5c", "b5c_union_lm"),
                              (["--base-checkpoint", str(tmp_path / "base.pt")], "2bb_cascade_vi", "2bb_cascade_vi_lm")):
        ev.main(_args(tmp_path, "--weights-json", str(tmp_path / "w.json"), *extra))
        payload = json.loads((out / f"inktex_v4_{name}.json").read_text())
        fusion, _ = oof.load_fusion_weights(tmp_path / "w.json", mode)
        assert payload["lm_fusion"]["hysteresis"] == fusion.hysteresis
        lm_model, _ = oof.load_latex_prior_v4("lm", CPU)
        tok = LatexTokenizerV3.load(tmp_path / "tokenizer_v3.json")
        scores = oof.score_val_rows_with_prior(lm_model, raw, CPU, tok=tok, spelling="canonical")
        items = oof.build_base_and_extra_features(raw, scores, None, base_mode=mode, b_vi_weight=0.5, cascade_tau=3.0)
        picks, _ = oof.decide_picks(items, fusion.w, fusion.hysteresis, fusion.decision)
        want = [r["candidates"][it["idxs"][k]]["text"] for r, it, k in zip(raw, items, picks)]
        assert [p["prediction"] for p in payload["datasets"]["val_crohme"]["predictions"]] == want
        assert [p["id"] for p in payload["datasets"]["val_crohme"]["predictions"]] == [r["id"] for r in patched["val_crohme"]]
    assert results["tiny_b5c__lm_only"]["oof_crohme"]["base"] >= 0

    # 3) a single-backbone cache fits tiny_b5c only
    ev.main(_args(tmp_path, "--no-lm", "--save-cache", "--tag", "solo"))
    fit[1] = str(out / "solo_rerank_cache.pt")
    assert "2bb_cascade_vi__lm_only" not in oof.main(fit)

    # 4) other checkpoint or other LM -> refused unless overridden
    for swap in (("--checkpoint", str(tmp_path / "other.pt")), ("--lm-ckpt", str(tmp_path / "lm2.pt"))):
        bad = _args(tmp_path, *swap, "--weights-json", str(tmp_path / "w.json"))
        capsys.readouterr()
        with pytest.raises(SystemExit):
            ev.main(bad)
        assert "belong to other checkpoints" in capsys.readouterr().err
        ev.main([*bad, "--allow-checkpoint-mismatch"])
        assert "mismatch allowed" in capsys.readouterr().out


def test_weights_must_be_named(patched, tmp_path, capsys):
    def refused(*extra: str) -> str:
        with pytest.raises(SystemExit):
            ev.main(_args(tmp_path, *extra))
        return capsys.readouterr().err

    err = refused()
    assert "build-val-cache" in err and "eval_latex_prior_oof" in err
    assert "belong to other checkpoints" in refused("--lm-preset", "v3-tiny")
    assert "only one" in refused("--no-lm", "--lm-weights", "1", "1", "1")
    (tmp_path / "bad.json").write_text(json.dumps({"tiny_b5c__lm_only": {}}))
    assert oof.WEIGHTS_FORMAT in refused("--weights-json", str(tmp_path / "bad.json"))
    assert "part of the fitted rule" in refused("--weights-json", str(tmp_path / "bad.json"), "--lm-hyst", "0.5")
    ev.main(_args(tmp_path, "--lm-weights", "0.1", "0.2", "0.3"))
    fused = json.loads((tmp_path / "out" / "inktex_v4_b5c_union_lm.json").read_text())["lm_fusion"]
    assert (fused["lm_spelling"], fused["decision"], fused["hysteresis"]) == ("raw", "candidate", 0.0)
    with pytest.raises(ValueError, match="build-val-cache"):
        ev.evaluate_b5c_and_lm_rows(None, None, object(), [], CPU)


def test_weights_from_an_overwritten_checkpoint_are_refused(tmp_path):
    ckpt, cache = tmp_path / "m.pt", tmp_path / "cache.pt"
    for p, t in ((cache, 1000), (ckpt, 2000)):
        p.write_bytes(b"x")
        os.utime(p, (t, t))
    meta = {"tiny_checkpoint": str(ckpt)}
    assert oof._checkpoint_changed_since_cache(meta, "tiny", cache)
    assert not oof._checkpoint_changed_since_cache({**meta, "tiny_sha256": "ab"}, "tiny", cache)
    fitted = {"primary_sha256": None, "primary_checkpoint": str(ckpt), "primary_changed_since_cache": True}
    with pytest.raises(ValueError, match="belong to other checkpoints"):
        ev.check_fitted_on(fitted, {"primary": (ckpt, "ab" * 32)})
    ev.check_fitted_on(fitted, {"primary": (ckpt, "ab" * 32)}, allow_mismatch=True)


def test_split_without_writer_ids_warns_even_when_ink_hashes_exist(tmp_path, capsys):
    row = {"id": "a", "ink_hash": "h", "writer_id": None}
    oof.join_group_metadata({"val_crohme": [{**row, "writer_id": "w"}], "val_mw": [row]}, tmp_path, "unused")
    out = capsys.readouterr().out
    assert "val_mw HAS NO WRITER IDS" in out and "val_crohme HAS NO" not in out
