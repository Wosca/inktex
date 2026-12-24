"""CPU tests for the iPad app's decision rule: hand-computed scores, parity with beam + R2L decoding and with the fitting code, and the fit."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.model_v3 import InkTeXV3Model, get_v3_config  # noqa: E402
from v3.tokenizer_v3 import LatexTokenizerV3  # noqa: E402
from v4 import app_rerank as ar, eval_latex_prior_oof as oof  # noqa: E402
from v4.latex_prior_v4 import LatexPriorV4, LatexPriorV4Config, pack_l2r_r2l_batch  # noqa: E402

CPU = torch.device("cpu")
RULE = ar.AppRerankRule("test", 3.0, 0.2, 0.3, 0.1, 0.0)
KEYS = ("sum_lp", "mean_lp", "min_lp")


def _stats(*rows: tuple[float, float, float]) -> dict[str, list[float]]:
    return dict(zip(KEYS, map(list, zip(*rows))))


def _expression(rng: np.random.Generator, k: int) -> tuple[list, list, dict, dict]:
    lens = rng.integers(2, 12, k)
    l2r, r2l = ([(-rng.random(n)).tolist() for n in lens] for _ in range(2))
    return l2r, r2l, *(_stats(*(-rng.random((k, 3)) * [20.0, 2.0, 5.0]).tolist()) for _ in range(2))


# --------------------------------------------------------------------------- The shipped function


def test_scores_by_hand():
    l2r, r2l = [[-0.1, -0.2], [-0.3, -0.1, -0.1]], [[-0.3, -0.1], [-0.2, -0.2, -0.1]]
    base = [(0.6 * -0.3 + 0.4 * -0.4) / 2**0.6, (0.6 * -0.5 + 0.4 * -0.5) / 3**0.6]
    plain = ar.app_rerank(l2r, r2l)
    assert plain.scores == pytest.approx(base) and plain.winner == 0
    lm_l2r, lm_r2l = _stats((-6.0, -3.0, -5.0), (-3.0, -1.0, -2.0)), _stats((-8.0, -4.0, -4.0), (-5.0, -5 / 3, -3.0))
    got = ar.app_rerank(l2r, r2l, lm_l2r, lm_r2l, RULE)
    assert got.scores == pytest.approx([3 * base[0] + 0.2 * -7 + 0.3 * -3.5 + 0.1 * -5, 3 * base[1] + 0.2 * -4 + 0.3 * -4 / 3 + 0.1 * -3])
    assert got.winner == 1
    # Without a rule, or without LM scores, only the base score counts
    assert ar.app_rerank(l2r, r2l, lm_l2r, lm_r2l, None) == plain == ar.app_rerank(l2r, r2l, None, None, RULE)


def test_hysteresis_is_strict_and_first_candidate_wins_ties():
    l2r, r2l = [[-1.0], [-2.0], [-1.0]], [[-1.0], [-2.0], [-1.0]]
    lm = _stats((0.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 0.0))
    rule = lambda h: ar.AppRerankRule("h", 1.0, 0.0, 0.25, 0.0, h)  # gain of candidate 1: 0.25 * 8 - 1 = 1  # noqa: E731
    assert ar.app_rerank(l2r, r2l).winner == 0
    assert [ar.app_rerank(l2r, r2l, lm, lm, rule(h)).winner for h in (0.0, 0.99, 1.0, 1.5)] == [1, 1, 0, 0]
    zero = _stats(*[(0.0, 0.0, 0.0)] * 3)
    assert ar.app_rerank(l2r, r2l, zero, zero, RULE).winner == 0
    assert ar.app_rerank([[-5.0]], [[-5.0]], _stats((-9.0, -9.0, -9.0)), _stats((-9.0, -9.0, -9.0)), RULE).winner == 0


def test_bad_candidate_lists_are_refused():
    for l2r, r2l in (([], []), ([[-1.0]], []), ([[-1.0]], [[-1.0], [-1.0]])):
        with pytest.raises(ValueError, match="same non-zero number"):
            ar.app_rerank(l2r, r2l)


def test_a_nan_lm_score_cannot_win():
    l2r = r2l = [[-1.0], [-2.0], [-3.0]]
    nan = float("nan")
    for bad in range(3):
        lm = _stats(*[(nan,) * 3 if i == bad else (0.0, 0.0, 0.0) for i in range(3)])
        assert ar.app_rerank(l2r, r2l, lm, lm, RULE).winner == 0


def test_constants_table():
    mini = ar.rule_for(ar.V4_MINI_SHA256, ar.TINY_LM_SHA256)
    base = ar.rule_for(ar.V4_BASE_SHA256, ar.FULL_LM_SHA256)
    assert (mini.base_scale, mini.lm_sum, mini.lm_mean, mini.lm_min, mini.hysteresis) == (2.9, 0.135127, 0.293197, 0.037174, 0.0)
    assert (base.base_scale, base.lm_sum, base.lm_mean, base.lm_min, base.hysteresis) == (3.1, 0.130234, 0.044716, 0.058617, 0.1)
    # Another LM, a missing LM or an unknown recogniser gets no fusion, never a neighbour's constants
    for pair in ((ar.V4_MINI_SHA256, ar.FULL_LM_SHA256), (ar.V4_MINI_SHA256, None), (None, ar.TINY_LM_SHA256), ("0" * 64, "0" * 64)):
        assert ar.rule_for(*pair) is None
    assert all(len(s) == 64 for pair in ar.APP_RERANK_RULES for s in pair)


def test_shipped_part_needs_no_torch_or_numpy():
    code = "import sys, v4.app_rerank as a; a.app_rerank([[-1.0]], [[-1.0]]); print([m for m in ('torch', 'numpy') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], cwd=ML_ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# --------------------------------------------------------------------------- Parity with the decoder and with the fitting code


@pytest.fixture(scope="module")
def tok() -> LatexTokenizerV3:
    return LatexTokenizerV3.build(["x^2+1=y", r"\frac{a}{b}", "x_{1}-z"], min_frequency=1)


@pytest.fixture(scope="module")
def app_rows(tok):
    """The app pool of a small random recogniser, decoded by the real model code."""
    torch.manual_seed(3)
    cfg = get_v3_config("inktex_v3_tiny", vocab_size=len(tok), decoder_layers=2, d_model=96, decoder_heads=6, vision_fpn_dim=48)
    model = InkTeXV3Model(cfg).eval()
    with torch.no_grad():
        model.decoder.token_embedding.weight[cfg.eos_id] *= 3.0
    rows = []
    for i in range(5):
        t = np.linspace(0, 40 + 90 * i, 24)
        rows.append({"id": f"r{i}", "target": "x+1", "strokes": [np.column_stack([t, 15 * np.sin(t / 9 + i)]).astype(np.float32)], "times": None,
                     "writer_id": f"w{i}", "ink_hash": f"h{i}"})
    full = model.decoder.decode_beam_cached
    model.decoder.decode_beam_cached = lambda *a, **k: full(*a, **k, max_tokens=12)  # random weights rarely end an expression
    greedy = model.decoder.decode_greedy_cached
    model.decoder.decode_greedy_cached = lambda *a, **k: greedy(*a, **k, max_tokens=12)
    return ar.collect_app_rows(model, tok, rows, CPU, batch_size=2)


def test_no_lm_rule_is_exactly_beam_r2l(app_rows):
    checked = 0
    for r in app_rows:
        c = r["candidates"]
        assert [x["sources"]["t_bi5"] for x in c] == list(range(ar.BEAM_SIZE))
        res = ar.app_rerank([x["scores"]["t_bi_l2r"] for x in c], [x["scores"]["t_bi_r2l"] for x in c])
        for x, s in zip(c, res.scores):
            assert len(x["scores"]["t_bi_l2r"]) == len(x["scores"]["t_bi_r2l"]) == len(x["body_ids"]) + 1
            if x["terminated"]:  # an unfinished beam has no EOS term in its beam score
                assert s == pytest.approx(x["beam_score"], abs=1e-4)
                checked += 1
        if all(x["terminated"] for x in c):
            assert res.winner == 0
    assert checked >= 5


def test_app_rerank_equals_the_packed_decision_it_was_fitted_with():
    rng = np.random.default_rng(0)
    rows, lm, want = [], [], []
    for _ in range(300):
        l2r, r2l, a, b = _expression(rng, int(rng.integers(1, 6)))
        rows.append({"candidates": [{"scores": {"t_bi_l2r": x, "t_bi_r2l": y}, "std_v3": str(i)} for i, (x, y) in enumerate(zip(l2r, r2l))],
                     "target_v3": "0"})
        a, b = ({k: np.array(v) for k, v in s.items()} for s in (a, b))
        lm.append({"lm_bidi_sum": (a["sum_lp"] + b["sum_lp"]) / 2, "lm_bidi_mean": (a["mean_lp"] + b["mean_lp"]) / 2,
                   "lm_bidi_min": np.minimum(a["min_lp"], b["min_lp"])})
        want.append([ar.app_rerank(l2r, r2l, a, b, rule).winner for rule in ar.APP_RERANK_RULES.values()])
    items = ar.app_items(rows, lm)
    for j, r in enumerate(ar.APP_RERANK_RULES.values()):
        picks, _ = oof.decide_picks(items, np.array([r.base_scale, r.lm_sum, r.lm_mean, r.lm_min]), r.hysteresis, "candidate")
        assert picks.tolist() == [w[j] for w in want]
        assert any(p != it["base_pick"] for p, it in zip(picks, items))


# --------------------------------------------------------------------------- The fit and the comparison


def _fit_items(n: int, w: np.ndarray, seed: int = 0) -> list[dict]:
    """Rows whose correct candidate is drawn from softmax(X @ w)."""
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n):
        X = rng.normal(size=(5, 4)) * [0.6, 4.0, 1.0, 2.0]
        p = np.exp(X @ w - (X @ w).max())
        gold = int(rng.choice(5, p=p / p.sum()))
        ref = int(X[:, 0].argmax())
        items.append({"X": X - X[ref], "cand_stds": list("abcde"), "target_v3": "abcde"[gold], "base_pick": ref})
    return items


def test_fit_recovers_scale_and_weights():
    true = np.array([3.0, 0.2, 0.3, 0.1])
    p = oof._pack_items(_fit_items(4000, true))
    fixed = ar.fit_rule(p, true[1:])
    assert fixed[1:].tolist() == true[1:].tolist() and fixed[0] == pytest.approx(3.0, abs=0.2)
    assert (np.abs(ar.fit_rule(p, None) - true) < [0.2, 0.04, 0.12, 0.06]).all()
    assert np.abs(ar.fit_rule(p, None, 1e6)[1:]).max() < 0.01  # L2 shrinks the LM weights, not the scale
    allgold = oof._pack_items([{"X": np.zeros((1, 4)), "cand_stds": ["a"], "target_v3": "a", "base_pick": 0}])
    assert ar.fit_rule(allgold, true[1:]).tolist() == [1.0, *true[1:]]


def test_nested_refit_never_sees_the_scored_fold():
    items = _fit_items(200, np.array([3.0, 0.2, 0.3, 0.1]), 1)
    folds, is_c = np.arange(200) % 4, np.arange(200) < 120
    ok, l2 = ar.refit_nested(oof._pack_items(items), folds, is_c, "candidate")
    assert len(l2) == 4 and set(l2) <= set(oof.L2_GRID)
    # Changing the labels of fold 0 must leave the rule applied to fold 0 unchanged: same L2, and correctness follows the same picks
    flipped = [{**it, "target_v3": "none"} if f == 0 else it for it, f in zip(items, folds)]
    ok2, l2b = ar.refit_nested(oof._pack_items(flipped), folds, is_c, "candidate")
    assert l2b[0] == l2[0] and ok[folds == 0].any() and not ok2[folds == 0].any()


def test_paired_interval():
    old, new = np.zeros(400, dtype=bool), np.zeros(400, dtype=bool)
    new[:40], old[40:50] = True, True
    r = ar.paired(new, old, np.arange(400), n_boot=2000)
    assert (r["delta_pp"], r["wins"], r["losses"]) == (7.5, 40, 10) and r["ci95_pp"][0] > 3 and r["ci95_pp"][1] < 12 and r["p"] < 1e-4
    wide = ar.paired(new, old, np.arange(400) // 40, n_boot=2000)  # whole writers: all wins sit in one cluster
    assert wide["ci95_pp"][1] - wide["ci95_pp"][0] > 2 * (r["ci95_pp"][1] - r["ci95_pp"][0])
    assert ar.paired(old, old, np.arange(400), n_boot=500) == {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0], "wins": 0, "losses": 0, "p": 1.0}


def _pool(tok: LatexTokenizerV3, sha: str, extra: int = 0) -> dict:
    """Random pool of both val splits; ``extra`` adds that many candidates outside the beam-5 pool, as rerank caches have."""
    bodies = ["x+1", "x-1", "x^{2}", "x^2", "x_{1}", "y", "x=y", "a+b", "z"]
    rng = np.random.default_rng(5)
    pool: dict = {"tiny_sha256": sha}
    for split, n in (("val_crohme", 25), ("val_mw", 20)):
        rows = []
        for i in range(n):
            cands = []
            for rank, k in enumerate(rng.permutation(len(bodies))[: 5 + extra]):
                ids = tok.encode_body(bodies[k]) if bodies[k] != "x^2" else [tok.token_to_id[t] for t in ("x", "^", "2")]
                scores = {f"t_{m}_{d}": (-rng.random(len(ids) + 1)).tolist() for m in ("bi", "vi", "st") for d in ("l2r", "r2l")}
                cands.append({"body_ids": ids, "text": bodies[k], "std_v3": bodies[k].replace("x^2", "x^{2}"), "toks_v3": list(bodies[k]),
                              "balanced": True, "terminated": True, "sources": {"t_bi5": rank} if rank < 5 else {"t_vi5": rank}, "scores": scores})
            rows.append({"id": f"{split}{i}", "target": "x", "target_v3": cands[int(rng.integers(5))]["std_v3"], "writer_id": f"w{i % 13}",
                         "ink_hash": f"{split}h{i}", "greedy_ids": cands[0]["body_ids"], "candidates": cands})
        pool[split] = rows
    return pool


def test_compare_cli(tok, tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    cfg = LatexPriorV4Config(vocab_size=len(tok), max_seq_len=64, d_model=32, n_layers=1, n_heads=4, d_ff=48, rerank_layers=1, rerank_heads=4)
    lm = LatexPriorV4(cfg).eval()
    torch.save({"config": cfg.to_dict(), "model_state_dict": lm.state_dict()}, tmp_path / "lm.pt")
    tok.save(tmp_path / "tokenizer_v3.json")
    from v2.eval_v2 import sha256_file
    shas = ("ab" * 32, sha256_file(tmp_path / "lm.pt"))
    monkeypatch.setitem(ar.APP_RERANK_RULES, shas, RULE)
    pool = _pool(tok, shas[0])
    torch.save(pool, tmp_path / "pool.pt")
    torch.save(_pool(tok, shas[0], extra=2), tmp_path / "cache.pt")
    args = ["compare", "--lm-ckpt", str(tmp_path / "lm.pt"), "--shards-dir", str(tmp_path), "--out-json", str(tmp_path / "o.json"), "--device", "cpu",
            "--n-boot", "200"]
    ar.main([*args, "--pool", str(tmp_path / "pool.pt"), "--rerank-cache", str(tmp_path / "cache.pt")])
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["app_rule"]["name"] == "test" and res["pool_vs_cache_t_bi5"]["val_mw"]["rows"] == 20 and len(res["contrasts"]) == 4
    assert {"greedy", "beam_l2r_top1", "beam_r2l", "published, scale OOF [raw/candidate]", "refit, nested OOF [canonical/formula]",
            "published recipe refitted per fold, scale OOF [raw/candidate]"} <= set(res["table"])
    spelled = [c for s in oof.VAL_SPLITS for r in pool[s] for c in r["candidates"] if c["text"] == "x^2"]
    assert res["spelling"]["candidates"] == 225 and res["spelling"]["candidates_canonical_differs"] == len(spelled) > 0

    # The table's fixed-rule row is what app_rerank itself decides from LM graph outputs on the raw beam ids
    right = 0
    for r in pool["val_crohme"]:
        c = r["candidates"]
        with torch.inference_mode():
            stats = [lm.encode_and_score_sequences(t) for t in pack_l2r_r2l_batch([x["body_ids"] for x in c], max_seq_len=64)]
        a, b = ({k: s[k].tolist() for k in KEYS} for s in stats)
        right += c[ar.app_rerank(*([x["scores"][f"t_bi_{d}"] for x in c] for d in ("l2r", "r2l")), a, b, RULE).winner]["std_v3"] == r["target_v3"]
    assert res["table"]["table rule test [raw/candidate]"]["val_crohme"]["correct"] == right

    # An unknown pair still compares the fixed rules, but has no published weights to scale; a foreign cache is refused
    torch.save({**pool, "tiny_sha256": "cd" * 32}, tmp_path / "other.pt")
    ar.main([*args, "--pool", str(tmp_path / "other.pt")])
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["app_rule"] is None and not res["contrasts"] and not any("published" in k for k in res["table"])
    with pytest.raises(ValueError, match="another recogniser"):
        ar.main([*args, "--pool", str(tmp_path / "other.pt"), "--rerank-cache", str(tmp_path / "cache.pt")])
