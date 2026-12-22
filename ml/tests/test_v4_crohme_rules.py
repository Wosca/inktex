"""CPU tests for the frozen CROHME output rules, their opt-in wiring in the B5c evaluator, and the dual SymLG report."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from test_v4_fixes_eval import _args, lm, patched, tok  # noqa: E402,F401  (fake backbone + real evaluator main)
from v4 import crohme_rules as cr, eval_symlg_dual as dual, eval_test_b5c_lm as ev  # noqa: E402


# --------------------------------------------------------------------------- Rules


@pytest.mark.parametrize("raw, want", [
    ("sinx+cosy", r"\sin x+\cos y"),
    ("log_{2}x", r"\log_{2}x"),
    ("lim_{x\\rightarrow0}tan x", r"\lim_{x\rightarrow0}\tan x"),
    ("s_{i}n", "s_{i}n"),  # not adjacent: three variables
    ("si+n", "si+n"),
    (r"\sin x", r"\sin x"),
])
def test_rule_a_joins_spelled_functions(raw, want):
    assert cr.join_functions(raw) == want


@pytest.mark.parametrize("raw, want", [
    (r"1+\cdots+n", r"1+\ldots+n"),
    ("a,...,b", r"a,\ldots,b"),
    (r"a\cdot\cdot\cdot b", r"a\ldots b"),
    (r"a\cdot b", r"a\cdot b"),
    (r"\varphi+\iint f", r"\phi+\int\int f"),
    (r"\min x+\exp y", "minx+expy"),
    ("0.5", "0.5"),
])
def test_rule_c_unifies_variants(raw, want):
    assert cr.unify_variants(raw) == want


def test_untouched_text_stays_byte_identical():
    for text in (r"\frac {a} { b }", r"\text{a b}+1", "x ^ 2"):
        assert cr.respell(text) == text


def test_symbol_classes():
    assert len(cr.CROHME_SYMBOLS) == 101
    assert not cr.CROHME_SYMBOLS & set("DJKOQUWZ") and not cr.CROHME_SYMBOLS & {r"\epsilon", r"\chi", r"\omega", r"\cdot", r"\cdots"}
    for ok in (r"\frac{a}{b}", r"\sqrt[3]{x}", "x'^{2}", r"a\le b", r"\mathrm{d}x", r"\left(x\right)", r"\sum_{i=1}^{n}i", r"\{1,2\}", "x<y"):
        assert cr.uses_only_crohme_symbols(ok), ok
    for bad in ("K+1", r"\chi", r"\mathbb{R}", r"\overline{x}", r"\hat{x}", "x^", "x}", r"\frac{a}{b", "^2", "x^a^b", r"\begin{matrix}a\end{matrix}"):
        assert (bad == "x^") == cr.uses_only_crohme_symbols(bad), bad  # an empty script draws nothing illegal
    assert sorted(cr.symbol_labels(r"\frac{a}{b^{2}}")) == ["-", "2", "a", "b"]


def test_rule_b_takes_best_ranked_legal_candidate():
    assert cr.apply_crohme_rules(["x+1", "X+1"]) == ("x+1", 0)
    assert cr.apply_crohme_rules([r"\chi+1", "K+1", "x+1", "X+1"]) == ("x+1", 2)
    assert cr.apply_crohme_rules([r"\chi", "sinx"]) == (r"\sin x", 1)  # the replacement is respelled as well
    assert cr.apply_crohme_rules([r"\cdots"]) == (r"\ldots", 0)  # A and C run before the class test
    assert cr.apply_crohme_rules(["x^'", "y"]) == ("x^'", 0)  # an apostrophe is a prime, also as a script argument
    assert cr.apply_crohme_rules(["{" * 5000, "y"]) == ("y", 1)  # too deep to read counts as malformed
    assert cr.apply_crohme_rules([r"\chi+sinx", "K"]) == (r"\chi+\sin x", 0)  # nothing legal: keep the pick
    with pytest.raises(ValueError):
        cr.apply_crohme_rules([])


def _pred(identity="a/b/1", beams=("sinx",), target=r"\sin x"):
    return {"id": identity, "target": target, "prediction": beams[0], "l2r_prediction": beams[0], "beam_predictions": list(beams), "terminated": True}


def test_rows_are_copied_and_only_crohme_is_accepted():
    row = _pred(beams=(r"\chi", "K", "sinx"))
    frozen = json.dumps(row)
    (out,) = cr.apply_rules_to_predictions([row], "val_crohme")
    assert json.dumps(row) == frozen
    assert out["prediction"] == r"\sin x" and out["beam_predictions"] == [r"\sin x", r"\chi", "K"] and out["l2r_prediction"] == r"\chi"
    for name in ("val_mw", "mathwriting", "native"):
        with pytest.raises(ValueError, match="must not be applied"):
            cr.apply_rules_to_predictions([row], name)
    with pytest.raises(ValueError, match="ranked best first"):
        cr.apply_rules_to_predictions([{**row, "prediction": "K"}], "val_crohme")


# --------------------------------------------------------------------------- Evaluator flag


def test_flag_is_opt_in_and_leaves_normal_output_alone(patched, tmp_path, capsys):  # noqa: F811
    out, opts = tmp_path / "out", ["--lm-weights", "0.1", "0.1", "0.1"]
    ev.main(_args(tmp_path, *opts, "--tag", "off"))
    assert not list(out.glob("*crohme_rules*"))
    ev.main(_args(tmp_path, *opts, "--tag", "on", "--crohme-rules"))
    for mode in ("b5c_union", "b5c_union_lm"):
        plain = (out / f"off_{mode}.json").read_text(encoding="utf-8")
        assert plain == (out / f"on_{mode}.json").read_text(encoding="utf-8") and "crohme_rules" not in plain
        ruled = json.loads((out / f"on_{mode}_crohme_rules.json").read_text(encoding="utf-8"))
        assert set(ruled["datasets"]) == {"val_crohme"}  # val_mw was evaluated too, but never gets the rules
        assert ruled["crohme_rules"] == cr.rules_record() and ruled["rerank_preset"] == f"{mode}_crohme_rules"
        before = json.loads(plain)["datasets"]["val_crohme"]["predictions"]
        after = ruled["datasets"]["val_crohme"]["predictions"]
        assert [r["prediction"] for r in after] == [cr.apply_crohme_rules(r["beam_predictions"])[0] for r in before]

        # the file-to-file replay gives the same rows as the flag
        cr.main(["--predictions", str(out / f"off_{mode}.json"), "--output", str(tmp_path / f"{mode}.json")])
        assert json.loads((tmp_path / f"{mode}.json").read_text(encoding="utf-8"))["datasets"]["val_crohme"]["predictions"] == after

    args = _args(tmp_path, *opts, "--crohme-rules")
    args.remove("val_crohme")
    with pytest.raises(SystemExit):
        ev.main(args)
    assert "needs a CROHME dataset" in capsys.readouterr().err


# --------------------------------------------------------------------------- Dual SymLG report


def _file(path: Path, preset: str, preds: dict[str, str], dataset="val_crohme") -> Path:
    rows = [{"id": k, "target": "x", "prediction": v} for k, v in preds.items()]
    path.write_text(json.dumps({"rerank_preset": preset, "datasets": {dataset: {"predictions": rows}, "val_mw": {"predictions": []}}}))
    return path


def test_dual_refuses_test_sets_and_mismatched_files(tmp_path):
    test = _file(tmp_path / "t.json", "b5c", {"crohme:test/CROHME2023_test/1": "x"}, "CROHME2023_test")
    with pytest.raises(ValueError, match="--allow-test"):
        dual.load_systems([test], None, False, False)
    assert dual.load_systems([test], None, True, False)["b5c"]["datasets"].keys() == {"CROHME2023_test"}
    a = _file(tmp_path / "a.json", "a", {"crohme:val/CROHME2016_test/1": "x"})
    b = _file(tmp_path / "b.json", "b", {"crohme:val/CROHME2016_test/2": "x"})
    with pytest.raises(ValueError, match="same equations"):
        dual.load_systems([a, b], None, False, False)
    payload = json.loads(a.read_text())
    payload["datasets"]["val_crohme"]["predictions"] *= 2
    a.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="repeats"):
        dual.load_systems([a], None, False, False)


def test_dual_report_counts_and_pairs(tmp_path):
    ids = [f"crohme:val/CROHME2016_test/{i}" for i in range(4)]
    a = _file(tmp_path / "a.json", "base", dict(zip(ids, ["x", "y", "z", "w"])))
    b = _file(tmp_path / "b.json", "ruled", dict(zip(ids, ["x", "Y", "z", "w"])))
    systems = dual.load_systems([a, b], None, False, False)
    names = {dual.ground_truth_member("val_crohme", i) for i in ids[:3]}
    assert "TC11_CROHME23/SymLG/val/CROHME2016_test/0.lg" in names
    pairs, missing = dual.unique_pairs(systems, names)
    assert len(pairs) == 4 and missing == {"val_crohme": [ids[3]]}  # 3 equations, one of them with two different predictions
    row = lambda e: {"label_graph_errors": e, "correct_structure": 1}  # noqa: E731
    d = "val_crohme"
    scores = {(d, ids[0], "x"): row(0), (d, ids[1], "y"): row(2), (d, ids[1], "Y"): row(0)}  # ids[2]: invalid official graph
    failed = {(d, ids[1], "y"): "pandoc (timeout)"}
    full = dual.summarise(systems, {"adapter": scores}, {"adapter": failed}, missing)
    assert full[d]["invalid_official_graphs"] == {"adapter": [ids[2]]}  # once, although two systems were scored
    rep = full[d]["systems"]
    assert rep["base"]["adapter"]["failed_conversions"] == {ids[1]: "pandoc (timeout)"} and not rep["ruled"]["adapter"]["failed_conversions"]
    assert "timed out" in dual.markdown(full)
    assert (rep["base"]["adapter"]["correct"], rep["base"]["adapter"]["scorable"]) == (1, 2)
    assert rep["base"]["adapter"]["correct_with_0_to_2_errors"] == [1, 1, 2]
    assert rep["ruled"]["adapter"]["correct"] == 2 and rep["ruled"]["adapter"]["vs_first"] == {"wins": 1, "losses": 0, "p": 1.0}
    assert dual.mcnemar_p(44, 0) < 1e-12 and dual.mcnemar_p(0, 0) == 1.0
