"""Frozen output-convention rules for CROHME (`crohme-rules-v1`). Opt-in, CROHME only: they lower accuracy on MathWriting.

CROHME labels follow a closed convention that a recogniser trained on mixed sources does not always use:
  A  functions are one symbol:            `s i n` -> `\\sin` (also cos, tan, log, lim)
  C  one spelling per symbol:             `\\cdots`, `...`, `\\cdot\\cdot\\cdot` -> `\\ldots`; `\\varphi` -> `\\phi`;
                                          `\\iint` -> `\\int\\int`; `\\min`, `\\max`, `\\ln`, `\\exp` -> plain letters
  B  only 101 symbol classes exist:       take the best-ranked candidate (after A and C) that uses no other class
If no candidate satisfies B, the original pick is kept with A and C applied.

Provenance: the class list is every label in the official CROHME 2019 + 2023 TRAIN label graphs. A and C follow the train labels too,
but were chosen after reading val_crohme errors. No test label was used. Frozen 2026-12-22: any change needs a new RULES_VERSION.

Apply to a saved prediction file (needs its full `beam_predictions` ranking; non-CROHME datasets are left out of the output):
  python -m v4.crohme_rules --predictions <b5c_union_lm.json> --output <b5c_union_lm_crohme_rules.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from tokenizer.latex_tokenizer import detokenize_latex, tokenize_latex  # noqa: E402

RULES_VERSION = "crohme-rules-v1"
RULES_SUFFIX = "_crohme_rules"
CROHME_DATASETS = frozenset({"CROHME2019_test", "CROHME2023_test", "val_crohme"})

# Labels of the official SymLG train graphs (a fraction bar is '-')
CROHME_SYMBOLS = frozenset(
    list("0123456789")
    + list("abcdefghijklmnopqrstuvwxyz")
    + list("ABCEFGHILMNPRSTVXY")  # no D J K O Q U W Z
    + list("+-=/!.()[]|")
    + r"""COMMA \{ \} \lt \gt \leq \geq \neq \pm \times \div \int \sum \sqrt \lim \sin \cos \tan \log \infty \rightarrow \ldots \prime
          \in \forall \exists \alpha \beta \gamma \theta \lambda \mu \pi \sigma \phi \Delta""".split()
)

FUNCTIONS = ("sin", "cos", "tan", "log", "lim")
DOT_RUNS = ([r"\cdot"] * 3, ["."] * 3)
RESPELL = {
    r"\cdots": [r"\ldots"], r"\iint": [r"\int", r"\int"], r"\varphi": [r"\phi"],
    r"\min": list("min"), r"\max": list("max"), r"\ln": list("ln"), r"\exp": list("exp"),
}


# --------------------------------------------------------------------------- Rules A and C: spelling


def _tokens(latex: str) -> list[str]:
    return [t for t in tokenize_latex(latex) if t != " "]


def _join(latex: str, before: list[str], after: list[str]) -> str:
    return latex if after == before else detokenize_latex(after)  # untouched predictions stay byte-identical


def join_functions(latex: str) -> str:
    """Rule A."""
    toks, out, i = _tokens(latex), [], 0
    while i < len(toks):
        name = "".join(toks[i : i + 3])
        if name in FUNCTIONS and len(toks[i]) == 1:
            out.append("\\" + name)
            i += 3
        else:
            out.append(toks[i])
            i += 1
    return _join(latex, toks, out)


def unify_variants(latex: str) -> str:
    """Rule C."""
    toks, out, i = _tokens(latex), [], 0
    while i < len(toks):
        if toks[i : i + 3] in DOT_RUNS:
            out.append(r"\ldots")
            i += 3
        else:
            out += RESPELL.get(toks[i], [toks[i]])
            i += 1
    return _join(latex, toks, out)


def respell(latex: str) -> str:
    return unify_variants(join_functions(latex))


# --------------------------------------------------------------------------- Rule B: symbol classes


# `\rbrack` is not mapped, so rule B passes over it. Mapping it to `]` would be reasonable, but v1 was validated and frozen without it.
_LABEL = {
    "<": r"\lt", ">": r"\gt", ",": "COMMA", "'": r"\prime", r"\Gamma": r"\gamma", r"\to": r"\rightarrow", r"\le": r"\leq", r"\ge": r"\geq",
    r"\ne": r"\neq", r"\dots": r"\ldots", r"\vert": "|", r"\lvert": "|", r"\rvert": "|", r"\lbrack": "[",
    r"\lbrace": r"\{", r"\rbrace": r"\}",
}
_INVISIBLE = frozenset(
    [r"\left", r"\right", r"\,", r"\!", r"\;", r"\:", r"\ ", r"\quad", r"\qquad", r"\displaystyle", r"\textstyle", r"\big", r"\Big", r"\bigg",
     r"\Bigg", r"\nolimits"]
)
_FRACTIONS = frozenset([r"\frac", r"\dfrac", r"\tfrac", r"\cfrac"])
_UPRIGHT = frozenset([r"\mathrm", r"\mbox", r"\text", r"\mathit", r"\operatorname", r"\rm"])  # drawn as their plain letters
_STYLED = frozenset([r"\mathbf", r"\mathcal", r"\mathbb"])  # CROHME has no bold, script or blackboard letters
_ACCENTS = frozenset(
    [r"\overline", r"\hat", r"\bar", r"\vec", r"\tilde", r"\dot", r"\ddot", r"\widehat", r"\widetilde", r"\underline"]
)
_LIMITS = frozenset(
    [r"\sum", r"\lim", r"\prod", r"\max", r"\min", r"\sup", r"\inf", r"\bigcup", r"\bigcap", r"\coprod", r"\bigoplus", r"\limsup"]
)


class _Symbol:
    __slots__ = ("label", "parts")

    def __init__(self, label: str, parts: dict[str, list["_Symbol"]] | None = None) -> None:
        self.label = label
        self.parts = parts or {}


class _Parser:
    """Minimal LaTeX reader: which symbols are drawn, and is every script and group well formed (`ValueError` if not)."""

    def __init__(self, toks: list[str]) -> None:
        self.toks, self.i = toks, 0

    def _next(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def argument(self) -> list[_Symbol]:
        while self._next() in _INVISIBLE:
            self.i += 1
        return [] if self._next() is None else self.atom()

    def atom(self) -> list[_Symbol]:
        tok = self._next()
        self.i += 1
        if tok == "{":
            return self.row("}")
        if tok in _FRACTIONS:
            return [_Symbol("-", {"above": self.argument(), "below": self.argument()})]
        if tok == r"\sqrt":
            parts = {}
            if self._next() == "[":
                self.i += 1
                parts["above"] = self.row("]")
            parts["inside"] = self.argument()
            return [_Symbol(tok, parts)]
        if tok in _UPRIGHT:
            return self.argument()
        if tok in _STYLED:
            inner = self.argument()
            for sym in inner:
                sym.label = "styled " + sym.label
            return inner
        if tok in _ACCENTS:
            return [_Symbol("accent " + tok, {"inside": self.argument()})]
        return [_Symbol(_LABEL.get(tok, tok))]

    def row(self, end: str | None) -> list[_Symbol]:
        out: list[_Symbol] = []
        limits = False
        while (tok := self._next()) is not None:
            if tok == end:
                self.i += 1
                return out
            if tok == "}":
                raise ValueError("unmatched }")
            if tok in _INVISIBLE or tok == r"\limits":
                limits = limits or tok == r"\limits"
                self.i += 1
            elif tok in ("^", "_", "'"):
                if not out:
                    raise ValueError("script without a base")
                self.i += 1
                script = [_Symbol(r"\prime")] if tok == "'" else self.argument()
                self._attach(out[-1], tok != "_", script, limits)
            else:
                out += self.atom()
                limits = False
        if end is not None:
            raise ValueError(f"missing {end}")
        return out

    @staticmethod
    def _attach(base: _Symbol, upper: bool, script: list[_Symbol], limits: bool) -> None:
        stacked = limits or base.label in _LIMITS
        slot = ("above" if upper else "below") if stacked else ("sup" if upper else "sub")
        old = base.parts.get(slot)
        if old is None:
            base.parts[slot] = script
        elif slot == "sup" and script and (script[0].label == r"\prime" or (old and old[-1].label == r"\prime")):
            base.parts[slot] = old + script  # x'^2 and x''
        else:
            raise ValueError("double script")


def symbol_labels(latex: str) -> list[str] | None:
    """CROHME class label of every drawn symbol, or None for malformed LaTeX."""
    try:
        stack = _Parser(_tokens(latex)).row(None)
    except (ValueError, RecursionError):  # a crash here would lose a whole evaluation run
        return None
    out = []
    while stack:
        sym = stack.pop()
        out.append(sym.label)
        for part in sym.parts.values():
            stack += part
    return out


def uses_only_crohme_symbols(latex: str) -> bool:
    labels = symbol_labels(latex)
    return labels is not None and CROHME_SYMBOLS.issuperset(labels)


# --------------------------------------------------------------------------- Decision


def apply_crohme_rules(ranked: Sequence[str]) -> tuple[str, int]:
    """Candidates best first (the current pick at 0) -> `(prediction, index of the candidate it came from)`."""
    if not ranked:
        raise ValueError("No candidates")
    for i, latex in enumerate(ranked):
        fixed = respell(latex)
        if uses_only_crohme_symbols(fixed):
            return fixed, i
    return respell(ranked[0]), 0


def apply_rules_to_predictions(rows: Sequence[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    """Copy of prediction rows with the rules applied. Raises for a dataset that is not CROHME."""
    if dataset not in CROHME_DATASETS:
        raise ValueError(f"CROHME rules must not be applied to {dataset!r} (allowed: {sorted(CROHME_DATASETS)})")
    out = []
    for row in rows:
        beams = row.get("beam_predictions")
        if not beams or beams[0] != row["prediction"]:
            raise ValueError(f"{row['id']}: needs `beam_predictions` ranked best first, starting with the prediction")
        text, src = apply_crohme_rules(beams)
        out.append({**row, "prediction": text, "beam_predictions": [text, *beams[:src], *beams[src + 1 :]]})
    return out


def rules_record() -> dict[str, str]:
    """Version and hash of the rules and the tokenizer they depend on, stored with every result to tie a replay to the frozen code."""
    files = (Path(__file__), ML_ROOT / "tokenizer/latex_tokenizer.py")
    source = b"\0".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)  # same hash whatever git does to line endings
    return {"version": RULES_VERSION, "source_sha256": hashlib.sha256(source).hexdigest()}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, required=True, help="JSON written by v4/eval_test_b5c_lm.py")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error(f"{args.output} already exists")
    payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    names = [k for k in payload["datasets"] if k in CROHME_DATASETS]
    if not names or payload.get("crohme_rules"):
        p.error("No CROHME dataset in this file" if not names else "The rules were already applied to this file")
    from v3.eval_v3 import score_predictions_v3

    datasets = {}
    for name in names:
        before = payload["datasets"][name]["predictions"]
        after = apply_rules_to_predictions(before, name)
        metrics = score_predictions_v3(after)
        metrics["unterminated_rate"] = sum(not r["terminated"] for r in after) / max(len(after), 1)
        datasets[name] = {"examples": len(after), "metrics": metrics, "predictions": after}
        print(f"[crohme_rules] {name} n={len(after)} changed={sum(a['prediction'] != b['prediction'] for a, b in zip(after, before))}", flush=True)
    out = {
        **payload,
        "rerank_preset": payload.get("rerank_preset", "") + RULES_SUFFIX,
        "crohme_rules": rules_record(),
        "source_predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[crohme_rules] Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
