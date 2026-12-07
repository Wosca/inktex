"""InkTeX v3 Standardizer & expanded (~420-token) bidirectional tokenizer.

Special tokens keep exact ID parity with v2 / InkTeXV3Config:
    0: <PAD>   1: <BOS_L2R>   2: <BOS_R2L>   3: <EOS>   4: <UNK>

Differences vs v2:
  - Only *dead* visual/presentation aliases are forbidden (``\\left``, ``\\right``, ``\\to``, ``\\dfrac`` ...).
    v2 additionally forbade ``\\mathrm``/``\\text``/``\\operatorname``; the shared standardizer already
    unwraps those, so v3 no longer rejects the rare survivors outright.
  - Real STEM tokens that the shared standardizer aliases away are preserved: ``\\cdots`` (centered dots,
    no longer folded into ``\\ldots``), ``\\Longrightarrow`` and ``\\Longleftrightarrow``.
  - Tiered vocabulary from *all* deny-clean training labels: handwritten sources (MathWriting human +
    synthetic, CROHME, HME100K, HWRT) at ``min_frequency=3`` are never capped; the printed UniMER tail
    (``count >= 200``) only fills the room up to 448. On the full real label pool this gives 443 tokens with
    0 HWRT / 0 MathWriting / 5 CROHME / 1 HME100K OOV rows (v2's vocab: 42.4k HWRT + 62.3k UniMER OOV).
  - ``MAX_BODY_TOKENS_V3 = 254`` so ``[BOS, *body, EOS]`` fits in 256 decoder positions.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Iterable

from tokenizer.latex_tokenizer import detokenize_latex, tokenize_latex
from tokenizer.standardize import standardize_latex

from v2.tokenizer_v2 import (  # re-exported: identical semantics in v3
    SPECIAL_TOKENS_V2,
    LatexTokenizerV2,
    count_visible_tokens,
    is_plausible_stroke_ratio,
)

STANDARD_V3_VERSION = "ink-standard-v3"
TOKENIZER_FORMAT_V3 = "inktex-tokenizer-v3"
SPECIAL_TOKENS_V3 = ("<PAD>", "<BOS_L2R>", "<BOS_R2L>", "<EOS>", "<UNK>")
assert SPECIAL_TOKENS_V3 == SPECIAL_TOKENS_V2, "v3 special tokens must keep exact ID parity with v2"
MAX_BODY_TOKENS_V3 = 254
MAX_SEQ_TOKENS_V3 = MAX_BODY_TOKENS_V3 + 2  # 256

FORBIDDEN_V3_TOKENS = frozenset({
    r"\left", r"\right", r"\to", r"\dfrac", r"\tfrac", r"\le", r"\ge", r"\ne",
    r"\cdotp", r"\limits", r"\nolimits", r"\displaystyle", r"\textstyle",
})

# Real STEM commands the shared (v1/v2) standardizer aliases to a different glyph. They are swapped
# for inert placeholders before standardization and restored afterwards so they survive verbatim.
_PRESERVED_ALIASES_V3 = {
    r"\cdots": r"\inktexkeepcdots",
    r"\Longrightarrow": r"\inktexkeeplongrightarrow",
    r"\Longleftrightarrow": r"\inktexkeeplongleftrightarrow",
}
_PROTECT_RE = re.compile(
    "|".join(re.escape(cmd) + r"(?![A-Za-z])" for cmd in sorted(_PRESERVED_ALIASES_V3, key=len, reverse=True))
)
_RESTORE = {v: k for k, v in _PRESERVED_ALIASES_V3.items()}
_RESTORE_RE = re.compile("|".join(re.escape(p) + r"(?![A-Za-z])" for p in _RESTORE))

# Real STEM vocabulary that v2 dropped (min_frequency on human-only labels) or forbade.
STEM_RECOVERED_V3 = (
    r"\bar", r"\widetilde", r"\widehat", r"\ddot", r"\binom", r"\Pr", r"\arg", r"\dim", r"\ker", r"\deg",
    r"\mathcal", r"\mathbf", r"\ell", r"\setminus", r"\parallel", r"\Im", r"\Re", r"\mbox", r"\underline",
    r"\boxed", r"\cdots", r"\ddots", r"\Leftarrow", r"\Longrightarrow", r"\Longleftrightarrow",
)

CORE_V3_ALLOWLIST = tuple(dict.fromkeys((
    # structure
    r"\frac", r"\sqrt", r"\binom", r"\begin", r"\end", r"\\", "&", r"\{", r"\}", r"\|",
    # greek
    r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon", r"\zeta", r"\eta", r"\theta",
    r"\vartheta", r"\iota", r"\kappa", r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\varpi", r"\rho",
    r"\varrho", r"\sigma", r"\varsigma", r"\tau", r"\upsilon", r"\phi", r"\varphi", r"\chi", r"\psi",
    r"\omega", r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi", r"\Sigma", r"\Upsilon",
    r"\Phi", r"\Psi", r"\Omega",
    # big operators / calculus
    r"\sum", r"\prod", r"\coprod", r"\int", r"\iint", r"\iiint", r"\oint", r"\lim", r"\infty", r"\partial",
    r"\nabla", r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes",
    # binary ops / relations
    r"\cdot", r"\times", r"\div", r"\pm", r"\mp", r"\ast", r"\star", r"\circ", r"\bullet", r"\oplus",
    r"\otimes", r"\odot", r"\leq", r"\geq", r"\neq", r"\approx", r"\equiv", r"\sim", r"\simeq", r"\cong",
    r"\propto", r"\ll", r"\gg", r"\prec", r"\succ", r"\preceq", r"\succeq", r"\doteq",
    r"\in", r"\notin", r"\ni", r"\subset", r"\supset", r"\subseteq", r"\supseteq", r"\cup", r"\cap",
    r"\setminus", r"\emptyset", r"\varnothing", r"\forall", r"\exists", r"\nexists", r"\neg", r"\wedge",
    r"\vee", r"\perp", r"\parallel", r"\mid", r"\nmid", r"\angle", r"\triangle", r"\square",
    r"\therefore", r"\because", r"\models", r"\vdash",
    # arrows
    r"\rightarrow", r"\leftarrow", r"\leftrightarrow", r"\Rightarrow", r"\Leftarrow", r"\Leftrightarrow",
    r"\Longrightarrow", r"\Longleftrightarrow", r"\mapsto", r"\uparrow", r"\downarrow",
    # dots / primes / letters
    r"\ldots", r"\cdots", r"\vdots", r"\ddots", r"\prime", r"\hbar", r"\ell", r"\Re", r"\Im", r"\aleph",
    # named operators
    r"\sin", r"\cos", r"\tan", r"\cot", r"\sec", r"\csc", r"\sinh", r"\cosh", r"\tanh", r"\coth",
    r"\arcsin", r"\arccos", r"\arctan", r"\log", r"\lg", r"\ln", r"\exp", r"\max", r"\min", r"\det",
    r"\gcd", r"\sup", r"\inf", r"\Pr", r"\arg", r"\dim", r"\ker", r"\deg", r"\bmod", r"\pmod", r"\mod",
    # accents / fonts / wrappers
    r"\bar", r"\hat", r"\widehat", r"\tilde", r"\widetilde", r"\dot", r"\ddot", r"\vec", r"\overline",
    r"\underline", r"\overrightarrow", r"\mathbf", r"\mathbb", r"\mathcal", r"\mathsf", r"\boldsymbol",
    r"\mbox", r"\boxed",
    # delimiters
    r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil", r"\vert", r"\Vert",
)))
assert not (set(CORE_V3_ALLOWLIST) & FORBIDDEN_V3_TOKENS)
assert set(STEM_RECOVERED_V3) <= set(CORE_V3_ALLOWLIST)

BASE_CHARS_V3 = tuple("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ{}[]()^_+-=*/,.|!<>:;&'?")


@lru_cache(maxsize=1 << 17)
def standardize_latex_v3(latex: str, max_body_tokens: int = MAX_BODY_TOKENS_V3) -> str | None:
    """Canonicalize LaTeX for v3 training.

    Returns ``None`` on malformed, non-ASCII, forbidden-token, non-roundtripping, or over-length labels.
    """
    if not latex or not latex.strip():
        return None
    protected = _PROTECT_RE.sub(lambda m: _PRESERVED_ALIASES_V3[m.group(0)], latex)
    std = standardize_latex(protected)
    if not std:
        return None
    std = _RESTORE_RE.sub(lambda m: _RESTORE[m.group(0)], std)
    if "inktexkeep" in std:
        return None
    tokens = tokenize_latex(std)
    if not tokens or len(tokens) > max_body_tokens:
        return None
    if any(t in FORBIDDEN_V3_TOKENS for t in tokens):
        return None
    roundtrip = detokenize_latex(tokens)
    if tokenize_latex(roundtrip) != tokens:
        return None
    return std


def safe_standardize_v3(latex: str) -> str:
    """Standardize for *scoring*: fall back to the stripped input instead of returning ``None``."""
    try:
        res = standardize_latex_v3(latex)
        return res if res is not None else latex.strip()
    except Exception:
        return latex.strip()


class LatexTokenizerV3(LatexTokenizerV2):
    """Expanded bidirectional LaTeX tokenizer for InkTeX v3 (encode/decode inherited from v2)."""

    def __init__(self, tokens: Iterable[str] | None = None):  # noqa: D401 - deliberately no super().__init__
        ordered = list(SPECIAL_TOKENS_V3)
        seen = set(ordered)
        for token in tokens or []:
            if token not in seen and token not in FORBIDDEN_V3_TOKENS:
                ordered.append(token)
                seen.add(token)
        self.tokens: list[str] = ordered
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(ordered)}
        self.standard_version = STANDARD_V3_VERSION

    @classmethod
    def build(
        cls,
        standardized_labels: Iterable[str],
        *,
        min_frequency: int = 3,
        allowlist: Iterable[str] = CORE_V3_ALLOWLIST,
        max_size: int | None = None,
        tail_labels: Iterable[str] = (),
        tail_min_frequency: int | None = None,
    ) -> "LatexTokenizerV3":
        """Tiered vocabulary build.

        1. Always: special tokens, ``BASE_CHARS_V3`` and ``allowlist``.
        2. Core (``standardized_labels``: handwritten + composed-handwriting sources): every token with
           ``count >= min_frequency``, most frequent first. If ``tail_labels`` is empty, ``max_size`` caps this
           tier; otherwise core tokens are NEVER capped, so no human row goes OOV because of the cap.
        3. Tail (``tail_labels``: e.g. printed UniMER, whose long tail is mostly typesetting junk such as
           ``\\Large`` / ``\\footnote``): tokens with ``count >= tail_min_frequency`` (default ``min_frequency``),
           most frequent first, only while the total stays ``<= max_size``.
        """
        def count(labels: Iterable[str]) -> Counter[str]:
            c: Counter[str] = Counter()
            for label in labels:
                c.update(t for t in tokenize_latex(label) if t != " ")
            return c

        def ranked(c: Counter[str], threshold: int, seen: set[str]) -> list[str]:
            return [tok for tok, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
                    if n >= threshold and tok not in seen and tok not in FORBIDDEN_V3_TOKENS]

        tail_list = list(tail_labels)
        chosen: list[str] = []
        seen: set[str] = set(SPECIAL_TOKENS_V3)
        for tok in (*BASE_CHARS_V3, *allowlist):
            if tok and tok not in seen and tok not in FORBIDDEN_V3_TOKENS:
                chosen.append(tok)
                seen.add(tok)
        core = ranked(count(standardized_labels), min_frequency, seen)
        if max_size is not None and not tail_list:
            core = core[: max(0, int(max_size) - len(SPECIAL_TOKENS_V3) - len(chosen))]
        chosen += core
        seen.update(core)
        if tail_list:
            tail = ranked(count(tail_list), tail_min_frequency or min_frequency, seen)
            if max_size is not None:
                tail = tail[: max(0, int(max_size) - len(SPECIAL_TOKENS_V3) - len(chosen))]
            chosen += tail
        # Sorted body keeps the file diff-friendly and deterministic regardless of label order.
        return cls(sorted(chosen))

    def oov_tokens(self, standardized_latex: str) -> list[str]:
        return [t for t in tokenize_latex(standardized_latex) if t not in self.token_to_id]

    def to_dict(self) -> dict[str, object]:
        return {
            "format": TOKENIZER_FORMAT_V3,
            "standard_version": self.standard_version,
            "tokens": list(self.tokens),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "LatexTokenizerV3":
        tokens = list(payload["tokens"])
        if tuple(tokens[: len(SPECIAL_TOKENS_V3)]) != SPECIAL_TOKENS_V3:
            raise ValueError(f"Tokenizer v3 special tokens mismatch: {tokens[:5]!r}")
        fmt = payload.get("format")
        if fmt not in (None, TOKENIZER_FORMAT_V3):
            raise ValueError(f"Expected {TOKENIZER_FORMAT_V3}, got {fmt!r}")
        tok = cls(tokens[len(SPECIAL_TOKENS_V3):])
        if tok.tokens != tokens:
            raise ValueError("Tokenizer v3 payload contains duplicate or forbidden tokens")
        tok.standard_version = str(payload.get("standard_version", STANDARD_V3_VERSION))
        return tok

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LatexTokenizerV3":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = [
    "BASE_CHARS_V3",
    "CORE_V3_ALLOWLIST",
    "FORBIDDEN_V3_TOKENS",
    "MAX_BODY_TOKENS_V3",
    "MAX_SEQ_TOKENS_V3",
    "SPECIAL_TOKENS_V3",
    "STANDARD_V3_VERSION",
    "STEM_RECOVERED_V3",
    "LatexTokenizerV3",
    "count_visible_tokens",
    "is_plausible_stroke_ratio",
    "safe_standardize_v3",
    "standardize_latex_v3",
]
