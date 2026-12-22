"""Independent Free-VLM Quality Auditor for InkForge Synthetic Shards via OpenRouter.

Uses OpenRouter's free vision models (default: `openrouter/free`, which automatically routes
image payloads to an active vision-capable free model such as `nvidia/nemotron-3.5-super-vl:free`
or `google/gemma-4-26b-a4b-it:free`) to audit ASSEMBLED 2D handwritten equations (multi-line proofs,
big nested fractions, matrices, piecewise cases) completely independently of InkTeX v2!

Throughput hack: packs `tiles_per_call` (default 9 = 3x3 grid) equations onto ONE clean numbered
contact-sheet PNG (NO ground-truth LaTeX drawn in the image so the VLM cannot cheat!) and asks for
a compact JSON verdict per tile, multiplying free-tier quota by 9x!
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageDraw

ML_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
# Avoid `inkforge/tokenizer.py` shadowing `ml/tokenizer/` when invoked as a script.
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.render import render_strokes_tile  # noqa: E402
from inkforge.star_dpo import _canonicalize_judge_latex  # noqa: E402
from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402
from v2.eval_v2 import _safe_std_v2  # noqa: E402

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
META_API_URL = "https://api.meta.ai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_FREE_MODELS = [
    "meta/muse-ember-1.1:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "openrouter/free",
    "google/gemma-4-31b-it:free",
]
DEFAULT_META_MODELS = [
    "muse-ember-1.1",
]
DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-26b-a4b-it",
]


_OTHERWISE_RE = re.compile(
    r"\\text\s*\{\s*otherwise\s*\}|(?<![A-Za-z0-9_\\])otherwise(?![A-Za-z0-9_])",
    re.IGNORECASE | re.ASCII,
)


def _normalize_otherwise(latex: str) -> str:
    return _OTHERWISE_RE.sub(lambda _match: r"\text{otherwise}", latex)


_VALID_STYLES = ("neat", "normal", "messy_fast", "cramped")


class _RateLimiter:
    """Thread-safe RPM pacer with shared 429 backoff across concurrent workers."""

    def __init__(self, rpm: float | None = None, min_delay_s: float = 0.0) -> None:
        interval_from_rpm = (60.0 / rpm) if (rpm is not None and rpm > 0) else 0.0
        self.interval_s = max(float(min_delay_s), interval_from_rpm)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self.interval_s <= 0.0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self.interval_s
                    return
                wait_s = self._next_allowed - now
            time.sleep(min(wait_s, 1.0))

    def backoff(self, wait_s: float) -> None:
        if wait_s <= 0.0:
            return
        with self._lock:
            target = time.monotonic() + float(wait_s)
            if target > self._next_allowed:
                self._next_allowed = target


_MACRO_ALIASES = (
    (re.compile(r"\^\{\s*((?:\\prime\s*){2,4})\}"), lambda m: "'" * m.group(1).count("prime")),
    (re.compile(r"\\ast(?![A-Za-z])"), "*"),
    (re.compile(r"\\colon(?![A-Za-z])"), ":"),
    (re.compile(r"\\[lr]?vert(?![A-Za-z])"), "|"),
    (re.compile(r"\\[lr]?Vert(?![A-Za-z])"), r"\\|"),
    (re.compile(r"\\varnothing(?![A-Za-z])"), r"\\emptyset"),
    (re.compile(r"\\lbrace(?![A-Za-z])"), r"\\{"),
    (re.compile(r"\\rbrace(?![A-Za-z])"), r"\\}"),
    (re.compile(r"\\operatorname\*?\{\s*(sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|arcsin|arccos|arctan|log|ln|exp|det|dim|ker|gcd"
                r"|max|min|sup|inf|lim|arg|deg|Pr)\s*\}"), r"\\\1 "),
)
_BRACED_BASE_RE = re.compile(r"\{([A-Za-z0-9]+)\}(?=\s*[_^])")
_NON_ARG_CMD_RE = re.compile(r"\\(?:cdot|times|pm|mp|leq?|geq?|neq?|in|to|int|sum|prod|q?quad|partial|Delta|,|;|!)$")


def _strip_base_braces(s: str) -> str:
    """`{dx}^{2}` -> `dx^{2}`, but never touch a script (`x_{10}^{2}`) or a macro argument (`\\sqrt{xy}^{2}`)."""
    def repl(m: re.Match[str]) -> str:
        head = s[: m.start()].rstrip()
        if head.endswith(("_", "^", "}", "]")):
            return m.group(0)
        if re.search(r"\\[A-Za-z]+$", head) and not _NON_ARG_CMD_RE.search(head):
            return m.group(0)
        return m.group(1)

    return _BRACED_BASE_RE.sub(repl, s)


def _normalize_for_vlm_compare(latex: str) -> list[str]:
    """Canonicalize LaTeX for blind VLM-vs-ground-truth comparison (folds harmless formatting/env aliases)."""
    s = latex or ""
    for rx, repl in _MACRO_ALIASES:
        s = rx.sub(repl, s)
    s = _canonicalize_judge_latex(s)
    s = s.strip().strip("$").strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    # Fold delimiter-wrapped \begin{matrix} / \begin{array} into vmatrix/bmatrix/pmatrix/cases equivalently
    s = re.sub(r"(?<!\\)\\\\end\{", r"\\end{", s)  # not `d\\\end{matrix}`: that is a row break before `\end`
    s = re.sub(r"\\left\\\{\s*\\begin\{array\}\{[^}]*\}(.*?)\\end\{array\}\s*\\right\.", r"\\begin{cases}\1\\end{cases}", s, flags=re.DOTALL)
    s = re.sub(r"\\left\|\s*\\begin\{matrix\}(.*?)\\end\{matrix\}\s*\\right\|", r"\\begin{vmatrix}\1\\end{vmatrix}", s, flags=re.DOTALL)
    s = re.sub(r"\\left\[\s*\\begin\{matrix\}(.*?)\\end\{matrix\}\s*\\right\]", r"\\begin{bmatrix}\1\\end{bmatrix}", s, flags=re.DOTALL)
    s = re.sub(r"\\left\(\s*\\begin\{matrix\}(.*?)\\end\{matrix\}\s*\\right\)", r"\\begin{pmatrix}\1\\end{pmatrix}", s, flags=re.DOTALL)
    s = re.sub(r"\|\s*\\begin\{matrix\}(.*?)\\end\{matrix\}\s*\|", r"\\begin{vmatrix}\1\\end{vmatrix}", s, flags=re.DOTALL)
    s = re.sub(r"\[\s*\\begin\{matrix\}(.*?)\\end\{matrix\}\s*\]", r"\\begin{bmatrix}\1\\end{bmatrix}", s, flags=re.DOTALL)
    s = re.sub(r"\(\s*\\begin\{matrix\}(.*?)\\end\{matrix\}\s*\)", r"\\begin{pmatrix}\1\\end{pmatrix}", s, flags=re.DOTALL)
    # Strip harmless trailing \\ immediately before \end{...} (VLMs routinely write `otherwise \\ \end{cases}`)
    s = re.sub(r"\\\\\s*(?=\\end\{)", " ", s)
    # Fold visually identical macro aliases
    s = s.replace(r"\widetilde", r"\tilde").replace(r"\widehat", r"\hat")
    s = s.replace(r"\triangle", r"\Delta").replace(r"\implies", r"\Rightarrow").replace(r"\iff", r"\Leftrightarrow")
    s = re.sub(r"\\varphi(?![A-Za-z])", r"\\phi", s)
    s = re.sub(r"\\varepsilon(?![A-Za-z])", r"\\epsilon", s)
    s = re.sub(r"\\vartheta(?![A-Za-z])", r"\\theta", s)
    s = re.sub(r"\\varrho(?![A-Za-z])", r"\\rho", s)
    s = re.sub(r"\\(?:cdots|dots)(?![A-Za-z])", r"\\ldots", s)
    s = re.sub(r"\\leqslant(?![A-Za-z])", r"\\leq", s)
    s = re.sub(r"\\geqslant(?![A-Za-z])", r"\\geq", s)
    s = re.sub(r"\\le(?![A-Za-z])", r"\\leq", s)
    s = re.sub(r"\\ge(?![A-Za-z])", r"\\geq", s)
    s = re.sub(r"\^\{\s*\\prime\s*\}", "'", s)
    s = re.sub(r"\^\\prime(?![A-Za-z])", "'", s)
    s = re.sub(r"\\prime(?![A-Za-z])", "'", s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\begin\{(aligned|align\*?|gather\*?)\}", "", s)
    s = re.sub(r"\\end\{(aligned|align\*?|gather\*?)\}", "", s)
    s = s.replace("&", " ")
    s = re.sub(r"\\(?:qquad|quad|,|;|!|:)\b", " ", s)
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", " ")
    s = _normalize_otherwise(s)
    s = re.sub(r"\\mid(?![A-Za-z])", "|", s)
    # Strip redundant braces around plain alphanumeric bases before scripts (e.g. `{dx}^{2}` -> `dx^{2}`, `{ds}_{d}` -> `ds_{d}`)
    s = _strip_base_braces(s)
    toks = tokenize_latex(_safe_std_v2(s))
    # Fold visually identical handwritten uppercase/lowercase single letters (c/C, p/P, s/S, v/V, w/W, x/X, y/Y, z/Z, k/K, o/O)
    ambig_upper = {"C": "c", "K": "k", "O": "o", "P": "p", "S": "s", "V": "v", "W": "w", "X": "x", "Y": "y", "Z": "z"}
    # ...but only when that cannot merge two letters the formula tells apart, e.g. `P(X=x)`
    present = set(toks)
    return [ambig_upper[t] if t in ambig_upper and ambig_upper[t] not in present else t for t in toks]


def record_strokes_to_arrays(rec: dict[str, Any]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for st in rec.get("strokes", []):
        pts = st.get("points", []) if isinstance(st, dict) else st
        xy = []
        for p in pts:
            if isinstance(p, dict) and "x" in p and "y" in p:
                xy.append((float(p["x"]), float(p["y"])))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                xy.append((float(p[0]), float(p[1])))
        if xy:
            out.append(np.asarray(xy, dtype=np.float64))
    return out


def render_blind_audit_grid(
    strokes_batch: Sequence[list[np.ndarray]],
    *,
    cols: int | None = None,
    tile_w: int | None = None,
    tile_h: int | None = None,
) -> bytes:
    """Render numbered tiles `#1..#N` onto a high-res PNG WITHOUT printing ground-truth LaTeX.

    For small batches (`<= 3` tiles), defaults to a 1-column vertical stack (`900x240` per equation)
    giving maximum pixel clarity for long equations, subscripts, accents, and rare Greek letters!
    """
    n = len(strokes_batch)
    if cols is None:
        cols = 1 if n <= 3 else (2 if n <= 6 else 3)
    if tile_w is None:
        tile_w = 900 if cols == 1 else (620 if cols == 2 else 480)
    if tile_h is None:
        tile_h = 240
    rows = max(1, (n + cols - 1) // cols)
    pad = 8
    canvas = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + pad) + pad), (232, 235, 240))
    for idx, strokes in enumerate(strokes_batch):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + pad)
        tile = render_strokes_tile(strokes, f"#{idx + 1}", width=tile_w, height=tile_h, color_by_order=False)
        canvas.paste(tile, (x0, y0))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _clamp_score_1_5(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(round(float(val)))
    except Exception:
        return None
    return max(1, min(5, iv))


def _normalize_style(val: Any) -> str:
    s = str(val or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _VALID_STYLES:
        return s
    if "cramp" in s:
        return "cramped"
    if "mess" in s or "fast" in s or "slop" in s:
        return "messy_fast"
    if "neat" in s or "clean" in s:
        return "neat"
    if s:
        return "normal"
    return ""


def _as_bool(val: Any) -> bool:
    return val.strip().lower() in ("true", "yes", "1") if isinstance(val, str) else bool(val)


def _extract_verdict_dict(item: dict[str, Any]) -> dict[str, Any]:
    leg_score = _clamp_score_1_5(item.get("legibility"))
    nat_score = _clamp_score_1_5(item.get("naturalness"))
    raw_ok = item.get("ok", item.get("legible"))
    if raw_ok is None:
        ok_bool = (leg_score >= 3) if leg_score is not None else False
    else:
        ok_bool = _as_bool(raw_ok)
    return {
        "ok": ok_bool,
        "reason": str(item.get("reason", "")),
        "latex": str(item.get("latex", "")),
        "legibility": leg_score,
        "naturalness": nat_score,
        "overlap_or_clipping": _as_bool(item.get("overlap_or_clipping", False)),
        "baseline_drift": _as_bool(item.get("baseline_drift", False)),
        "style": _normalize_style(item.get("style", "")),
    }


# LaTeX commands whose first letter is also the JSON escape `\n` or `\t` (after `\b`, `\f`, `\r` any letter means LaTeX)
_NT_CMD_RE = re.compile(
    r"t(?:an|au|binom|ext|frac|herefore|heta|hick|hin|ilde|imes|op|riangle|wohead|o(?![A-Za-z]))"
    r"|(?:nabla|natural|ncong|ne|nearrow|neg|neq|newline|nexists|ngeq|ngtr|ni|nleftarrow|nleq|nless|nmid|nolimits|nonumber|not|notin"
    r"|nparallel|nprec|nrightarrow|nsim|nsubset|nsubseteq|nsucc|nsupseteq|nu|nwarrow)(?![A-Za-z])"
)
# An escaped command or row break: the writer did double its backslashes, so a lone `\n` is a real newline
_ESCAPED_LATEX_RE = re.compile(r"(?<!\\)(?:\\\\)+(?=[A-Za-z]{2}|[{},;!|])|(?<!\\)(?:\\{4})+(?!\\[^nrt\"])")
_JSON_STRING_RE = re.compile(r'"((?:[^"\\]|\\.)*)"', re.DOTALL)
_TILE_KEYS = ("id", "tile", "index", "number")
_VERDICT_FIELDS = frozenset({"latex", "legible", "legibility", "ok", "naturalness"})


def _is_unescaped_latex(body: str, i: int) -> bool:
    """True if the single backslash at `body[i]` starts LaTeX instead of a JSON escape."""
    nxt = body[i + 1 : i + 2]
    if nxt in ('"', "/", ""):
        return False
    if nxt == "u":
        return re.match(r"[0-9a-fA-F]{4}", body[i + 2 : i + 6]) is None
    if nxt in "nt":
        return _NT_CMD_RE.match(body, i + 1) is not None
    if nxt in "bfr":
        return body[i + 2 : i + 3].isalpha()
    return True


def _repair_json_string(body: str) -> str:
    if "\\" not in body:
        return body
    escaped = _ESCAPED_LATEX_RE.search(body) is not None
    raw, i = False, 0
    while i < len(body) and not raw:
        if body[i] == "\\":
            nxt = body[i + 1 : i + 2]
            raw = nxt != "\\" and not (escaped and nxt == "n") and _is_unescaped_latex(body, i)
            i += 1
        i += 1
    if not raw:
        return body
    out, i = [], 0
    while i < len(body):
        if body[i] != "\\":
            out.append(body[i])
            i += 1
        elif body.startswith("\\\\\\\\", i):
            out.append("\\\\\\\\")  # a row break that is escaped already
            i += 4
        elif body[i + 1 : i + 2] == "\\":
            # `\\cmd` is an escaped command; `\\ ` or `\\y` in otherwise raw LaTeX is a row break
            out.append("\\\\" if re.match(r"[A-Za-z]{2}|[{},;!|]", body[i + 2 : i + 4]) else "\\\\\\\\")
            i += 2
        elif _is_unescaped_latex(body, i):
            out.append("\\\\")
            i += 1
        else:
            out.append(body[i : i + 2])
            i += 2
    return "".join(out)


def _tile_id(item: dict[str, Any], default: int) -> int:
    for key in _TILE_KEYS:
        digits = re.sub(r"[^0-9]", "", str(item.get(key, "")))
        if digits:
            return int(digits)
    return default


def parse_vlm_verdict_json(raw_text: str, count: int) -> dict[int, dict[str, Any]]:
    """Robustly extract per-tile verdict dicts from a VLM JSON response."""
    text = (raw_text or "").strip()
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start_obj = text.find("{")
        start_arr = text.find("[")
        starts = [x for x in (start_obj, start_arr) if x >= 0]
        if starts:
            s0 = min(starts)
            end_ch = "}" if text[s0] == "{" else "]"
            e0 = text.rfind(end_ch)
            if e0 > s0:
                text = text[s0 : e0 + 1]

    # Repair unescaped LaTeX first: `"\\frac"` with one backslash is VALID JSON (form feed + "rac")
    text = _JSON_STRING_RE.sub(lambda m: f'"{_repair_json_string(m.group(1))}"', text)
    decoder = json.JSONDecoder(strict=False)
    try:
        parsed, _ = decoder.raw_decode(text)
    except json.JSONDecodeError:
        # Truncated reply: keep every complete `"3": {...}` object, the rest become missing verdicts
        parsed = {}
        for m_tile in re.finditer(r'"#?(\d+)"\s*:\s*(?=\{)', text):
            try:
                parsed[m_tile.group(1)], _ = decoder.raw_decode(text, m_tile.end())
            except json.JSONDecodeError:
                continue
        if not parsed:
            raise
    if count == 1 and isinstance(parsed, dict) and "results" not in parsed and _VERDICT_FIELDS & set(parsed):
        parsed = {"1": parsed}

    out: dict[int, dict[str, Any]] = {}
    if isinstance(parsed, list):
        for i, item in enumerate(parsed):
            if isinstance(item, dict):
                tid = _tile_id(item, i + 1)
                out[tid] = _extract_verdict_dict(item)
    elif isinstance(parsed, dict):
        items_src = parsed.get("results", parsed) if "results" in parsed and isinstance(parsed["results"], (dict, list)) else parsed
        if isinstance(items_src, list):
            for i, item in enumerate(items_src):
                if isinstance(item, dict):
                    tid = _tile_id(item, i + 1)
                    out[tid] = _extract_verdict_dict(item)
        elif isinstance(items_src, dict):
            for k, v in items_src.items():
                digits = re.sub(r"[^0-9]", "", str(k))
                if not digits:
                    continue
                tid = int(digits)
                if isinstance(v, bool):
                    out[tid] = _extract_verdict_dict({"ok": v})
                elif isinstance(v, str):
                    out[tid] = _extract_verdict_dict({"ok": True, "latex": v})
                elif isinstance(v, dict):
                    out[tid] = _extract_verdict_dict(v)
    # Ensure every 1..count key exists
    for idx in range(1, count + 1):
        if idx not in out:
            out[idx] = {**_extract_verdict_dict({"ok": False, "reason": "missing_verdict", "latex": ""}), "missing": True}
    return out


def call_openrouter_audit_grid(
    png_bytes: bytes,
    target_latex_list: Sequence[str],
    api_key: str,
    *,
    models: Sequence[str] = DEFAULT_FREE_MODELS,
    provider: str = "openrouter",
    mode: str = "blind",
    reasoning_effort: str | None = None,
    timeout_s: int = 60,
    max_retries: int = 10,
    rate_limiter: _RateLimiter | None = None,
) -> tuple[dict[int, dict[str, Any]], str]:
    """Send a numbered grid PNG to Meta Model API, Gemini API, or OpenRouter free vision models (`blind` or `verify` mode)."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    n_tiles = len(target_latex_list)
    if mode == "blind":
        prompt = (
            f"The attached image contains {n_tiles} numbered handwritten math tiles (#1 to #{n_tiles}).\n"
            "For EACH tile, blindly transcribe LITERALLY every symbol actually drawn into standard LaTeX, "
            "and rate handwriting quality.\n"
            "CRITICAL ANTI-HALLUCINATION RULE: Do NOT auto-complete famous textbook formulas (like Bayes' theorem, "
            "Binomial theorem, or Quadratic formula) from memory! If a bar (\\bar{A}), parenthesis, exponent, "
            "or character is missing, miswritten, merged, or ambiguous (e.g. `Si1x` instead of `\\sin x`, `t` instead of `+`, "
            "or missing `\\sum`), transcribe the literal broken ink and set \"legible\": false.\n"
            "Use \\\\ for line breaks, \\begin{bmatrix}/\\begin{pmatrix}/\\begin{vmatrix} for matrices, "
            "and \\begin{cases} for piecewise functions.\n"
            "Quality fields per tile:\n"
            "- legibility: integer 1 (unreadable) to 5 (crisp and unambiguous)\n"
            "- naturalness: integer 1 (glitchy/robotic artifacts) to 5 (natural human handwriting)\n"
            "- overlap_or_clipping: true if symbols collide/overlap illegibly, stray giant slashes, or clipped off canvas\n"
            "- baseline_drift: true if equation drifts crookedly off baseline or badly misaligned scripts/fractions\n"
            "- style: one of \"neat\", \"normal\", \"messy_fast\", \"cramped\"\n"
            'Return ONLY valid JSON (double-escape every LaTeX backslash like \\\\frac) mapping tile number '
            'to {"latex": "...", "legible": true/false, "legibility": 1-5, "naturalness": 1-5, '
            '"overlap_or_clipping": true/false, "baseline_drift": true/false, "style": "normal", "reason": "short note"}, e.g.:\n'
            '{"1": {"latex": "x^2 + y^2 = 1", "legible": true, "legibility": 5, "naturalness": 4, '
            '"overlap_or_clipping": false, "baseline_drift": false, "style": "normal", "reason": "clear"}}'
        )
    else:
        numbered_targets = "\n".join(f"#{i + 1}: {tex}" for i, tex in enumerate(target_latex_list))
        prompt = (
            "You are a strict math handwriting quality judge.\n"
            f"The attached image shows numbered handwritten math tiles (#1 to #{n_tiles}).\n"
            "First read each tile independently character-by-character, then compare against the intended LaTeX:\n"
            f"{numbered_targets}\n\n"
            "REJECT any tile with a wrong digit/letter (e.g. 0 instead of r), missing symbol/operator, "
            "garbled word (e.g. Siii instead of sin), giant stray slash, or overlapping lines.\n"
            'Return ONLY valid JSON (double-escape backslashes) mapping tile number to '
            '{"ok": true/false, "latex": "what you actually read", "legibility": 1-5, "naturalness": 1-5, '
            '"overlap_or_clipping": true/false, "baseline_drift": true/false, "style": "normal", "reason": "short note"}.'
        )

    last_err: Exception | None = None
    bad_json = 0
    for attempt in range(max_retries):
        if rate_limiter is not None:
            rate_limiter.acquire()
        model_id = models[attempt % len(models)]
        if provider == "gemini":
            url = f"{GEMINI_API_BASE}/{model_id}:generateContent"
            gen_cfg: dict[str, Any] = {"temperature": 0.0}
            if not model_id.startswith("gemma"):
                gen_cfg["responseMimeType"] = "application/json"
            if "3.1-flash-lite" in model_id or "2.5-flash" in model_id:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            payload: dict[str, Any] = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inlineData": {"mimeType": "image/png", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": gen_cfg,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                method="POST",
            )
        elif provider == "meta":
            payload = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 2400,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
            }
            if reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort
            req = urllib.request.Request(
                META_API_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
        else:
            payload = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 2400,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
            }
            if model_id != "openrouter/free":
                payload["reasoning"] = {"effort": reasoning_effort or "none"}
            req = urllib.request.Request(
                OPENROUTER_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/Wosca/inktex",
                    "X-Title": "InkForge Synthetic Data Auditor",
                },
                method="POST",
            )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if provider == "gemini":
                parts = data["candidates"][0]["content"]["parts"]
                content = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                used_model = model_id
            else:
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip() or (msg.get("reasoning") or "").strip()
                used_model = str(data.get("model", model_id))
            verdicts = parse_vlm_verdict_json(content, n_tiles)
            if mode == "blind":
                for idx, target_tex in enumerate(target_latex_list, start=1):
                    v = verdicts[idx]
                    pred_tex = v.get("latex", "")
                    legible = bool(v.get("ok", False))
                    orig_reason = str(v.get("reason", "")).strip()
                    t_toks = _normalize_for_vlm_compare(target_tex)
                    p_toks = _normalize_for_vlm_compare(pred_tex)
                    exact = bool(t_toks) and (p_toks == t_toks)
                    v["vlm_legible"] = legible
                    v["exact"] = exact
                    # Blind exact match proves readability even if the VLM was conservative with `legible=false`.
                    v["ok"] = exact
                    if exact:
                        v["reason"] = "blind_exact_match" if legible else (
                            f"blind_exact_match_vlm_flagged: {orig_reason}".strip(": ")
                        )
                    elif not legible:
                        v["reason"] = f"illegible: read `{pred_tex}` ({orig_reason})" if orig_reason else f"illegible: read `{pred_tex}`"
                    else:
                        v["reason"] = f"blind_mismatch: read `{pred_tex}`"
            return verdicts, used_model
        except urllib.error.HTTPError as e:
            last_err = e
            body = ""
            try:
                body = e.read().decode("utf-8", errors="ignore")[:500]
            except Exception:
                pass
            if e.code in (408, 429, 500, 502, 503, 504):
                m_wait = re.search(r"retry in (\d+(?:\.\d+)?)s", body, re.IGNORECASE)
                wait_s = min(30.0, float(m_wait.group(1)) + 0.5) if (m_wait and len(models) == 1) else min(30.0, 2.5 * (attempt + 1))
                if rate_limiter is not None:
                    rate_limiter.backoff(wait_s)
                else:
                    time.sleep(wait_s)
                continue
            raise RuntimeError(f"{provider} HTTP {e.code} on {model_id}: {body}") from e
        except json.JSONDecodeError as e:
            # Temperature 0 returns the same unparseable text again: one retry, not ten with 110 s of sleep
            last_err = e
            bad_json += 1
            if bad_json >= 2:
                break
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"{provider} audit failed after {attempt + 1 if max_retries > 0 else 0} attempts: {last_err}")


def call_openrouter_single_recheck(
    strokes: Sequence[np.ndarray],
    target_latex: str,
    pass1_latex: str,
    api_key: str,
    *,
    models: Sequence[str] = DEFAULT_FREE_MODELS,
    provider: str = "openrouter",
    reasoning_effort: str | None = None,
    timeout_s: int = 60,
    max_retries: int = 6,
    rate_limiter: _RateLimiter | None = None,
) -> tuple[dict[str, Any], str]:
    """Individual high-res (960x320) BLIND single-equation re-transcription on Pass-1 disagreements."""
    png_bytes = render_blind_audit_grid([list(strokes)], cols=1, tile_w=960, tile_h=320)
    verdicts, used_model = call_openrouter_audit_grid(
        png_bytes,
        [target_latex],
        api_key,
        models=models,
        provider=provider,
        mode="blind",
        reasoning_effort=reasoning_effort,
        timeout_s=timeout_s,
        max_retries=max_retries,
        rate_limiter=rate_limiter,
    )
    v = verdicts[1]
    if v.get("missing"):
        raise RuntimeError("single recheck returned no verdict")
    return {
        "ok": bool(v.get("ok", False)),
        "exact": bool(v.get("exact", v.get("ok", False))),
        "vlm_legible": bool(v.get("vlm_legible", v.get("ok", False))),
        "latex": str(v.get("latex", "")),
        "reason": str(v.get("reason", "")),
        "legibility": v.get("legibility"),
        "naturalness": v.get("naturalness"),
        "overlap_or_clipping": bool(v.get("overlap_or_clipping", False)),
        "baseline_drift": bool(v.get("baseline_drift", False)),
        "style": str(v.get("style", "")),
    }, used_model


_TOP_LEVEL_ID_RE = re.compile(  # `"id"` preceded by nothing but scalar top-level fields
    rb'\s*\{(?:\s*"(?!id")[^"\\]*"\s*:\s*(?:"(?:[^"\\]|\\.)*"|[-+.0-9eE]+|true|false|null)\s*,)*'
    rb'\s*"id"\s*:\s*("(?:[^"\\]|\\.)*"|-?[0-9]+)\s*[,}]'
)


def _record_id(line: bytes) -> str | None:
    """`str(json.loads(line).get("id", ""))` without parsing the strokes; None if the row is not valid JSON.

    The fast path only takes an `"id"` that no object or array precedes (strokes have ids too), and only from a terminated row with
    balanced braces: a half-written row, also with the next row glued on, is full-parsed and rejected. Assumes unique top-level keys.
    """
    m = _TOP_LEVEL_ID_RE.match(line)
    if m is not None and line.endswith((b"}\n", b"}\r\n")) and line.count(b"{") == line.count(b"}") and b'}{"' not in line:
        try:
            return str(json.loads(m.group(1)))
        except ValueError:
            pass
    try:
        return str(json.loads(line).get("id", ""))
    except Exception:
        return None


def load_done_ids(paths: Sequence[Path]) -> set[str]:
    """IDs of every complete record in the given JSONL files (missing files and broken rows are skipped)."""
    done: set[str] = set()
    for p in paths:
        if p.is_file():
            with p.open("rb") as f:
                done.update(rid for rid in map(_record_id, f) if rid is not None)
    return done


def _end_last_line(path: Path) -> None:
    """Terminate a half-written last row, or the first appended record would be glued to it and lost."""
    if path.is_file() and path.stat().st_size > 0:
        with path.open("rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


def _iter_pending_batches(
    input_jsonl: Path,
    done_ids: set[str],
    tiles_per_call: int,
    max_samples: int = 0,
) -> Iterator[list[dict[str, Any]]]:
    """Stream pending records from a JSONL shard in fixed-size batches to keep RAM bounded."""
    batch: list[dict[str, Any]] = []
    yielded = 0
    with input_jsonl.open("rb") as f:
        for line in f:
            if not line.strip() or (done_ids and _record_id(line) in done_ids):
                continue
            rec = json.loads(line)
            batch.append(rec)
            yielded += 1
            if len(batch) >= tiles_per_call:
                yield batch
                batch = []
            if max_samples > 0 and yielded >= max_samples:
                break
    if batch:
        yield batch


def _audit_one_batch(
    batch: list[dict[str, Any]],
    *,
    api_key: str,
    models: Sequence[str],
    provider: str,
    mode: str,
    reasoning_effort: str | None,
    recheck_failed: bool,
    rate_limiter: _RateLimiter,
) -> tuple[list[tuple[dict[str, Any], bool]], str, int]:
    strokes_batch = [record_strokes_to_arrays(r) for r in batch]
    targets = [str(r.get("latexNormalized") or r.get("latex") or "") for r in batch]
    png_bytes = render_blind_audit_grid(strokes_batch)
    verdicts, used_model = call_openrouter_audit_grid(
        png_bytes,
        targets,
        api_key,
        models=models,
        provider=provider,
        mode=mode,
        reasoning_effort=reasoning_effort,
        rate_limiter=rate_limiter,
    )
    calls = 1
    results: list[tuple[dict[str, Any], bool]] = []
    for i, rec in enumerate(batch):
        v = verdicts.get(i + 1, _extract_verdict_dict({"ok": False, "reason": "missing", "latex": ""}))
        if v.get("missing") and not (recheck_failed and strokes_batch[i]):
            continue  # not judged: leave it for the next resume instead of rejecting it
        recheck_info: dict[str, Any] | None = None
        if (not v["ok"]) and recheck_failed and strokes_batch[i]:
            try:
                rv, r_model = call_openrouter_single_recheck(
                    strokes_batch[i],
                    targets[i],
                    v.get("latex", ""),
                    api_key,
                    models=models,
                    provider=provider,
                    reasoning_effort=reasoning_effort,
                    rate_limiter=rate_limiter,
                )
                calls += 1
                recheck_info = {"model": r_model, **rv}
                if v.get("missing"):
                    v = dict(rv)  # the recheck is the only verdict there is
                elif rv["ok"]:
                    v = {
                        **v,
                        "ok": True,
                        "exact": bool(rv.get("exact", True)),
                        "vlm_legible": bool(rv.get("vlm_legible", True)),
                        "latex": rv.get("latex", v.get("latex", "")),
                        "legibility": rv.get("legibility") if rv.get("legibility") is not None else v.get("legibility"),
                        "naturalness": rv.get("naturalness") if rv.get("naturalness") is not None else v.get("naturalness"),
                        "overlap_or_clipping": bool(rv.get("overlap_or_clipping", v.get("overlap_or_clipping", False))),
                        "baseline_drift": bool(rv.get("baseline_drift", v.get("baseline_drift", False))),
                        "style": rv.get("style") or v.get("style", ""),
                        "reason": f"rescued_single_recheck: {rv.get('reason', '')}",
                    }
            except Exception as e:
                recheck_info = {"error": str(e)}
                if v.get("missing"):
                    continue

        rec.setdefault("metadata", {})
        rec["metadata"]["vlm_audit"] = {
            "provider": provider,
            "model": used_model,
            "mode": mode,
            "ok": bool(v["ok"]),
            "exact": bool(v.get("exact", v["ok"])),
            "vlm_legible": bool(v.get("vlm_legible", v["ok"])),
            "legibility": v.get("legibility"),
            "naturalness": v.get("naturalness"),
            "overlap_or_clipping": bool(v.get("overlap_or_clipping", False)),
            "baseline_drift": bool(v.get("baseline_drift", False)),
            "style": str(v.get("style", "")),
            "reason": str(v.get("reason", "")),
            "vlm_latex": str(v.get("latex", "")),
            **({"recheck": recheck_info} if recheck_info is not None else {}),
        }
        results.append((rec, bool(v["ok"])))
    return results, used_model, calls


def audit_shard(
    input_jsonl: Path,
    out_verified: Path,
    out_rejected: Path,
    api_key: str,
    *,
    models: Sequence[str] = DEFAULT_FREE_MODELS,
    provider: str = "openrouter",
    mode: str = "blind",
    reasoning_effort: str | None = None,
    tiles_per_call: int = 3,
    recheck_failed: bool = True,
    min_delay_s: float = 4.2,
    rpm: float | None = None,
    workers: int = 1,
    max_samples: int = 0,
) -> dict[str, int]:
    """Resumable, streaming, optionally multi-worker VLM auditor over a `stroke-latex-v1` JSONL shard."""
    out_verified.parent.mkdir(parents=True, exist_ok=True)
    out_rejected.parent.mkdir(parents=True, exist_ok=True)

    done_ids = load_done_ids((out_verified, out_rejected))
    for p in (out_verified, out_rejected):
        _end_last_line(p)

    stats = {"accepted": 0, "rejected": 0, "calls": 0}
    rate_limiter = _RateLimiter(rpm=rpm, min_delay_s=min_delay_s)
    eff_workers = max(1, int(workers))
    batch_iter = _iter_pending_batches(input_jsonl, done_ids, tiles_per_call, max_samples=max_samples)

    first_batch = next(batch_iter, None)
    if first_batch is None:
        print(f"[vlm-audit] Nothing left to audit in {input_jsonl}")
        return stats

    def _all_batches() -> Iterator[list[dict[str, Any]]]:
        yield first_batch
        yield from batch_iter

    rpm_desc = f"{60.0 / rate_limiter.interval_s:.1f} RPM" if rate_limiter.interval_s > 0 else "unlimited"
    print(
        f"[vlm-audit:{provider}] Auditing {input_jsonl.name} ({tiles_per_call}/call, "
        f"workers={eff_workers}, cap={rpm_desc}, recheck={recheck_failed}) via {models[0]}...",
        flush=True,
    )

    t_start = time.perf_counter()
    write_lock = threading.Lock()

    def _commit_results(results: list[tuple[dict[str, Any], bool]], used_model: str, calls: int, fv: Any, fr: Any) -> None:
        with write_lock:
            for rec, is_ok in results:
                if is_ok:
                    fv.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["accepted"] += 1
                else:
                    fr.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["rejected"] += 1
            stats["calls"] += calls
            fv.flush()
            fr.flush()
            total_done = stats["accepted"] + stats["rejected"]
            acc_pct = 100.0 * stats["accepted"] / max(1, total_done)
            elapsed_m = max(1e-6, (time.perf_counter() - t_start) / 60.0)
            eq_per_min = total_done / elapsed_m
            calls_per_min = stats["calls"] / elapsed_m
            print(
                f"[vlm-audit:{provider}] {total_done} done | "
                f"accept={acc_pct:.1f}% ({stats['accepted']} ok / {stats['rejected']} rej) | "
                f"{eq_per_min:.0f} eq/min ({calls_per_min:.1f} RPM) | model={used_model}",
                flush=True,
            )

    with out_verified.open("a", encoding="utf-8") as fv, out_rejected.open("a", encoding="utf-8") as fr:
        if eff_workers == 1:
            for batch in _all_batches():
                results, used_model, calls = _audit_one_batch(
                    batch,
                    api_key=api_key,
                    models=models,
                    provider=provider,
                    mode=mode,
                    reasoning_effort=reasoning_effort,
                    recheck_failed=recheck_failed,
                    rate_limiter=rate_limiter,
                )
                _commit_results(results, used_model, calls, fv, fr)
        else:
            max_in_flight = eff_workers * 2
            in_flight: set[Future[tuple[list[tuple[dict[str, Any], bool]], str, int]]] = set()
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                for batch in _all_batches():
                    fut = pool.submit(
                        _audit_one_batch,
                        batch,
                        api_key=api_key,
                        models=models,
                        provider=provider,
                        mode=mode,
                        reasoning_effort=reasoning_effort,
                        recheck_failed=recheck_failed,
                        rate_limiter=rate_limiter,
                    )
                    in_flight.add(fut)
                    if len(in_flight) >= max_in_flight:
                        done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for df in done_futs:
                            try:
                                results, used_model, calls = df.result()
                                _commit_results(results, used_model, calls, fv, fr)
                            except Exception as e:
                                print(f"[vlm-audit:{provider}] WARNING batch failed (will retry on resume): {e}", flush=True)
                while in_flight:
                    done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for df in done_futs:
                        try:
                            results, used_model, calls = df.result()
                            _commit_results(results, used_model, calls, fv, fr)
                        except Exception as e:
                            print(f"[vlm-audit:{provider}] WARNING batch failed (will retry on resume): {e}", flush=True)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit InkForge synthetic shards using Meta Model API, Gemini, or OpenRouter vision models")
    parser.add_argument("--input", type=Path, required=True, help="Input stroke-latex-v1 JSONL shard")
    parser.add_argument("--out-verified", type=Path, required=True, help="Output verified JSONL")
    parser.add_argument("--out-rejected", type=Path, default=None, help="Output rejected JSONL")
    parser.add_argument("--provider", choices=("meta", "gemini", "openrouter"), default="meta", help="Vision API provider (default: meta)")
    parser.add_argument("--models", nargs="+", default=None, help="Model IDs to rotate (default: provider's free vision stack)")
    parser.add_argument("--mode", choices=("blind", "verify"), default="blind", help="blind=zero-sycophancy transcribe+compare")
    parser.add_argument("--reasoning-effort", default=None, help="Optional reasoning effort (e.g. minimal/low/medium for Meta Muse Ember 1.1)")
    parser.add_argument("--tiles-per-call", type=int, default=3, help="Equations packed per high-res grid API call (default 3 = 1x3 vertical strip)")
    parser.add_argument("--no-recheck-failed", action="store_true", help="Disable individual high-res single-image tiebreaker on Pass-1 fails")
    parser.add_argument("--min-delay", type=float, default=None, help="Min seconds between calls (default: 0.45s for meta, 4.2s for gemini/openrouter)")
    parser.add_argument("--rpm", type=float, default=None, help="Target max requests per minute across all workers (default: 130 for meta)")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent worker threads (default: 6 for meta, 1 for gemini/openrouter)")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick sampling audit (0=all)")
    parser.add_argument("--api-key-file", type=Path, default=None, help="Optional path to file containing API key")
    args = parser.parse_args()

    if args.provider == "meta":
        env_vars = ("MODEL_API_KEY", "META_API_KEY")
        default_models = DEFAULT_META_MODELS
        default_delay = 0.0
        default_rpm: float | None = 130.0
        default_workers = 6
        default_effort = "minimal"
    elif args.provider == "gemini":
        env_vars = ("GEMINI_API_KEY",)
        default_models = DEFAULT_GEMINI_MODELS
        default_delay = 4.2
        default_rpm = None
        default_workers = 1
        default_effort = None
    else:
        env_vars = ("OPENROUTER_API_KEY",)
        default_models = DEFAULT_FREE_MODELS
        default_delay = 4.2
        default_rpm = None
        default_workers = 1
        default_effort = None

    api_key = ""
    for ev in env_vars:
        api_key = os.environ.get(ev, "").strip()
        if api_key:
            break
    if not api_key and args.api_key_file and args.api_key_file.is_file():
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit(f"Missing {' / '.join(env_vars)} environment variable (or --api-key-file).")

    models = args.models or default_models
    min_delay_s = args.min_delay if args.min_delay is not None else default_delay
    rpm = args.rpm if args.rpm is not None else default_rpm
    workers = args.workers if args.workers is not None else default_workers
    reasoning_effort = args.reasoning_effort if args.reasoning_effort is not None else default_effort
    out_rej = args.out_rejected or args.out_verified.with_name(args.out_verified.stem + "_rejected.jsonl")
    audit_shard(
        args.input,
        args.out_verified,
        out_rej,
        api_key,
        models=models,
        provider=args.provider,
        mode=args.mode,
        reasoning_effort=reasoning_effort,
        tiles_per_call=args.tiles_per_call,
        recheck_failed=(not args.no_recheck_failed),
        min_delay_s=min_delay_s,
        rpm=rpm,
        workers=workers,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
