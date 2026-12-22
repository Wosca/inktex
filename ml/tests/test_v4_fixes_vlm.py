"""Regression tests for the v4 audit fixes in the VLM verify / prompt bank / cache cleaning tools (no network, no real data)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import threading
from typing import Any
import urllib.error

import numpy as np
import pytest

from inkforge import audit_human_cache_meta as ah
from inkforge import build_clean_cache_v4 as bc
from inkforge import generate_prompt_bank as pb
from inkforge import triage_human_meta as tr
from inkforge import verify_openrouter as vo
from inkforge.tokenizer import InkForgeTokenizer

STROKES = [{"points": [{"x": 0.0, "y": 0.0}, {"x": 10.0, "y": 10.0}]}]


# ---------------------------------------------------------------- 1. prompt cleaner

@pytest.mark.parametrize(("raw", "want"), [
    # `\left` / `\right` are whole commands, not prefixes of arrows
    (r"x \rightarrow y+1", r"x \rightarrow y+1"),
    (r"a \leftarrow b+1", r"a \leftarrow b+1"),
    (r"a \leftrightarrow b+1", r"a \leftrightarrow b+1"),
    (r"x \longrightarrow y+1", r"x \longrightarrow y+1"),
    (r"(a \Leftrightarrow b)", r"(a \Leftrightarrow b)"),
    (r"f: A \to B", r"f: A \rightarrow B"),
    (r"\lim_{x\to0} f(x)", r"\lim_{x\rightarrow0} f(x)"),
    (r"\left( x+1 \right)^2", r"( x+1 )^2"),
    (r"\left. f(x) \right|_{0}", r"f(x) |_{0}"),
    # aliases with and without a trailing space, and commands that only start like an alias
    (r"x\le0+y", r"x\leq0+y"),
    (r"x \ge y+1", r"x \geq y+1"),
    (r"x\ne y+1", r"x\neq y+1"),
    (r"x\leq y \geq z \neq 1", r"x\leq y \geq z \neq 1"),
    (r"\neg p \wedge q \ne r", r"\neg p \wedge q \neq r"),
    # signs and decimals are not list markers
    ("-x + 3 = 7", "-x + 3 = 7"),
    ("- x + 1 = 2", "- x + 1 = 2"),
    ("0.5 x + y", "0.5 x + y"),
    ("3.14 r^2", "3.14 r^2"),
    ("2.5x + 1", "2.5x + 1"),
    (r"0.\overline{3} = \frac{1}{3}", r"0.\overline{3} = \frac{1}{3}"),
    ("(1) x + 2 = 3", "(1) x + 2 = 3"),
    # real list markers
    ("1. x+1=y", "x+1=y"),
    ("2) y+1=z", "y+1=z"),
    ("2)y+1=z", "y+1=z"),
    ("12. -x + 3", "-x + 3"),
    ("3. 5 + x = y", "5 + x = y"),
    ("* a+b=c", "a+b=c"),
    ("\u2022 a+b=c", "a+b=c"),
    # row breaks survive, accidental double escaping does not
    (r"a = b \\ \sin x", r"a = b \\ \sin x"),
    (r"a = b \\\sin x", r"a = b \\\sin x"),
    (r"a = b \\ c = d", r"a = b \\ c = d"),
    (r"a = b \\c = d", r"a = b \\c = d"),
    (r"\\frac{a}{b}", r"\frac{a}{b}"),
    (r"\\sin x + \\cos y", r"\sin x + \cos y"),
    (r"a \\ne b + 1", r"a \neq b + 1"),
    (r"\\frac{a}{b} \\\\ \\sin x", r"\frac{a}{b} \\ \sin x"),
    (r"\\begin{bmatrix}a&b\\\\c&d\\end{bmatrix}", r"\begin{bmatrix}a&b\\c&d\end{bmatrix}"),
    (r"\begin{bmatrix}a&b\\\alpha&d\end{bmatrix}", r"\begin{bmatrix}a&b\\\alpha&d\end{bmatrix}"),
])
def test_clean_candidate_line_keeps_the_math(raw: str, want: str) -> None:
    assert pb.clean_candidate_line(raw) == want


@pytest.mark.parametrize("raw", [
    r"\textstyle x+1", r"\color{red} x+1", r"\colorbox{red}{x+1}", r"x+1 \tag{1}", r"\boldsymbol{x}+1", r"\bm{x}+1=2",
    r"\begin{aligned} x \end{aligned}", r"\begin{align*} x \end{align*}", r"\cancelto{0}{x+1}",
])
def test_clean_candidate_line_still_rejects_forbidden_commands(raw: str) -> None:
    assert pb.clean_candidate_line(raw) is None


@pytest.fixture(scope="module")
def tokenizers() -> tuple[InkForgeTokenizer, pb.LatexTokenizerV3]:
    corpus = [r"x \rightarrow y \leftarrow a \leftrightarrow b \leq \geq \neq \sin \cos \frac{0.5}{1234} - + = ( ) ^ _ \alpha \lim r z \\ c d"]
    v3 = pb.LatexTokenizerV3.build([pb.safe_standardize_v3(c) for c in corpus], min_frequency=1)
    if_tok = InkForgeTokenizer.build(corpus, min_frequency=1)
    return if_tok, v3


@pytest.mark.parametrize(("raw", "needle"), [
    (r"x \rightarrow y+1", r"\rightarrow"), (r"a \leftarrow b+1", r"\leftarrow"), (r"-x + 3 = 4", "-x"), ("0.5 x + y", "0.5"),
    (r"a = b \\ \sin x", r"\sin"), (r"a = b \\\sin x", "\\\\\\sin"), (r"\left( x+1 \right)^2", "( x+1 )"),
])
def test_validate_prompt_accepts_the_cleaned_lines(tokenizers: Any, raw: str, needle: str) -> None:
    rec = pb.validate_prompt(raw, *tokenizers)
    assert rec is not None and needle in rec["latex"]


# ---------------------------------------------------------------- 2. API failures

class _HasNothing:
    @staticmethod
    def load(_path: Path) -> object:
        return object()


def _bank(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, api: Any, **kw: Any) -> dict[str, Any]:
    monkeypatch.setattr(pb, "InkForgeTokenizer", _HasNothing)
    monkeypatch.setattr(pb, "LatexTokenizerV3", _HasNothing)
    monkeypatch.setattr(pb, "call_text_api", api)
    monkeypatch.setattr(pb, "validate_prompt", lambda ln, *_a, **_k: {
        "latex": ln, "normalized_latex": ln, "std_v3": ln, "kind": "line", "token_len": 5, "canon_key": ln})
    return pb.generate_bank(out_path=tmp_path / "bank.jsonl", target_count=kw.pop("target_count", 10_000), api_key="k", rpm=1e9, max_calls=0, **kw)


class _EndlessLoop(BaseException):
    pass


class _FakeApi:
    """Raises `err` from call number `ok_calls` on; the cap turns the old endless loop into a failure instead of a hang."""

    def __init__(self, err: Exception | None, ok_calls: int = 0, cap: int = 400) -> None:
        self.err, self.ok_calls, self.cap, self.n, self.lock = err, ok_calls, cap, 0, threading.Lock()

    def __call__(self, *_a: Any, **_k: Any) -> str:
        with self.lock:
            n = self.n
            self.n += 1
        if n >= self.cap:
            raise _EndlessLoop
        if n < self.ok_calls:
            return f"x_{n} + 1\ny_{n} + 1"
        if self.err is None:
            return ""
        raise self.err


def test_permanent_errors_stop_quickly_and_keep_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    api = _FakeApi(pb.ApiError("HTTP 401: bad key", permanent=True), ok_calls=4)
    summary = _bank(monkeypatch, tmp_path, api, workers=2)
    assert "401" in summary["aborted"] and "permanent" in summary["aborted"]
    assert api.n <= 4 + 3 + 2 * 2
    rows = [json.loads(ln) for ln in (tmp_path / "bank.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8 == summary["new_prompts_this_run"]
    assert json.loads((tmp_path / "bank_summary.json").read_text(encoding="utf-8"))["aborted"] == summary["aborted"]


@pytest.mark.parametrize("err", [RuntimeError("HTTP 503"), TimeoutError("slow"), None])
def test_transient_errors_and_empty_replies_stop_after_the_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, err: Exception | None) -> None:
    api = _FakeApi(err)
    summary = _bank(monkeypatch, tmp_path, api, workers=2, max_consecutive_failures=10)
    assert summary["aborted"].startswith("10 failed API calls")
    assert 10 <= api.n <= 14


def test_success_resets_the_failure_count(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = iter(range(10_000))

    def flaky(*_a: Any, **_k: Any) -> str:
        n = next(calls)
        if n % 3:  # two permanent-looking failures between any two successes
            raise pb.ApiError("HTTP 404", permanent=True)
        return f"x_{n} + 1"

    summary = _bank(monkeypatch, tmp_path, flaky, workers=1, target_count=20, max_consecutive_failures=3)
    assert "aborted" not in summary and summary["total_prompts"] == 20


def test_failure_guard_is_exact_under_threads() -> None:
    guard, hits = pb.FailureGuard(1000), []
    threads = [threading.Thread(target=lambda: hits.extend(r for _ in range(125) if (r := guard.failure("x")))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(hits) == 1 and hits[0].startswith("1000 ")


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", None, io.BytesIO(b"{}"))  # type: ignore[arg-type]


@pytest.mark.parametrize(("code", "permanent", "attempts"), [
    (400, True, 1), (401, True, 1), (402, True, 1), (403, True, 1), (404, True, 1), (408, False, 3), (429, False, 3), (500, False, 3), (529, False, 3),
])
def test_call_text_api_classifies_http_errors(monkeypatch: pytest.MonkeyPatch, code: int, permanent: bool, attempts: int) -> None:
    seen = []

    def fake_urlopen(*_a: Any, **_k: Any) -> Any:
        seen.append(1)
        raise _http_error(code)

    monkeypatch.setattr(pb.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(pb.time, "sleep", lambda _s: None)
    with pytest.raises(pb.ApiError) as ei:
        pb.call_text_api("p", "k", max_retries=3)
    assert ei.value.permanent is permanent and len(seen) == attempts and str(code) in str(ei.value)


def test_main_exits_non_zero_when_aborted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "k")
    monkeypatch.setattr(pb, "generate_bank", lambda **_k: {"aborted": "3 permanent API errors", "new_prompts_this_run": 7})
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "b.jsonl")])
    with pytest.raises(SystemExit) as ei:
        pb.main()
    assert "permanent" in str(ei.value.code)  # a string code means exit status 1


# ---------------------------------------------------------------- 3. human audit

def _verdict(latex: str, **kw: Any) -> dict[str, Any]:
    return {"exact": False, "vlm_legible": True, "legibility": 5, "naturalness": 4, "overlap_or_clipping": False, "latex": latex, **kw}


@pytest.mark.parametrize(("target", "read"), [
    ("x^2+1", "x^3+1"), (r"\frac{a}{b}+c", r"\frac{a}{d}+c"), (r"\sum_{m=2}^{N+1}", r"\sum_{n=2}^{N+1}"), ("x_1+y", "x^1+y"), (r"\log x", r"\ln x"),
])
def test_confident_different_reading_is_flagged_but_kept(target: str, read: str) -> None:
    v = _verdict(read)
    assert ah.confident_mismatch(v, target) is True
    assert ah.is_clean_human_sample(v) is True
    # an unsure read proves nothing about the label
    for unsure in ({"legibility": 3}, {"legibility": None}, {"vlm_legible": False}, {"exact": True}):
        assert ah.confident_mismatch({**v, **unsure}, target) is False
    # the other drop reasons still apply
    assert ah.human_drop_reason({**v, "vlm_legible": False, "legibility": 4}) == ""
    assert ah.human_drop_reason({**v, "vlm_legible": False, "legibility": 3}) == "illegible"
    assert ah.human_drop_reason({**v, "legibility": 2}) == "illegible"
    assert ah.human_drop_reason({**v, "overlap_or_clipping": True}) == "clipped"


@pytest.mark.parametrize(("target", "read"), [
    ("logv=2", r"\log v = 2"), (r"a=bcosC", r"a=b\cos C"), (r"\mathcal{P}(x)", "P(x)"), (r"\text{B.A.}", "B. A."), (r"\frac{b}{||\vec{w}||}", r"\frac{b}{\|\vec{w}\|}"),
    (r"\nu=w+1", r"v = \omega + 1"), ("p=50%", r"p = 50\%"), (r"\boxed{u=1}", "u=1"), (r"\langle p,q\rangle", "<p, q>"), ("1+o", "l + 0"),
    (r"(\begin{matrix}n\\2i\end{matrix})", r"\binom{n}{2i}"), (r"A=(\begin{matrix}a&b\\c&d\\\end{matrix})", r"A = \begin{pmatrix} a & b \\ c & d \end{pmatrix}"),
    (r"\top", "T"), (r"\lfloor", "L"),  # isolated symbols have no context
])
def test_notation_only_difference_is_not_a_mislabel(target: str, read: str) -> None:
    assert ah.confident_mismatch(_verdict(read), target) is False


def test_audit_batch_records_reason_and_skips_unjudged(monkeypatch: pytest.MonkeyPatch) -> None:
    verdicts = {1: _verdict("x+2"), 2: {**_verdict(""), "missing": True}, 3: _verdict("", legibility=None), 4: _verdict("x+1", exact=True)}
    monkeypatch.setattr(ah, "call_openrouter_audit_grid", lambda *_a, **_k: (verdicts, "m"))
    batch = [{"sample_idx": i, "source": "s", "writer_id": 0, "n_points": 2, "latex": "x+1", "strokes": [np.zeros((2, 2))]} for i in range(5)]
    out = ah._audit_cache_batch(batch, api_key="k", models=["m"], reasoning_effort="minimal", rate_limiter=vo._RateLimiter(rpm=1e9))
    assert [(r["sample_idx"], r["keep_clean_human"], r["drop_reason"], r["confident_mismatch"]) for r in out] == [(0, True, "", True), (3, True, "", False)]


# ---------------------------------------------------------------- 4. fast resume

def _slow_id(line: bytes) -> str | None:
    try:
        return str(json.loads(line).get("id", ""))
    except Exception:
        return None


TRICKY_ROWS = [
    b'{"id": "a1", "strokes": [{"points": [[0, 1]]}]}\n',
    b'{"id":"a2","x":1}\r\n',
    b'  { "schemaVersion" : "stroke-latex-v1" , "n": -1.5e3, "ok": true, "z": null, "id" : "a3" , "strokes": []}\n',
    b'{"strokes": [{"id": "stroke-1"}], "id": "a4"}\n',
    b'{"metadata": {"id": "nested"}, "id": "a5"}\n',
    b'{"id": "a6", "metadata": {"id": "nested"}}\n',
    b'{"metadata": {"id": "nested-only"}}\n',
    b'{"id": "q\\"uo\\\\te\\u00e9", "x": 1}\n',
    '{"id": "caf\u00e9", "x": 1}\n'.encode(),
    b'{"latex": "say \\"id\\": \\"fake\\",", "id": "a7"}\n',
    b'{"latex": "\\\\", "id": "a8"}\n',
    b'{"id": 17}\n',
    b'{"id": -0, "x": 1}\n',
    b'{"id": 1.50, "x": 1}\n',
    b'{"id": null, "x": 1}\n',
    b'{"id": ["l"], "x": 1}\n',
    b'{"id": "a9", "latex": "\\\\{ x [", "strokes": [{"id": "0"}, {"id": "1"}]}\n',
    b'{"idx": "no", "id2": "no"}\n',
    b'{}\n',
    b'\n',
    b'[1, 2]\n',
    b'{"id": "glued", "strokes": [{"x": 1{"id": "next", "strokes": []}\n',
    b'{"id": "cut", "strokes": [{"x": 1}',
    b'{"id": "cut", "strokes": [{"x": 1}\n',
    b'{"v": 1, "id": "glued", "strokes": [{"id": "0", "points": [{"x{"v": 1, "id": "next", "strokes": [{"id": "0", "points": []}]}\n',
    b'{"id": "cu',
    b'{"id": "two", "x": {}}{"id": "rows", "x": {}}\n',
    b'{"id": "whole-but-no-newline", "x": {}}',
]


@pytest.mark.parametrize("line", TRICKY_ROWS)
def test_record_id_equals_full_parse(line: bytes) -> None:
    assert vo._record_id(line) == _slow_id(line)


def test_load_done_ids_does_not_parse_whole_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "done.jsonl"
    rows = [{"schemaVersion": "stroke-latex-v1", "id": f"r{i}", "strokes": [{"id": "0", "points": [{"x": 0.5, "y": 1.5}] * 50}]} for i in range(20)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"id": "cut", "strokes": [{"po', encoding="utf-8")
    parsed: list[int] = []
    real = json.loads
    monkeypatch.setattr(vo.json, "loads", lambda s, *a, **k: (parsed.append(len(s)), real(s, *a, **k))[1])
    assert vo.load_done_ids((p, tmp_path / "absent.jsonl")) == {f"r{i}" for i in range(20)}
    assert max(parsed) < 60  # ids, and the cut last row


def test_resume_after_a_cut_row_rejudges_it_and_keeps_new_rows_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp, ok, rej = tmp_path / "in.jsonl", tmp_path / "ok.jsonl", tmp_path / "rej.jsonl"
    inp.write_text("".join(json.dumps({"id": f"r{i}", "latex": "x+1", "strokes": STROKES}) + "\n" for i in range(3)), encoding="utf-8")
    ok.write_text(json.dumps({"id": "r0", "strokes": STROKES}) + '\n{"id": "r1", "strokes": [{"points"', encoding="utf-8")
    monkeypatch.setattr(vo, "call_openrouter_audit_grid", lambda _p, t, _k, **_kw: ({i + 1: {**_verdict("x+1"), "ok": True} for i in range(len(t))}, "m"))
    stats = vo.audit_shard(inp, ok, rej, "k", models=["m"], provider="meta", min_delay_s=0.0, rpm=1e9)
    assert stats["accepted"] == 2
    assert vo.load_done_ids((ok,)) == {"r0", "r1", "r2"}


# ---------------------------------------------------------------- 5. clean cache alignment

def _make_cache(root: Path) -> list[dict[str, Any]]:
    labels, writers, sources, lens = ["x+1", r"\frac{a}{b}", "y=2", "a-b"], [3, 0, 5, 7], [0, 1, 1, 0], [4, 6, 5, 3]
    tok = InkForgeTokenizer.build(labels, min_frequency=1)
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir()
    (root / "val" / "marker.txt").write_text("val", encoding="utf-8")
    tok.save(root / "tokenizer.json")
    (root / "meta.json").write_text(json.dumps({"sources": ["crohme", "iamondo"], "train_samples": 4}), encoding="utf-8")
    ids = [tok.encode(s) for s in labels]
    arrays = {
        "points_xy": np.arange(2 * sum(lens), dtype=np.float32).reshape(-1, 2), "points_pen": np.zeros(sum(lens), np.uint8),
        "pt_offsets": np.cumsum([0, *lens]), "tokens": np.concatenate([np.asarray(i, np.int64) for i in ids]),
        "tok_offsets": np.cumsum([0, *map(len, ids)]), "source_ids": np.asarray(sources, np.uint8), "writer_ids": np.asarray(writers, np.int32),
    }
    for name, arr in arrays.items():
        np.save(root / "train" / f"{name}.npy", arr)
    names = ["crohme", "iamondo"]
    return [{"sample_idx": i, "source": names[sources[i]], "writer_id": writers[i], "n_points": lens[i], "latex": tok.decode(list(ids[i]))} for i in range(4)]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _run_clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rows: list[dict[str, Any]], keep: list[dict[str, Any]], *extra: str) -> Path:
    _write_jsonl(tmp_path / "audit.jsonl", rows)
    keep_p = _write_jsonl(tmp_path / "keep.jsonl", keep)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--src-cache", str(tmp_path / "src"), "--keep-jsonl", str(keep_p), "--dna-jsonl", str(tmp_path / "none"),
                                      "--out-cache", str(out), *extra])
    bc.main()
    return out


def _keep_rows(rows: list[dict[str, Any]], flags: list[bool]) -> list[dict[str, Any]]:
    return [{"audit_file": "audit.jsonl", "source": r["source"], "sample_idx": r["sample_idx"], "keep_clean_v2": k} for r, k in zip(rows, flags)]


def test_clean_cache_aligned_audit_builds_and_latest_verdict_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = _make_cache(tmp_path / "src")
    keep = _keep_rows(rows, [True, True, False, True]) + _keep_rows(rows[1:3], [False, True])
    dry = _run_clean(monkeypatch, tmp_path, rows, keep, "--dry-run")
    assert not dry.exists()
    out = _run_clean(monkeypatch, tmp_path, rows, keep)
    assert np.load(out / "train" / "orig_sample_indices.npy").tolist() == [0, 2, 3]
    assert (out / "val" / "marker.txt").is_file()


@pytest.mark.parametrize(("field", "value"), [("writer_id", 99), ("n_points", 1), ("latex", "x+2"), ("source", "iamondo"), ("sample_idx", 4)])
def test_clean_cache_aborts_before_writing_on_any_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, value: Any) -> None:
    rows = _make_cache(tmp_path / "src")
    keep = _keep_rows(rows, [True] * 4)
    rows[0] = {**rows[0], field: value}
    with pytest.raises(bc.CacheAlignmentError, match=r"1 audit rows do not match"):
        _run_clean(monkeypatch, tmp_path, rows, keep)
    assert not (tmp_path / "out").exists()


def test_clean_cache_rows_without_identity_warn_and_check_range(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make_cache(tmp_path / "src")
    p = _write_jsonl(tmp_path / "bare.jsonl", [{"sample_idx": i} for i in range(4)])
    assert bc.validate_audit_alignment(tmp_path / "src", [p]) == {"bare.jsonl": {"rows": 4}}
    assert "no identity fields" in capsys.readouterr().out
    with pytest.raises(bc.CacheAlignmentError, match="outside the cache"):
        bc.validate_audit_alignment(tmp_path / "src", [_write_jsonl(p, [{"sample_idx": -1}])])


def test_clean_cache_refuses_to_overwrite_its_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = _make_cache(tmp_path / "src")
    with pytest.raises(SystemExit):
        _run_clean(monkeypatch, tmp_path, rows, _keep_rows(rows, [True] * 4), "--out-cache", str(tmp_path / "src"))
    assert (tmp_path / "src" / "val" / "marker.txt").is_file()


# ---------------------------------------------------------------- 6. verdict parsing and storage

def _read(body: str) -> str:
    """The LaTeX decoded from a reply whose JSON string literal holds exactly `body`."""
    return vo.parse_vlm_verdict_json('{"1": {"latex": "' + body + '", "legible": true, "legibility": 5}}', 1)[1]["latex"]


@pytest.mark.parametrize("latex", [
    r"\frac{a}{b}", r"\nu + \times \tau", r"a \\ \nu = 1", r"\begin{cases} x & \text{if } y \\ \rho & \text{otherwise} \end{cases}", r"\{x\} \| y \, z",
    "a = b \\\\\nu = 1", "\\frac{a}{b}\n\\nu", "x = 1\ny = 2", r"\underline{u} \upsilon", "\u2264 x", 'say "x" / y', r"\\", "\\sin x \\\\\nto be", "a\tb",
])
@pytest.mark.parametrize("ascii_only", [True, False])
def test_correct_json_is_never_changed(latex: str, ascii_only: bool) -> None:
    body = json.dumps(latex, ensure_ascii=ascii_only)[1:-1]
    assert vo._repair_json_string(body) == body
    assert _read(body) == latex


@pytest.mark.parametrize(("body", "want"), [
    (r"\frac{a}{b}", r"\frac{a}{b}"), (r"\nu", r"\nu"), (r"a \times b", r"a \times b"), (r"\beta + \rho", r"\beta + \rho"), (r"\neq \nabla", r"\neq \nabla"),
    (r"\underline{x} \upsilon", r"\underline{x} \upsilon"), (r"\alpha \{x\}", r"\alpha \{x\}"), (r"x\textcircled{a}y", r"x\textcircled{a}y"),
    (r"a \\ \nu = \theta", r"a \\ \nu = \theta"), (r"a \\\nu = \theta", r"a \\\nu = \theta"), (r"\alpha \\y = 1", r"\alpha \\y = 1"),
    (r"\\frac{a}{b} \times c", r"\frac{a}{b} \times c"), (r"\\alpha \\\\ \times c", r"\alpha \\ \times c"), (r"\u2264 \alpha", "\u2264 \\alpha"),
])
def test_single_backslash_latex_is_repaired(body: str, want: str) -> None:
    assert _read(body) == want


def test_one_tile_reply_without_tile_number() -> None:
    flat = '{"latex": "x+1", "legible": true, "legibility": 4}'
    for reply in (flat, f"[{flat}]", f'{{"1": {flat}}}', f'{{"results": [{flat}]}}', f"```json\n{flat}\n```"):
        v = vo.parse_vlm_verdict_json(reply, 1)[1]
        assert (v["latex"], v["legibility"], v.get("missing", False)) == ("x+1", 4, False)


def test_truncated_reply_keeps_complete_tiles_only() -> None:
    full = json.dumps({str(i): {"latex": rf"\frac{{{i}}}{{b}}", "legible": True, "legibility": 5} for i in (1, 2, 3)})
    got = vo.parse_vlm_verdict_json("```json\n" + full[: full.index('"3"') + 20], 3)
    assert [got[i]["latex"] for i in (1, 2, 3)] == [r"\frac{1}{b}", r"\frac{2}{b}", ""]
    assert [bool(got[i].get("missing")) for i in (1, 2, 3)] == [False, False, True]
    with pytest.raises(json.JSONDecodeError):
        vo.parse_vlm_verdict_json(full[:20], 3)


def test_comparator_keeps_case_that_carries_meaning() -> None:
    n = vo._normalize_for_vlm_compare
    assert n("P(X=x)") != n("p(x=X)") and n("P(X=x)") != n("P(x=x)")
    assert n("P(X=x)") == n("p(X = x)") and n("X+1") == n("x+1")
    assert n(r"(\begin{matrix}a\\b\\\end{matrix})") == n(r"\begin{pmatrix}a\\b\end{pmatrix}")


def _rec(i: int) -> dict[str, Any]:
    return {"id": f"r{i}", "latex": "x+1", "strokes": STROKES}


def _missing() -> dict[str, Any]:
    return vo.parse_vlm_verdict_json("{}", 1)[1]


def _audit_batch(recheck: bool) -> list[tuple[dict[str, Any], bool]]:
    return vo._audit_one_batch([_rec(0), _rec(1)], api_key="k", models=["m"], provider="meta", mode="blind", reasoning_effort=None,
                               recheck_failed=recheck, rate_limiter=vo._RateLimiter(rpm=1e9))[0]


@pytest.mark.parametrize("recheck", [True, False])
def test_unjudged_tile_is_never_stored_as_rejected(monkeypatch: pytest.MonkeyPatch, recheck: bool) -> None:
    good = {**_verdict("x+1", exact=True), "ok": True}
    monkeypatch.setattr(vo, "call_openrouter_audit_grid", lambda _p, t, _k, **_kw: ({1: _missing(), 2: good} if len(t) == 2 else {1: _missing()}, "m"))
    assert [(r["id"], ok) for r, ok in _audit_batch(recheck)] == [("r1", True)]


def test_recheck_verdict_replaces_a_missing_first_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = {**_verdict("x+7", legibility=2), "ok": False, "reason": "blind_mismatch"}
    monkeypatch.setattr(vo, "call_openrouter_audit_grid", lambda _p, t, _k, **_kw: ({1: _missing(), 2: _missing()} if len(t) == 2 else {1: dict(bad)}, "m"))
    rec, ok = _audit_batch(True)[0]
    audit = rec["metadata"]["vlm_audit"]
    assert not ok and (audit["vlm_latex"], audit["legibility"], audit["reason"]) == ("x+7", 2, "blind_mismatch")


def _reply(monkeypatch: pytest.MonkeyPatch, content: str) -> tuple[list[int], list[float]]:
    calls: list[int] = []
    sleeps: list[float] = []

    def fake_urlopen(*_a: Any, **_k: Any) -> io.BytesIO:
        calls.append(1)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    monkeypatch.setattr(vo.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(vo.time, "sleep", sleeps.append)
    return calls, sleeps


def test_unparseable_reply_is_retried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, sleeps = _reply(monkeypatch, "I cannot read this image {")
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        vo.call_openrouter_audit_grid(b"png", ["x"], "k", models=["m"], provider="meta")
    assert len(calls) == 2 and not sleeps


def test_single_backslash_reply_matches_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    _reply(monkeypatch, r'{"1": {"latex": "\frac{a}{b} \times \nu", "legible": true, "legibility": 5}}')
    v = vo.call_openrouter_audit_grid(b"png", [r"\frac{a}{b}\times\nu"], "k", models=["m"], provider="meta")[0][1]
    assert v["exact"] and v["ok"]


def _triage(monkeypatch: pytest.MonkeyPatch, first: dict[str, Any], second: dict[str, Any]) -> list[dict[str, Any]]:
    replies = iter([first, second])
    monkeypatch.setattr(tr, "render_png_grid", lambda *_a, **_k: b"png")
    monkeypatch.setattr(tr, "call_openrouter_audit_grid", lambda *_a, **_k: ({1: next(replies)}, "m"))
    rec = {"id": "r", "gt_latex": "x+1", "inktex_latex": "x+7"}
    return tr._process_batch([(rec, b"png")], api_key="k", models=["m"], reasoning_effort="minimal", recheck_non_match=True,
                             rate_limiter=vo._RateLimiter(rpm=1e9))[0]


@pytest.mark.parametrize("empty", [_missing(), _verdict("", legibility=1)])
def test_triage_empty_recheck_keeps_pass1(monkeypatch: pytest.MonkeyPatch, empty: dict[str, Any]) -> None:
    (row,) = _triage(monkeypatch, _verdict("x+7"), empty)
    assert row["triage"]["category"] == "quarantine_likely_mislabeled" and row["triage"]["muse_latex"] == "x+7"
    assert "no reading" in row["triage"]["recheck"]["error"]


def test_triage_without_any_verdict_is_not_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _triage(monkeypatch, _missing(), _missing()) == []
    (row,) = _triage(monkeypatch, _missing(), _verdict("x+1"))
    assert row["triage"]["category"] == "confirmed_hard_clean"


@pytest.mark.parametrize(("target", "read"), [
    (r"\prime", "/"), (r"\|", "11"), (r"\parallel", "//"), (r"\not\equiv", r"\neq"),  # one symbol, although folding yields two tokens
    (r"\phi=0mod2\pi", r"\phi = 0 \bmod 2\pi"), ("a=b(mod n)", r"a = b \pmod{n}"),
])
def test_one_symbol_labels_and_modulo_spellings_are_not_mismatches(target: str, read: str) -> None:
    assert ah.confident_mismatch(_verdict(read), target) is False


@pytest.mark.parametrize(("raw", "want"), [
    (r"\\int_0^1 x\\,dx = \\frac{1}{2}", r"\int_0^1 x\,dx = \frac{1}{2}"),
    (r"A = \\{x \\mid x > 0\\}", r"A = \{x \mid x > 0\}"),
    (r"\frac{a}{b} \\{x}", r"\frac{a}{b} \\{x}"),  # a real command elsewhere: this `\\` is a row break
])
def test_double_escaped_spacing_and_braces(raw: str, want: str) -> None:
    assert pb._undouble_backslashes(raw) == want


@pytest.mark.parametrize("target, read", [
    (r"X\backslash E", r"X \setminus E"), (r"x^\prime+y", "x^1 + y"), (r"\text{who'd}", "who'd"), (r"A^\top y", "A^T y"),
    ("p^a\\ ", "p^a"), (r"\lceil m/2\rceil", "[m/2]"),
])
def test_same_ink_different_notation_is_not_a_mismatch(target, read):
    assert ah.confident_mismatch(_verdict(read), target) is False


def test_control_space_fold_keeps_row_breaks():
    assert ah._visible_key("a\\\\ b") != ah._visible_key("a b")


# ---------------------------------------------------------------- stretched composer dots

def test_drop_stretched_dots_only_turns_kept_rows_off(tmp_path: Path) -> None:
    from inkforge import drop_stretched_dots as dsd

    labels = [("composed", r"\vec{u}\cdot\vec{v}=0"), ("mathwriting", r"\vec{u}\cdot\vec{v}=0"), ("composed_v3", r"\hat{x}\cdot\bar{y}+\tilde{\phi}\equiv0"),
              ("composed_v3", r"lim_{x\rightarrow\infty}\ldots"), ("composed", r"\vec{a}\cdot\vec{b}=0")]
    (tmp_path / "audit.jsonl").write_text("".join(json.dumps({"sample_idx": i, "source": s, "latex": t}) + "\n" for i, (s, t) in enumerate(labels)), encoding="utf-8")
    keep = tmp_path / "keep.jsonl"
    rows = [{"audit_file": "audit.jsonl", "source": s, "sample_idx": i, "keep_clean_v2": i != 4} for i, (s, _) in enumerate(labels)]
    keep.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    before = keep.read_bytes()
    out = tmp_path / "keep_v3.jsonl"
    assert dsd.main(["--keep-jsonl", str(keep), "--out-jsonl", str(out)]) == {("composed", labels[0][1]): 1, ("composed_v3", labels[3][1]): 1}
    got = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["keep_clean_v2"] for r in got] == [False, True, True, False, False]
    assert [r.get("drop_reason") for r in got] == ["stretched_dot", None, None, "stretched_dot", None]
    assert keep.read_bytes() == before
    with pytest.raises(SystemExit, match="already exists"):
        dsd.main(["--keep-jsonl", str(keep), "--out-jsonl", str(out)])


def test_clean_builder_refuses_an_existing_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "old"
    out.mkdir()
    (out / "meta.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--src-cache", str(tmp_path / "src"), "--out-cache", str(out)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bc.main()
