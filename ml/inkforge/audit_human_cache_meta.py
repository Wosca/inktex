"""Item #3B: Audit & Style-Tag `inkforge_data_v3_spelled/train` Human Cache via Meta Muse Ember 1.1.

Scans human training samples (`crohme`, `iamondo`, `mathwriting`, etc. — strictly `train/` ONLY)
in `inkforge_data_v3_spelled` using blind Meta Muse Ember 1.1 to:
  1. Flag & filter worst ~5–10% scribbles, strikeouts, clipped, or illegible human samples.
  2. Emit coarse style tags (`neat`, `normal`, `messy_fast`, `cramped`) + `legibility` (1–5) +
     `naturalness` (1–5) + `overlap_or_clipping` + `baseline_drift` for style-conditioned InkForge v4.

Resumable via `sample_idx` in `--out-jsonl`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Iterator, Sequence

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.tokenizer import InkForgeTokenizer  # noqa: E402
from inkforge.verify_openrouter import (  # noqa: E402
    DEFAULT_META_MODELS,
    _RateLimiter,
    _normalize_for_vlm_compare,
    call_openrouter_audit_grid,
    render_blind_audit_grid,
)


def decode_strokes_from_cache(xy: np.ndarray, pen: np.ndarray) -> list[np.ndarray]:
    """Split contiguous `(N, 2)` points into stroke arrays using `pen == 1` as end-of-stroke."""
    if len(xy) == 0:
        return []
    xy64 = np.asarray(xy, dtype=np.float64)
    pen_u8 = np.asarray(pen, dtype=np.uint8)
    strokes: list[np.ndarray] = []
    start = 0
    end_idxs = np.flatnonzero(pen_u8 >= 1)
    for ei in end_idxs:
        e = int(ei) + 1
        if e > start:
            strokes.append(xy64[start:e])
        start = e
    if start < len(xy64):
        strokes.append(xy64[start:])
    return strokes


# Not visible in ink: grouping, font/text wrappers, spacing
_INVISIBLE_TOKENS = frozenset({
    "{", "}", "~", "\\ ", r"\text", r"\mbox", r"\operatorname", r"\mathrm", r"\mathit", r"\mathbf", r"\mathbb", r"\mathds", r"\mathcal",
    r"\mathscr", r"\mathfrak", r"\mathsf", r"\boldsymbol", r"\bm", r"\limits", r"\nolimits", r"\boxed",
})
# Same pen shape, different command: the reading says nothing about the ink
_SAME_SHAPE = {tok: group[0] for group in (
    ("v", r"\nu", r"\upsilon", r"\vee", r"\bigvee"), ("w", r"\omega", r"\varpi"), ("x", r"\chi", r"\times"), ("p", r"\rho"),
    ("a", r"\alpha"), ("o", "0", r"\circ", r"\bigcirc"), ("l", "1", "I", "|", r"\ell", r"\iota", r"\prime"), ("k", r"\kappa"),
    ("e", r"\epsilon", r"\in"), ("t", r"\tau", r"\dagger", r"\top"), ("u", r"\mu", r"\cup", r"\bigcup", r"\sqcup"), ("n", r"\eta", r"\cap", r"\bigcap"),
    ("c", r"\subset"), ("b", r"\beta"), ("y", r"\gamma"), (r"\phi", r"\emptyset", r"\Phi"), (r"\pi", r"\prod", r"\Pi"), (r"\sum", r"\Sigma"),
    (r"\Lambda", r"\wedge", r"\bigwedge"), (r"\theta", r"\Theta", r"\ominus"), (r"\psi", r"\Psi"), ("<", r"\langle"), (">", r"\rangle"),
    (r"\bar", r"\overline"), (r"\perp", r"\bot"), (r"\setminus", r"\backslash", r"\smallsetminus"),
    ("[", r"\lfloor", r"\lceil"), ("]", r"\rfloor", r"\rceil"), (".", r"\cdot", r"\bullet"), (r"\nabla", r"\triangledown"),
    (r"\rightarrow", r"\shortrightarrow", r"\longrightarrow", r"\vec"), (r"\Delta", r"\triangle", r"\vartriangle"),
) for tok in group}
_NAMED_OP_RE = re.compile(r"\\(?:arc)?(?:sin|cos|tan|cot|sec|csc|log|ln|lg|exp|lim|max|min|sup|inf|det|dim|ker|gcd|arg|deg|Pr|hom)h?$")


# A label that is one symbol. Judged on the raw label, because folding turns `\prime` and `\|` into two tokens
_ONE_SYMBOL_RE = re.compile(r"\s*(?:\\not\s*)?(?:\\[A-Za-z]+|\\.|[^\s\\{}])\s*")


def _visible_key(latex: str) -> list[str]:
    """Comparator tokens with every notation difference folded that a pen cannot show (`logv` / `\\log v`, `\\mathcal{P}` / `P`)."""
    s = re.sub(r"\\pmod\s*\{([^{}]*)\}", r"(mod \1)", latex)
    s = re.sub(r"\\[bp]?mod(?![A-Za-z])", " mod ", s)
    s = re.sub(r"(?<!\\)\\(?:\s|$)", " ", s)  # a control space; at the end of a label the stripped string keeps a lone backslash
    for a, b in ((r"\parallel", "||"), (r"\|", "||"), ("<<", r"\ll "), (">>", r"\gg "), ("...", r"\ldots "), (r"\cdot\cdot\cdot", r"\ldots "),
                 ("^'", "'"), ("\u2019", "'"), (r"\%", "%"), (r"\#", "#"), (r"\textcircled{a}", "@")):
        s = s.replace(a, b)
    s = re.sub(r"\\binom\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\\begin{pmatrix}\1\\\\\2\\end{pmatrix}", s)
    s = re.sub(r"\\up(?=(?:alpha|beta|gamma|delta|epsilon|theta|lambda|mu|nu|pi|rho|sigma|tau|phi|chi|psi|omega)(?![a-z]))", r"\\", s)
    s = re.sub(r"\\Up(gamma|delta|theta|lambda|xi|pi|sigma|phi|psi|omega)(?![a-z])", lambda m: "\\" + m.group(1).capitalize(), s)
    out: list[str] = []
    for t in _normalize_for_vlm_compare(s):
        if t in _INVISIBLE_TOKENS or t.isspace():
            continue
        for ch in t[1:] if _NAMED_OP_RE.match(t) else "^l" if t == "'" else (t,):
            ch = _SAME_SHAPE.get(ch, ch)
            out.append(_SAME_SHAPE.get(ch.lower(), ch.lower()) if len(ch) == 1 else ch)
    while out and out[-1] in (".", ","):
        out.pop()
    return out


def human_drop_reason(v: dict[str, Any]) -> str:
    """Why a verdict disqualifies the sample ('' = keep): scribbles, strikeouts or severe clipping.

    A confident read of another formula is not a reason: rendered next to their labels, nearly all of those rows were labelled correctly and
    the VLM had misread `n` / `h`, `,` / `1`, a binomial or a power tower. See `confident_mismatch`.
    """
    leg = v.get("legibility")
    if bool(v.get("exact", False)):
        return "clipped" if bool(v.get("overlap_or_clipping", False)) and (leg or 5) <= 2 else ""
    if leg is None:
        return "unjudged"  # e.g. `{"latex": "", "legible": true}`: no score, no usable read
    if leg <= 2:
        return "illegible"
    if bool(v.get("overlap_or_clipping", False)):
        return "clipped"
    return "illegible" if leg <= 3 and not bool(v.get("vlm_legible", False)) else ""


def confident_mismatch(v: dict[str, Any], target_latex: str) -> bool:
    """A crisp read (legible, 4-5) that differs from the label in a way the ink can show. Recorded for inspection; it drops nothing.

    Labels of one symbol are exempt: without context `\\top` / `T` or `\\lfloor` / `L` cannot be told apart.
    """
    if bool(v.get("exact", False)) or not bool(v.get("vlm_legible", False)) or (v.get("legibility") or 0) < 4:
        return False
    want = _visible_key(target_latex)
    return len(want) > 1 and not _ONE_SYMBOL_RE.fullmatch(target_latex) and want != _visible_key(str(v.get("latex", "")))


def is_clean_human_sample(v: dict[str, Any]) -> bool:
    """Keep authentic human handwriting while filtering scribbles/strikeouts/severe clipping."""
    return not human_drop_reason(v)


def _iter_cache_batches(
    cache_dir: Path,
    selected_sources: Sequence[str],
    done_indices: set[int],
    tiles_per_call: int,
    max_samples: int = 0,
) -> Iterator[list[dict[str, Any]]]:
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    sources: list[str] = list(meta["sources"])
    tok = InkForgeTokenizer.load(cache_dir / "tokenizer.json")

    tr = cache_dir / "train"
    xy = np.load(tr / "points_xy.npy", mmap_mode="r")
    pen = np.load(tr / "points_pen.npy", mmap_mode="r")
    pt_off = np.load(tr / "pt_offsets.npy", mmap_mode="r")
    toks = np.load(tr / "tokens.npy", mmap_mode="r")
    tok_off = np.load(tr / "tok_offsets.npy", mmap_mode="r")
    src_ids = np.load(tr / "source_ids.npy", mmap_mode="r")
    w_ids = np.load(tr / "writer_ids.npy", mmap_mode="r")

    # Process in the exact priority order requested by `selected_sources`
    name_to_id = {name: i for i, name in enumerate(sources)}
    batch: list[dict[str, Any]] = []
    yielded = 0

    for src_name in selected_sources:
        if src_name not in name_to_id:
            print(f"[human-cache] Warning: source {src_name!r} not in {sources}; skipping.", flush=True)
            continue
        sid = name_to_id[src_name]
        idxs = np.flatnonzero(src_ids == sid)
        print(f"[human-cache] Source {src_name!r}: {len(idxs):,} train rows.", flush=True)
        for idx_np in idxs:
            idx = int(idx_np)
            if idx in done_indices:
                continue
            p0, p1 = int(pt_off[idx]), int(pt_off[idx + 1])
            t0, t1 = int(tok_off[idx]), int(tok_off[idx + 1])
            strokes = decode_strokes_from_cache(xy[p0:p1], pen[p0:p1])
            if not strokes:
                continue
            latex = tok.decode(toks[t0:t1].tolist())
            batch.append(
                {
                    "sample_idx": idx,
                    "source": src_name,
                    "writer_id": int(w_ids[idx]),
                    "n_points": int(p1 - p0),
                    "latex": latex,
                    "strokes": strokes,
                }
            )
            yielded += 1
            if len(batch) >= tiles_per_call:
                yield batch
                batch = []
            if max_samples > 0 and yielded >= max_samples:
                break
        if max_samples > 0 and yielded >= max_samples:
            break
    if batch:
        yield batch


def _audit_cache_batch(
    batch: list[dict[str, Any]],
    *,
    api_key: str,
    models: Sequence[str],
    reasoning_effort: str,
    rate_limiter: _RateLimiter,
) -> list[dict[str, Any]]:
    strokes_batch = [item["strokes"] for item in batch]
    targets = [item["latex"] for item in batch]
    png_bytes = render_blind_audit_grid(strokes_batch)
    verdicts, used_model = call_openrouter_audit_grid(
        png_bytes,
        targets,
        api_key,
        models=models,
        provider="meta",
        mode="blind",
        reasoning_effort=reasoning_effort,
        rate_limiter=rate_limiter,
    )
    out: list[dict[str, Any]] = []
    for i, item in enumerate(batch):
        v = verdicts.get(i + 1)
        drop_reason = "unjudged" if v is None or v.get("missing") else human_drop_reason(v)
        if drop_reason == "unjudged":
            continue  # not written, so the next resume retries it
        out.append(
            {
                "sample_idx": item["sample_idx"],
                "source": item["source"],
                "writer_id": item["writer_id"],
                "n_points": item["n_points"],
                "latex": item["latex"],
                "model": used_model,
                "exact": bool(v.get("exact", v.get("ok", False))),
                "vlm_legible": bool(v.get("vlm_legible", False)),
                "legibility": v.get("legibility"),
                "naturalness": v.get("naturalness"),
                "overlap_or_clipping": bool(v.get("overlap_or_clipping", False)),
                "baseline_drift": bool(v.get("baseline_drift", False)),
                "style": str(v.get("style", "")),
                "muse_latex": str(v.get("latex", "")),
                "reason": str(v.get("reason", "")),
                "keep_clean_human": not drop_reason,
                "drop_reason": drop_reason,
                "confident_mismatch": confident_mismatch(v, item["latex"]),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit & style-tag InkForge human training cache via Meta Muse Ember 1.1")
    parser.add_argument("--cache-dir", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_data_v3_spelled"))
    parser.add_argument("--sources", nargs="+", default=["crohme", "iamondo", "mathwriting"])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--tiles-per-call", type=int, default=6)
    parser.add_argument("--rpm", type=float, default=130.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit("Empty API key file.")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_indices: set[int] = set()
    if args.out_jsonl.is_file():
        with args.out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_indices.add(int(json.loads(line)["sample_idx"]))
                except Exception:
                    continue

    rate_limiter = _RateLimiter(rpm=args.rpm)
    batch_iter = _iter_cache_batches(
        args.cache_dir, args.sources, done_indices, args.tiles_per_call, max_samples=args.max_samples
    )

    counts = Counter()
    styles = Counter()
    calls = 0
    t0 = time.perf_counter()
    lock = threading.Lock()

    with args.out_jsonl.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            in_flight: set[Future[list[dict[str, Any]]]] = set()
            max_in_flight = max(2, args.workers * 2)
            for b in batch_iter:
                fut = pool.submit(
                    _audit_cache_batch,
                    b,
                    api_key=api_key,
                    models=DEFAULT_META_MODELS,
                    reasoning_effort=args.reasoning_effort,
                    rate_limiter=rate_limiter,
                )
                in_flight.add(fut)
                if len(in_flight) >= max_in_flight:
                    done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for df in done_futs:
                        try:
                            recs = df.result()
                        except Exception as e:
                            print(f"[human-cache] WARNING batch failed (will retry on resume): {e}", flush=True)
                            continue
                        with lock:
                            for r in recs:
                                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                                counts["total"] += 1
                                counts["keep"] += int(r["keep_clean_human"])
                                counts["exact"] += int(r["exact"])
                                styles[r["style"] or "unknown"] += 1
                            fout.flush()
                            calls += 1
                            if counts["total"] % 60 < args.tiles_per_call:
                                mins = max(1e-6, (time.perf_counter() - t0) / 60.0)
                                print(
                                    f"[human-cache] {counts['total']:,} done | "
                                    f"keep={100*counts['keep']/max(1,counts['total']):.1f}% | "
                                    f"exact={100*counts['exact']/max(1,counts['total']):.1f}% | "
                                    f"{counts['total']/mins:.0f} eq/min ({calls/mins:.1f} RPM) | "
                                    f"styles={dict(styles)}",
                                    flush=True,
                                )
            while in_flight:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for df in done_futs:
                    try:
                        recs = df.result()
                    except Exception as e:
                        print(f"[human-cache] WARNING batch failed (will retry on resume): {e}", flush=True)
                        continue
                    with lock:
                        for r in recs:
                            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                            counts["total"] += 1
                            counts["keep"] += int(r["keep_clean_human"])
                            counts["exact"] += int(r["exact"])
                            styles[r["style"] or "unknown"] += 1
                        fout.flush()
                        calls += 1

    mins = max(1e-6, (time.perf_counter() - t0) / 60.0)
    print(
        f"[human-cache] DONE {counts['total']:,} rows in {mins:.1f}m | "
        f"keep={100*counts['keep']/max(1,counts['total']):.1f}% | "
        f"exact={100*counts['exact']/max(1,counts['total']):.1f}% | styles={dict(styles)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
