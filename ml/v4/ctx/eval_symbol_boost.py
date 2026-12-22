"""No-training baseline for page context: prefer beams whose letters already appear elsewhere on the page.

score(k) = beam_score(k) + lam * mean over the candidate's letters of log((c + a * u) / (n + a))

c = soft count of the letter in the context lines (beam posteriors, never ground truth), n = total count,
u = 1/|letters|. `lam`, `a` and the posterior temperature are fitted on other topics (5-fold by topic).

Contexts: `prev` (lines above: live writing), `all` (every other line), `prev_gold` (perfect context, upper bound),
`shuffled` (lines from a different page: control that must show no gain).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from tokenizer.latex_tokenizer import tokenize_latex  # noqa: E402

GREEK = {"\\" + g for g in (
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho varrho sigma "
    "tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega ell").split()}
N_LETTERS = 52 + len(GREEK)
GRID = list(itertools.product((0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5), (0.5, 2.0, 8.0), (0.15, 0.4)))


def letters(latex: str) -> list[str]:
    return [t for t in tokenize_latex(latex) if (len(t) == 1 and t.isascii() and t.isalpha()) or t in GREEK]


def fold_of(topic: str, k: int = 5) -> int:
    key = " ".join(topic.lower().split())
    return int.from_bytes(hashlib.blake2b(b"fold" + key.encode(), digest_size=8).digest(), "little") % k


def soft_counts(line: dict, temp: float) -> Counter:
    s = np.asarray(line["scores"])
    p = np.exp((s - s.max()) / temp)
    p /= p.sum()
    out: Counter = Counter()
    for ls, w in zip(line["_beam_letters"], p):
        for t in ls:
            out[t] += float(w)
    return out


def pick(line: dict, ctx: Counter, lam: float, a: float) -> int:
    n = sum(ctx.values())
    if lam == 0 or n == 0:
        return 0
    best, best_s = 0, -1e9
    for k, (s, ls) in enumerate(zip(line["scores"], line["_beam_letters"])):
        bonus = sum(math.log((ctx[t] + a / N_LETTERS) / (n + a)) for t in ls) / len(ls) if ls else 0.0
        # Candidates with no letters get the neutral average so digits are not rewarded for having none.
        s = s + lam * (bonus if ls else -math.log(N_LETTERS))
        if s > best_s + 1e-9:
            best, best_s = k, s
    return best


def contexts(pages: list[dict], mode: str, temp: float) -> list[list[Counter]]:
    soft = [[soft_counts(ln, temp) for ln in p["lines"]] for p in pages]
    out = []
    for pi, p in enumerate(pages):
        src = soft[(pi + 1) % len(pages)] if mode == "shuffled" else soft[pi]
        if mode == "prev_gold":
            src = [Counter(letters(ln["target"])) for ln in p["lines"]]
        rows = []
        for i in range(len(p["lines"])):
            use = src if mode == "shuffled" else (src[:i] + src[i + 1:] if mode == "all" else src[:i])
            rows.append(sum(use, Counter()))
        out.append(rows)
    return out


def bootstrap_ci(deltas: list[np.ndarray], n_boot: int = 2000) -> tuple[float, float]:
    """95% CI on the pp gain, resampling whole pages."""
    rng = np.random.default_rng(0)
    d, n = np.array([x.sum() for x in deltas]), np.array([len(x) for x in deltas])
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    g = 100 * d[idx].sum(1) / n[idx].sum(1)
    return round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--beams", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pages = [json.loads(x) for x in args.beams.open(encoding="utf-8")]
    pages = list({p["page_id"]: p for p in reversed(pages)}.values())[::-1]  # keep the first copy of a repeated page
    pages = [p for p in pages if p["lines"]]
    for p in pages:
        for ln in p["lines"]:
            ln["_beam_letters"] = [letters(b) for b in ln["beams"]]
            ln["_ok"] = [b == ln["target"] for b in ln["beams"]]
    folds = np.array([fold_of(p["topic"]) for p in pages])
    lines = [ln for p in pages for ln in p["lines"]]
    n = len(lines)
    report = {
        "pages": len(pages), "lines": n,
        "top1": round(100 * sum(ln["_ok"][0] for ln in lines) / n, 2),
        "oracle5": round(100 * sum(any(ln["_ok"]) for ln in lines) / n, 2),
        "seen_in_inktex_training": round(100 * sum(ln["seen"] for ln in lines) / n, 2),
        "modes": {},
    }
    for mode in ("prev", "all", "prev_gold", "shuffled"):
        ctx = {t: contexts(pages, mode, t) for t in {g[2] for g in GRID}}
        # delta[g][page] = per-line change in correctness for that setting
        delta = [[np.array([int(ln["_ok"][pick(ln, c, lam, a)]) - int(ln["_ok"][0]) for ln, c in zip(p["lines"], cs)])
                  for p, cs in zip(pages, ctx[t])] for lam, a, t in GRID]
        page_net = np.array([[d.sum() for d in row] for row in delta])
        chosen, held = {}, [None] * len(pages)
        for f in range(5):
            g = int(np.argmax(page_net[:, folds != f].sum(1)))  # ties go to the smaller lam
            chosen[f] = GRID[g]
            for i in np.flatnonzero(folds == f):
                held[i] = delta[g][i]
        flat = np.concatenate(held)
        report["modes"][mode] = {
            "exact": round(report["top1"] + 100 * flat.sum() / n, 2), "delta_pp": round(100 * flat.sum() / n, 2),
            "ci95_pp": bootstrap_ci(held), "wins": int((flat > 0).sum()), "steals": int((flat < 0).sum()),
            "fold_settings_lam_a_temp": chosen,
        }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
