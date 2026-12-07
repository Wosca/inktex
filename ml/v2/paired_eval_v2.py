r"""Paired, per-row comparison of ``v2.eval_v2`` prediction files (CPU only, no model needed).

Every input is a full ``eval_v2 --output`` JSON (``datasets.<name>.predictions``). Rows are paired by
``id`` within a dataset; the paired row must carry the same reference ``target``. Correctness reuses
``eval_v2.score_predictions`` semantics exactly: ``tokenize_latex(_safe_std_v2(pred)) ==
tokenize_latex(_safe_std_v2(target))``; token edit distance uses the same tokens.

Slices (non-exclusive; every row is in ``all``):
  - ``long40``: >= 40 reference tokens, the same tokens and threshold as eval_v2's ``long_40``.
  - ``greek``: the standardized reference contains a Greek command from ``inkforge.real_eval._GREEK``.
  - ``text``: the RAW reference has a text wrapper (``\text \textrm \textbf \textit \mbox \mathrm``)
    holding >= 2 letters. Detected on the raw label because ``standardize_latex_v2`` deletes these
    wrappers (``\text{if } x`` -> ``ifx``), so the std-v2 score never checks the wrapper itself.
  - ``single_symbol``: exactly one standardized reference token other than braces (real_eval's rule).
  - ``seen`` / ``unseen``: with ``--seen-index``, whether the standardized reference is a standardized
    training label of the arms (see ``build_seen_index``). ``synth_only_seen`` marks references found only
    in the synthetic split (seen by the synth arm but not by the human-only control).

For every slice and every run: n, exact, token CER and unterminated rate. Against ``--baseline``:
wins (baseline wrong, run right), losses, both right, both wrong, an exact two-sided McNemar p-value on
the discordant pairs and the summed token edit-distance change. ``pooled`` sums all compared datasets.

Settings (``mode``, ``decode``, ``beam_size``, ``r2l_alpha``, ``length_penalty``, ``split``) must match
across runs unless ``--allow-setting-diff`` (decode screens deliberately vary them).

Seen-index audit, relative to ``eval_v2 --seen-check``:
  - eval_v2 looks for ``<shards-dir>/<split>`` directories, so on a manifest root whose human splits live
    elsewhere (the Stage C root) it finds nothing and raises; and it never reads ``train_synth``.
    ``build_seen_index`` resolves shards through ``manifest_v2.json`` (``resolve_v2_shards``).
  - eval_v2 counts every source in the tar, including ``mathwriting_synthetic`` and ``unimer_printed``,
    which the Stage C configs exclude through ``allowed_sources``. Pass ``--allowed-sources`` (or
    ``--train-config``) to count only labels the arms could draw. Rows dropped at load time for an
    unknown token or overflow are still counted as seen (conservative: seen can only be over-stated).
  - Stored ``normalized_latex`` is re-standardized with ``_safe_std_v2`` so both sides of the membership
    test go through the identical function; non-idempotent labels are counted in the index metadata.

Usage:
  python -m v2.paired_eval_v2 --run human=a.json --run synth20=b.json --run soup=c.json --baseline human \
      --seen-index seen.json --output paired.json
  python -m v2.paired_eval_v2 --build-seen-index seen.json --shards <root> --train-config <yaml> \
      --splits train_online train_offline --synth-splits train_synth
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import tarfile
from typing import Any, Iterable, Mapping, Sequence

from tokenizer.latex_tokenizer import tokenize_latex
from training.metrics import edit_distance

from .eval_v2 import _safe_std_v2
from .shards_v2 import resolve_v2_shards

try:   # reuse the family vocabulary of the real-reference evaluator
    from inkforge.real_eval import _GREEK as GREEK_COMMANDS
except Exception:   # pragma: no cover - keeps the comparator usable without inkforge deps
    GREEK_COMMANDS = frozenset(r"""\alpha \beta \gamma \delta \epsilon \varepsilon \zeta \eta \theta \vartheta
\iota \kappa \lambda \mu \nu \xi \pi \varpi \rho \varrho \sigma \varsigma \tau \upsilon \phi \varphi \chi \psi
\omega \Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Upsilon \Phi \Psi \Omega""".split())

SETTING_KEYS = ("mode", "decode", "beam_size", "r2l_alpha", "length_penalty", "split")
SLICE_ORDER = ("all", "seen", "unseen", "synth_only_seen", "long40", "greek", "text", "single_symbol")
_TEXT_WRAPPER = re.compile(r"\\(?:text|textrm|textbf|textit|mbox|mathrm)\s*\{([^{}]*)\}")


# --------------------------------------------------------------------------- row features


def has_text_word(raw: str) -> bool:
    return any(sum(ch.isalpha() for ch in m.group(1)) >= 2 for m in _TEXT_WRAPPER.finditer(raw))


def row_features(target: str, seen: Mapping[str, Any] | None = None) -> dict[str, Any]:
    t_std = _safe_std_v2(target)
    toks = tokenize_latex(t_std)
    feats: dict[str, Any] = {
        "t_std": t_std,
        "t_toks": toks,
        "long40": len(toks) >= 40,
        "greek": any(t in GREEK_COMMANDS for t in toks),
        "text": has_text_word(target),
        "single_symbol": len([t for t in toks if t not in ("{", "}")]) == 1,
    }
    if seen is not None:
        in_h = t_std in seen["human"]
        in_s = t_std in seen["synth"]
        feats["seen"] = in_h or in_s
        feats["unseen"] = not feats["seen"]
        feats["synth_only_seen"] = in_s and not in_h
    return feats


def score_row(pred: str, t_toks: Sequence[str]) -> tuple[bool, int]:
    p_toks = tokenize_latex(_safe_std_v2(pred))
    return p_toks == list(t_toks), edit_distance(p_toks, list(t_toks))


# --------------------------------------------------------------------------- seen index


def _iter_shard_meta(tar_path: Path) -> Iterable[dict[str, Any]]:
    with tarfile.open(tar_path, "r|") as tf:   # streaming: no member table, one pass
        for member in tf:
            if not member.name.endswith(".json"):
                continue
            f = tf.extractfile(member)
            if f is not None:
                yield json.loads(f.read().decode("utf-8"))


def collect_labels(
    shards_root: Path, splits: Sequence[str], allowed_sources: Iterable[str] | None
) -> tuple[set[str], dict[str, Any]]:
    allowed = frozenset(allowed_sources) if allowed_sources else None
    labels: set[str] = set()
    stats: dict[str, Any] = {"rows": 0, "kept": 0, "excluded_by_source": defaultdict(int), "non_idempotent": 0}
    for split in splits:
        for tar_path in resolve_v2_shards(shards_root, split):
            for meta in _iter_shard_meta(tar_path):
                stats["rows"] += 1
                if allowed is not None and meta.get("source") not in allowed:
                    stats["excluded_by_source"][str(meta.get("source"))] += 1
                    continue
                lbl = meta.get("normalized_latex")
                if not lbl:
                    continue
                std = _safe_std_v2(lbl)
                if std != lbl:
                    stats["non_idempotent"] += 1
                labels.add(std)
                stats["kept"] += 1
    stats["excluded_by_source"] = dict(stats["excluded_by_source"])
    stats["unique"] = len(labels)
    return labels, stats


def allowed_sources_from_config(path: Path) -> list[str]:
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    srcs = (cfg.get("train") or {}).get("allowed_sources")
    if not srcs:
        raise ValueError(f"{path} has no train.allowed_sources")
    return list(srcs)


def build_seen_index(
    shards_root: Path, splits: Sequence[str], synth_splits: Sequence[str], allowed_sources: Sequence[str] | None
) -> dict[str, Any]:
    human, h_stats = collect_labels(shards_root, splits, allowed_sources)
    synth, s_stats = collect_labels(shards_root, synth_splits, allowed_sources) if synth_splits else (set(), {})
    return {
        "shards_root": str(shards_root),
        "splits": list(splits),
        "synth_splits": list(synth_splits),
        "allowed_sources": list(allowed_sources) if allowed_sources else None,
        "stats": {"human": h_stats, "synth": s_stats},
        "human": sorted(human),
        "synth": sorted(synth),
    }


def load_seen_index(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["human"] = set(data["human"])
    data["synth"] = set(data["synth"])
    return data


# --------------------------------------------------------------------------- stats


def mcnemar_exact_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, float(Fraction(2 * tail, 2 ** n)))   # exact; plain float division overflows past n~1000


# --------------------------------------------------------------------------- comparison


def load_run(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "datasets" not in data:
        raise ValueError(f"{path}: not an eval_v2 output (no datasets)")
    for name, ds in data["datasets"].items():
        if "predictions" not in ds:
            raise ValueError(f"{path}: dataset {name} has no predictions (summary file given?)")
    return data


def check_settings(runs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    diffs = []
    names = list(runs)
    for key in SETTING_KEYS:
        vals = {n: runs[n].get(key) for n in names}
        if len({json.dumps(v) for v in vals.values()}) > 1:
            diffs.append(f"{key}: {vals}")
    return diffs


def _new_cell() -> dict[str, Any]:
    return {"n": 0, "exact": 0, "edits": 0, "ref_len": 0, "unterminated": 0}


def _new_pair() -> dict[str, Any]:
    return {"wins": 0, "losses": 0, "both_right": 0, "both_wrong": 0, "edit_delta": 0}


def compare_runs(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    baseline: str,
    datasets: Sequence[str] | None = None,
    seen: Mapping[str, Any] | None = None,
    allow_setting_diff: bool = False,
    max_examples: int = 25,
) -> dict[str, Any]:
    names = list(runs)
    if baseline not in runs:
        raise ValueError(f"baseline {baseline!r} not among runs {names}")
    diffs = check_settings(runs)
    if diffs and not allow_setting_diff:
        raise ValueError("decode settings differ across runs: " + "; ".join(diffs))

    common = set.intersection(*(set(r["datasets"]) for r in runs.values()))
    ds_names = [d for d in (datasets or sorted(common))]
    missing = [d for d in ds_names if d not in common]
    if missing:
        raise ValueError(f"datasets {missing} not present in every run (common: {sorted(common)})")

    slices = [s for s in SLICE_ORDER if seen is not None or s not in ("seen", "unseen", "synth_only_seen")]
    per: dict[str, Any] = {}
    pooled_runs = {s: {n: _new_cell() for n in names} for s in slices}
    pooled_pairs = {s: {n: _new_pair() for n in names if n != baseline} for s in slices}
    discordant: dict[str, list[dict[str, Any]]] = {n: [] for n in names if n != baseline}

    for ds in ds_names:
        by_run = {}
        for n in names:
            rows = runs[n]["datasets"][ds]["predictions"]
            idx = {}
            for r in rows:
                if r["id"] in idx:
                    raise ValueError(f"{n}/{ds}: duplicate id {r['id']!r}")
                idx[r["id"]] = r
            by_run[n] = idx
        ids = list(by_run[baseline])
        id_set = set(ids)
        for n in names:
            if set(by_run[n]) != id_set:
                raise ValueError(
                    f"{ds}: {n} has {len(by_run[n])} ids vs {len(id_set)} for {baseline} "
                    f"(sym diff {len(set(by_run[n]) ^ id_set)}); runs must cover identical rows (same --limit)"
                )
        cells = {s: {n: _new_cell() for n in names} for s in slices}
        pairs = {s: {n: _new_pair() for n in names if n != baseline} for s in slices}
        for rid in ids:
            target = by_run[baseline][rid]["target"]
            for n in names:
                if by_run[n][rid]["target"] != target:
                    raise ValueError(f"{ds}/{rid}: target differs between {baseline} and {n}")
            f = row_features(target, seen)
            in_slices = [s for s in slices if s == "all" or f.get(s)]
            res = {}
            for n in names:
                r = by_run[n][rid]
                ok, ed = score_row(str(r["prediction"]), f["t_toks"])
                res[n] = (ok, ed, not bool(r.get("terminated", True)))
            for s in in_slices:
                for n in names:
                    ok, ed, unterm = res[n]
                    for c in (cells[s][n], pooled_runs[s][n]):
                        c["n"] += 1
                        c["exact"] += ok
                        c["edits"] += ed
                        c["ref_len"] += max(len(f["t_toks"]), 1)
                        c["unterminated"] += unterm
                b_ok, b_ed, _ = res[baseline]
                for n in pairs[s]:
                    ok, ed, _ = res[n]
                    key = ("both_right" if ok else "losses") if b_ok else ("wins" if ok else "both_wrong")
                    for p in (pairs[s][n], pooled_pairs[s][n]):
                        p[key] += 1
                        p["edit_delta"] += ed - b_ed
            for n in discordant:
                if res[n][0] != res[baseline][0] and sum(e["dataset"] == ds for e in discordant[n]) < max_examples:
                    discordant[n].append({
                        "dataset": ds, "id": rid, "target": target,
                        "outcome": "win" if res[n][0] else "loss",
                        baseline: by_run[baseline][rid]["prediction"], n: by_run[n][rid]["prediction"],
                        "slices": [s for s in in_slices if s != "all"],
                    })
        per[ds] = _finalize(cells, pairs)

    return {
        "baseline": baseline,
        "runs": {n: {k: runs[n].get(k) for k in ("checkpoint", "checkpoint_sha256", "checkpoint_step", *SETTING_KEYS)} for n in names},
        "setting_diffs": diffs,
        "datasets": ds_names,
        "seen_index": None if seen is None else {k: seen.get(k) for k in ("shards_root", "splits", "synth_splits", "allowed_sources", "stats")},
        "per_dataset": per,
        "pooled": _finalize(pooled_runs, pooled_pairs),
        "discordant_examples": discordant,
    }


def _finalize(cells: Mapping[str, Any], pairs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s, by_run in cells.items():
        runs_out = {}
        for n, c in by_run.items():
            runs_out[n] = {
                "n": c["n"],
                "exact": c["exact"],
                "exact_rate": c["exact"] / c["n"] if c["n"] else None,
                "token_cer": c["edits"] / c["ref_len"] if c["ref_len"] else None,
                "unterminated_rate": c["unterminated"] / c["n"] if c["n"] else None,
            }
        pairs_out = {}
        for n, p in pairs[s].items():
            pairs_out[n] = {**p, "net": p["wins"] - p["losses"], "mcnemar_p": mcnemar_exact_p(p["wins"], p["losses"])}
        out[s] = {"runs": runs_out, "vs_baseline": pairs_out}
    return out


# --------------------------------------------------------------------------- report


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.2f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    base = report["baseline"]
    names = list(report["runs"])
    lines = [f"# Paired eval_v2 comparison (baseline `{base}`)", ""]
    for n, meta in report["runs"].items():
        lines.append(f"- `{n}`: {meta.get('checkpoint')} step={meta.get('checkpoint_step')} "
                     f"mode={meta.get('mode')} decode={meta.get('decode')} K={meta.get('beam_size')} "
                     f"r2l={meta.get('r2l_alpha')} lp={meta.get('length_penalty')} split={meta.get('split')}")
    if report["setting_diffs"]:
        lines.append(f"- setting differences (allowed): {report['setting_diffs']}")
    lines.append("")
    header = "| dataset | slice | n | " + " | ".join(f"{n} exact%" for n in names) + " | " + " | ".join(
        f"{n} W/L (p)" for n in names if n != base) + " |"
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    blocks = [(ds, report["per_dataset"][ds]) for ds in report["datasets"]] + [("POOLED", report["pooled"])]
    for ds, block in blocks:
        for s, cell in block.items():
            n_rows = cell["runs"][base]["n"]
            if n_rows == 0:
                continue
            ex = " | ".join(_pct(cell["runs"][n]["exact_rate"]) for n in names)
            wl = " | ".join(
                f"{p['wins']}/{p['losses']} ({p['mcnemar_p']:.3g})" for n, p in cell["vs_baseline"].items())
            lines.append(f"| {ds} | {s} | {n_rows} | {ex} | {wl} |")
    lines.append("")
    lines.append("W/L: rows the run gets right and the baseline wrong / the reverse; p: exact two-sided McNemar.")
    return "\n".join(lines) + "\n"


def _parse_named(values: Sequence[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for v in values:
        if "=" not in v:
            raise SystemExit(f"--run expects name=path, got {v!r}")
        k, p = v.split("=", 1)
        if k in out:
            raise SystemExit(f"duplicate run name {k!r}")
        out[k.strip()] = Path(p.strip())
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paired per-row comparison of eval_v2 prediction files")
    ap.add_argument("--run", action="append", default=[], help="name=eval_v2_output.json (repeat)")
    ap.add_argument("--baseline", default=None, help="run name to pair against (default: first --run)")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--seen-index", type=Path, default=None)
    ap.add_argument("--allow-setting-diff", action="store_true")
    ap.add_argument("--output", type=Path, default=None, help="JSON report; a .md table is written beside it")
    ap.add_argument("--build-seen-index", type=Path, default=None, help="write a seen index here and exit")
    ap.add_argument("--shards", type=Path, default=None)
    ap.add_argument("--splits", nargs="+", default=["train_online", "train_offline"])
    ap.add_argument("--synth-splits", nargs="*", default=[])
    ap.add_argument("--allowed-sources", nargs="+", default=None)
    ap.add_argument("--train-config", type=Path, default=None, help="take allowed_sources from this YAML")
    args = ap.parse_args(argv)

    if args.build_seen_index is not None:
        if args.shards is None:
            raise SystemExit("--build-seen-index needs --shards")
        allowed = args.allowed_sources
        if args.train_config is not None:
            if allowed:
                raise SystemExit("give --allowed-sources or --train-config, not both")
            allowed = allowed_sources_from_config(args.train_config)
        idx = build_seen_index(args.shards, args.splits, args.synth_splits, allowed)
        args.build_seen_index.parent.mkdir(parents=True, exist_ok=True)
        args.build_seen_index.write_text(json.dumps(idx), encoding="utf-8")
        print(json.dumps({k: idx[k] for k in ("shards_root", "splits", "synth_splits", "allowed_sources", "stats")}, indent=2))
        return

    named = _parse_named(args.run)
    if len(named) < 2:
        raise SystemExit("need at least two --run")
    runs = {n: load_run(p) for n, p in named.items()}
    seen = load_seen_index(args.seen_index) if args.seen_index else None
    report = compare_runs(
        runs, baseline=args.baseline or next(iter(named)), datasets=args.datasets, seen=seen,
        allow_setting_diff=args.allow_setting_diff,
    )
    report["inputs"] = {n: str(p) for n, p in named.items()}
    md = render_markdown(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        args.output.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
