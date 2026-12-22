"""Phase 1 Data Preparation: Leak-free, pre-tokenized Generative Math Prior & Listwise Beam Reranker corpora.

Builds compact memory-mappable uint16 token arrays on disk (`E:\\math-recogniser-training\\inktex_v4\\phase1_lm\\data`)
using InkTeX v3's exact 443-token `LatexTokenizerV3` and `safe_standardize_v3`, strictly deny-listing EVERY target
from `val_crohme`, `val_mw`, `CROHME2019_test`, `CROHME2023_test`, `mathwriting` test, and `native`.

Outputs:
  1. `lm_train_tokens.npy` + `lm_train_offsets.npy` + `lm_train_weights.npy` (and `lm_dev_*`):
     Unique clean `std_v3` math formulas from:
       - `targeted_stem_prompts_75k.jsonl`
       - `mega_core_150k.jsonl` + `mega_expansion_100k.jsonl`
       - `stem_1m_prompts.jsonl` + `aligned_multiline_50k.jsonl`
       - `worked_derivations_150k.jsonl` (clean rows only: `dropped_steps == False`, no prompt leaks)
       - `v3-shards/train_online_human` (minus the 555 two-model-consensus quarantined rows; upsampled for domain parity)
  2. `rerank_train_*.npy` / `rerank_dev_*.npy`:
     Seed-disjoint 98/2 split of hygiene-cleaned Top-5 candidate bundles from `perpetual_beam_reranker_v2`
     (capped per seed, shuffled ranks, `needs_repair == False`) + `confusion_reranker_v2` hard-negative bundles.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tarfile
import time
from typing import Any, Iterator

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.tokenizer_v3 import MAX_BODY_TOKENS_V3, LatexTokenizerV3, safe_standardize_v3  # noqa: E402

LEAK_RE = re.compile(
    r"\\text\s*\{\s*(?:no|none|wrong|incorrect|error|invalid|missing|unknown|illegible|unreadable)\b"
    r"|(?:TODO|FIXME|NOTE:|ERROR:)",
    re.IGNORECASE,
)

DEFAULT_BANK_ROOT = Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data")
DEFAULT_V3_SHARDS = Path(r"E:\math-recogniser-training\v3-shards")
DEFAULT_EVAL_JSON = Path(r"E:\math-recogniser-training\inktex_v3\eval\soup_top3_rerank_b5c_union.json")
DEFAULT_TARGETED_75K = Path(r"E:\math-recogniser-training\inkforge_prompt_bank_v4\targeted_stem_prompts_75k.jsonl")
DEFAULT_TRIAGE_JSONL = Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\human_triage\triage_mined_2108.jsonl")
DEFAULT_OUT_DIR = Path(r"E:\math-recogniser-training\inktex_v4\phase1_lm\data")


def compact_key(s: str) -> str:
    return "".join(s.split())


def is_dev_seed(key: str, mod: int = 50) -> bool:
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(h, "little") % mod) == 0


DENYLIST_VAL_SPLITS = ("val_crohme", "val_mw")


def missing_denylist_sources(v3_shards: Path, eval_json: Path) -> list[str]:
    """Deny-list sources that are absent: the eval JSON and every locked val split (a dir holding `*.tar` shards)."""
    missing = [] if eval_json.is_file() else [str(eval_json)]
    for split in DENYLIST_VAL_SPLITS:
        split_dir = v3_shards / split
        if not split_dir.is_dir() or not any(split_dir.glob("*.tar")):
            missing.append(str(split_dir / "*.tar"))
    return missing


def build_eval_denylist(v3_shards: Path, eval_json: Path, *, allow_missing: bool = False) -> set[str]:
    """Every eval target (standardized + whitespace-compacted). A missing or empty source would silently leak its
    targets into training, so it raises unless `allow_missing=True`."""
    missing = missing_denylist_sources(v3_shards, eval_json)
    if missing and not allow_missing:
        raise FileNotFoundError("Eval deny-list sources missing (targets would leak into training): " + ", ".join(missing))
    deny: set[str] = set()
    empty: list[str] = []
    # 1. All official test + native targets from saved v3 eval JSON
    if eval_json.is_file():
        n0 = len(deny)
        data = json.loads(eval_json.read_text(encoding="utf-8"))
        for ds_val in data.get("datasets", {}).values():
            for row in ds_val.get("predictions", []):
                s = safe_standardize_v3(str(row.get("target", "")))
                if s:
                    deny.add(s)
                    deny.add(compact_key(s))
        if len(deny) == n0:
            empty.append(str(eval_json))
    # 2. All locked val_crohme & val_mw targets from v3-shards
    for split in DENYLIST_VAL_SPLITS:
        split_dir = v3_shards / split
        if not split_dir.is_dir():
            continue
        n0 = len(deny)
        tars = sorted(split_dir.glob("*.tar"))
        for tar_path in tars:
            with tarfile.open(tar_path, "r") as tf:
                for m in tf:
                    if not m.name.endswith(".json"):
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    meta = json.loads(f.read().decode("utf-8"))
                    for k in ("normalized_latex", "latex"):
                        val = meta.get(k)
                        if val:
                            s = safe_standardize_v3(str(val))
                            if s:
                                deny.add(s)
                                deny.add(compact_key(s))
        if tars and len(deny) == n0:
            empty.append(str(split_dir))
    if empty and not allow_missing:
        raise FileNotFoundError("Eval deny-list sources parsed but yielded zero targets (wrong file or schema?): " + ", ".join(empty))
    return deny


# Human formulas the prompt cleaner under-produces in the synthetic banks (arrows, limits, a leading minus).
RARE_HUMAN_RE = re.compile(
    r"\\(?:to|rightarrow|longrightarrow|Rightarrow|Longrightarrow|leftarrow|longleftarrow|Leftarrow|leftrightarrow|"
    r"Leftrightarrow|mapsto|implies|iff|uparrow|downarrow|lim)(?![A-Za-z])|^\s*-"
)


def load_quarantined_human_ids(triage_jsonl: Path) -> set[str]:
    q: set[str] = set()
    if not triage_jsonl.is_file():
        return q
    with triage_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("triage", {}).get("category") == "quarantine_likely_mislabeled":
                q.add(str(r.get("id", "")))
    return q


def encode_clean_body(tok: LatexTokenizerV3, latex: str, deny: set[str]) -> tuple[str, list[int]] | None:
    if not latex or LEAK_RE.search(latex):
        return None
    std = safe_standardize_v3(latex)
    if not std or std in deny or compact_key(std) in deny:
        return None
    ids = tok.encode_body(std)
    if not ids or len(ids) > MAX_BODY_TOKENS_V3:
        return None
    if tok.unk_id in ids:
        return None
    return std, ids


def _save_ragged_u16(out_dir: Path, prefix: str, seqs: list[list[int]], weights: list[float] | None = None) -> None:
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    total = 0
    for i, s in enumerate(seqs):
        total += len(s)
        offsets[i + 1] = total
    flat = np.empty(total, dtype=np.uint16)
    pos = 0
    for s in seqs:
        n = len(s)
        flat[pos : pos + n] = s
        pos += n
    np.save(out_dir / f"{prefix}_tokens.npy", flat)
    np.save(out_dir / f"{prefix}_offsets.npy", offsets)
    if weights is not None:
        np.save(out_dir / f"{prefix}_weights.npy", np.asarray(weights, dtype=np.float32))


def build_generative_corpus(
    tok: LatexTokenizerV3,
    deny: set[str],
    bank_root: Path,
    targeted_75k: Path,
    v3_shards: Path,
    triage_jsonl: Path,
    out_dir: Path,
    *,
    smoke: bool = False,
    rare_human_boost: float = 1.0,
) -> dict[str, Any]:
    """`rare_human_boost` multiplies the weight of human formulas matching `RARE_HUMAN_RE` (1.0 = off, the default):
    the remedy for the prompt-cleaner gap if a Stage 1A rerun needs more arrow/limit/leading-minus mass."""
    stats = Counter()
    seen_std: dict[str, tuple[list[int], float]] = {}

    def _add(latex: str, src: str, weight: float, boost: float = 1.0) -> None:
        res = encode_clean_body(tok, latex, deny)
        if res is None:
            stats[f"{src}:dropped"] += 1
            return
        std, ids = res
        if boost != 1.0 and RARE_HUMAN_RE.search(std):
            weight *= boost
            stats[f"{src}:rare_boosted"] += 1
        prev = seen_std.get(std)
        if prev is None:
            seen_std[std] = (ids, weight)
            stats[f"{src}:added"] += 1
        elif weight > prev[1]:
            seen_std[std] = (ids, weight)
            stats[f"{src}:reweighted"] += 1
        else:
            stats[f"{src}:dup"] += 1

    # 1. Clean train_online_human labels (highest domain parity weight = 2.0, minus 555 quarantined)
    quarantined = load_quarantined_human_ids(triage_jsonl)
    human_dir = v3_shards / "train_online_human"
    if human_dir.is_dir():
        tars = sorted(human_dir.glob("*.tar"))
        if smoke:
            tars = tars[:2]
        for tar_path in tars:
            with tarfile.open(tar_path, "r") as tf:
                for m in tf:
                    if not m.name.endswith(".json"):
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    meta = json.loads(f.read().decode("utf-8"))
                    if str(meta.get("id", "")) in quarantined:
                        stats["human:quarantined"] += 1
                        continue
                    w = 2.5 if meta.get("source") == "crohme_train" else (1.8 if meta.get("source") == "mathwriting_train" else 0.5)
                    _add(str(meta.get("normalized_latex") or meta.get("latex") or ""), "human", w, rare_human_boost)

    # 2. Banked STEM prompt banks (weight = 1.0)
    prompt_files = [
        ("targeted_75k", targeted_75k, 1.2),
        ("mega_core_150k", bank_root / "mega_prompt_bank/mega_core_150k.jsonl", 1.0),
        ("mega_exp_100k", bank_root / "mega_prompt_bank/mega_expansion_100k.jsonl", 1.1),
        ("aligned_50k", bank_root / "mega_stem_1m/aligned_multiline_50k.jsonl", 1.0),
        ("stem_1m", bank_root / "mega_stem_1m/stem_1m_prompts.jsonl", 0.9),
    ]
    for name, path, weight in prompt_files:
        if not path.is_file():
            continue
        limit = 5000 if smoke else 0
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if limit and idx >= limit:
                    break
                r = json.loads(line)
                _add(str(r.get("std_v3") or r.get("latex") or ""), name, weight)

    # 3. Clean worked derivations (individual steps + final answer)
    deriv_path = bank_root / "worked_derivations/worked_derivations_150k.jsonl"
    if deriv_path.is_file():
        limit = 2000 if smoke else 0
        with deriv_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if limit and idx >= limit:
                    break
                r = json.loads(line)
                if r.get("dropped_steps") is True:
                    stats["deriv:dropped_steps"] += 1
                    continue
                steps = r.get("steps") or []
                for st in steps:
                    _add(str(st), "deriv_step", 0.8)
                if r.get("final_answer"):
                    _add(str(r["final_answer"]), "deriv_ans", 0.8)

    train_seqs: list[list[int]] = []
    train_w: list[float] = []
    dev_seqs: list[list[int]] = []
    dev_w: list[float] = []

    for std, (ids, w) in seen_std.items():
        if is_dev_seed(compact_key(std), mod=50):
            dev_seqs.append(ids)
            dev_w.append(w)
        else:
            train_seqs.append(ids)
            train_w.append(w)

    _save_ragged_u16(out_dir, "lm_train", train_seqs, train_w)
    _save_ragged_u16(out_dir, "lm_dev", dev_seqs, dev_w)
    stats["lm_train_unique"] = len(train_seqs)
    stats["lm_dev_unique"] = len(dev_seqs)
    return dict(stats)


def build_reranker_corpus(
    tok: LatexTokenizerV3,
    deny: set[str],
    bank_root: Path,
    out_dir: Path,
    *,
    per_seed_cap: int = 2,
    max_bundles: int = 750000,
    smoke: bool = False,
) -> dict[str, Any]:
    stats = Counter()
    rng = random.Random(20261216)

    beam_dir = bank_root / "perpetual_beam_reranker_v2"
    shards = sorted(beam_dir.glob("shard_*.jsonl")) if beam_dir.is_dir() else []
    if smoke:
        shards = shards[:1]
        max_bundles = min(max_bundles, 3000)

    train_cands: list[list[int]] = []
    train_group_sizes: list[int] = []
    train_winners: list[int] = []
    dev_cands: list[list[int]] = []
    dev_group_sizes: list[int] = []
    dev_winners: list[int] = []

    seed_counts: Counter[str] = Counter()
    seen_sigs: set[bytes] = set()
    kept_total = 0

    def _emit_group(seed_key: str, encoded_cands: list[list[int]], win_idx: int) -> None:
        nonlocal kept_total
        # Randomly permute candidate order to guarantee zero rank bias
        order = list(range(len(encoded_cands)))
        rng.shuffle(order)
        shuf_cands = [encoded_cands[i] for i in order]
        new_win = order.index(win_idx)
        if is_dev_seed(seed_key, mod=50):
            dev_cands.extend(shuf_cands)
            dev_group_sizes.append(len(shuf_cands))
            dev_winners.append(new_win)
        else:
            train_cands.extend(shuf_cands)
            train_group_sizes.append(len(shuf_cands))
            train_winners.append(new_win)
        kept_total += 1

    # 1. Stage 11 perpetual_beam_reranker_v2 (Top-5 shuffled bundles)
    for sh in shards:
        if kept_total >= max_bundles:
            break
        with sh.open("r", encoding="utf-8") as f:
            for line in f:
                if kept_total >= max_bundles:
                    break
                r = json.loads(line)
                stats["s11:raw"] += 1
                if r.get("needs_repair") is True or r.get("winning_rank") is None:
                    stats["s11:skip_repair"] += 1
                    continue
                beam = r.get("beam") or []
                if len(beam) < 3 or len(beam) > 6:
                    stats["s11:skip_len"] += 1
                    continue
                seed_tex = str(r.get("seed") or r.get("gold_latex") or "")
                seed_res = encode_clean_body(tok, seed_tex, deny)
                if seed_res is None:
                    stats["s11:skip_seed_deny"] += 1
                    continue
                seed_std, _ = seed_res
                skey = compact_key(seed_std)
                if seed_counts[skey] >= per_seed_cap:
                    stats["s11:skip_cap"] += 1
                    continue

                win_rank = int(r["winning_rank"])
                enc_list: list[list[int]] = []
                cand_stds: list[str] = []
                win_idx = -1
                bad = False
                for c in beam:
                    ctex = str(c.get("latex", ""))
                    cres = encode_clean_body(tok, ctex, deny)
                    if cres is None:
                        bad = True
                        break
                    cstd, cids = cres
                    if int(c.get("rank", -1)) == win_rank:
                        win_idx = len(enc_list)
                    enc_list.append(cids)
                    cand_stds.append(cstd)
                if bad or win_idx < 0 or len(set(cand_stds)) < 3:
                    stats["s11:skip_cand"] += 1
                    continue

                # Deduplicate exact duplicate candidate bundles
                sig = hashlib.blake2b("\0".join((skey, *sorted(cand_stds))).encode(), digest_size=12).digest()
                if sig in seen_sigs:
                    stats["s11:dup"] += 1
                    continue
                seen_sigs.add(sig)
                seed_counts[skey] += 1
                _emit_group(skey, enc_list, win_idx)
                stats["s11:kept"] += 1

    # 2. Stage 8 confusion_reranker_v2 (seed vs hard_negs — strictly seed as positive, never equiv as visual positive!)
    s8_path = bank_root / "confusion_reranker_v2/reranker_pairs_250k.jsonl"
    if s8_path.is_file():
        s8_limit = 1000 if smoke else 250000
        with s8_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= s8_limit:
                    break
                r = json.loads(line)
                stats["s8:raw"] += 1
                seed_res = encode_clean_body(tok, str(r.get("seed", "")), deny)
                if seed_res is None:
                    stats["s8:skip_seed"] += 1
                    continue
                seed_std, seed_ids = seed_res
                skey = compact_key(seed_std)
                negs = r.get("hard_negs") or []
                enc_list = [seed_ids]
                seen_local = {seed_std}
                for n in negs:
                    nres = encode_clean_body(tok, str(n.get("latex", "")), deny)
                    if nres is None:
                        continue
                    nstd, nids = nres
                    if nstd not in seen_local:
                        seen_local.add(nstd)
                        enc_list.append(nids)
                    if len(enc_list) >= 5:
                        break
                if len(enc_list) < 3:
                    stats["s8:skip_few_negs"] += 1
                    continue
                _emit_group(skey, enc_list, 0)
                stats["s8:kept"] += 1

    _save_ragged_u16(out_dir, "rerank_train_cands", train_cands)
    np.save(out_dir / "rerank_train_group_sizes.npy", np.asarray(train_group_sizes, dtype=np.uint8))
    np.save(out_dir / "rerank_train_winners.npy", np.asarray(train_winners, dtype=np.uint8))

    _save_ragged_u16(out_dir, "rerank_dev_cands", dev_cands)
    np.save(out_dir / "rerank_dev_group_sizes.npy", np.asarray(dev_group_sizes, dtype=np.uint8))
    np.save(out_dir / "rerank_dev_winners.npy", np.asarray(dev_winners, dtype=np.uint8))

    stats["rerank_train_groups"] = len(train_group_sizes)
    stats["rerank_dev_groups"] = len(dev_group_sizes)
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free Phase 1 LaTeX LM + Beam Reranker arrays")
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK_ROOT)
    parser.add_argument("--v3-shards", type=Path, default=DEFAULT_V3_SHARDS)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    parser.add_argument("--targeted-75k", type=Path, default=DEFAULT_TARGETED_75K)
    parser.add_argument("--triage-jsonl", type=Path, default=DEFAULT_TRIAGE_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-rerank-bundles", type=int, default=750000)
    parser.add_argument("--per-seed-cap", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--rare-human-boost", type=float, default=1.0,
        help="Weight multiplier for human formulas with arrows/limits/leading minus (1.0 = off; remedy for the prompt-cleaner gap)",
    )
    args = parser.parse_args()
    if args.rare_human_boost <= 0:
        parser.error("--rare-human-boost must be > 0")
    # Fail before creating the output dir or reading anything slow
    missing = missing_denylist_sources(args.v3_shards, args.eval_json)
    if missing:
        parser.error("eval deny-list sources missing (targets would leak into training): " + ", ".join(missing))
    tok_path = args.v3_shards / "tokenizer_v3.json"
    if not tok_path.is_file():
        parser.error(f"tokenizer not found: {tok_path}")

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = LatexTokenizerV3.load(tok_path)
    print(f"[phase1-prep] Loaded tokenizer_v3 (vocab={len(tok)})", flush=True)

    deny = build_eval_denylist(args.v3_shards, args.eval_json)
    print(f"[phase1-prep] Built strict eval deny-list: {len(deny):,} keys (val_crohme + val_mw + CROHME19/23 + MW + native)", flush=True)

    t1 = time.perf_counter()
    lm_stats = build_generative_corpus(
        tok, deny, args.bank_root, args.targeted_75k, args.v3_shards, args.triage_jsonl, args.out_dir, smoke=args.smoke,
        rare_human_boost=args.rare_human_boost,
    )
    print(f"[phase1-prep] Generative LM corpus done in {time.perf_counter()-t1:.1f}s: train={lm_stats['lm_train_unique']:,} dev={lm_stats['lm_dev_unique']:,}", flush=True)

    t2 = time.perf_counter()
    rr_stats = build_reranker_corpus(
        tok, deny, args.bank_root, args.out_dir,
        per_seed_cap=args.per_seed_cap, max_bundles=args.max_rerank_bundles, smoke=args.smoke,
    )
    print(f"[phase1-prep] Beam reranker corpus done in {time.perf_counter()-t2:.1f}s: train={rr_stats['rerank_train_groups']:,} dev={rr_stats['rerank_dev_groups']:,}", flush=True)

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "smoke": args.smoke,
        "rare_human_boost": args.rare_human_boost,
        "vocab_size": len(tok),
        "deny_keys": len(deny),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "lm_stats": lm_stats,
        "rerank_stats": rr_stats,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[phase1-prep] ALL DONE in {(time.perf_counter()-t0)/60:.1f}m -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
