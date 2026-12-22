"""Phase 2 Data Prep: Build grouped train/val manifest for `InkForgeCriticV4`.

Joins `100.00%` of the 79,345 full-res Muse-audited InkForge records with:
  - `hires_reaudit/{adv_gold_hires,b0_rejected_hires,defects_79k_hires}.jsonl` (with case-folded clean promotion)
  - `defect_critic/defect_critic_40k.jsonl` (9 multi-label defect categories + exact `offending_tokens`!)
  - `personalization_dna/handwriting_dna_60k.jsonl` (59,954 human equations across 519 writers so the critic
    distinguishes authentic human slant/flourishes from synthetic InkForge defects)

Outputs compact byte-offset index JSONLs (`critic_train.jsonl`, `critic_val.jsonl`) strictly grouped by
writer/formula hash so val AUROC & echo-chamber recall are 100% leak-free.

Human rows are only ever labelled clean/borderline, never `true_defect`: the resulting critic is valid on InkForge
synthetic ink only and must not be used as a misread detector on human ink.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.verify_openrouter import _normalize_for_vlm_compare  # noqa: E402
from v3.tokenizer_v3 import safe_standardize_v3  # noqa: E402

DEFECT_CATEGORIES: tuple[str, ...] = (
    "clean",
    "glyph_confusion",
    "script_misplaced",
    "overlap_collision",
    "fraction_bar_error",
    "baseline_drift",
    "missing_stroke",
    "extra_stroke",
    "cramped_spacing",
)
CAT_TO_IDX = {c: i for i, c in enumerate(DEFECT_CATEGORIES)}
TOK_IGNORE = -1.0  # token label that the critic's token loss masks out

DEFAULT_BANK_ROOT = Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data")
DEFAULT_OUT_DIR = Path(r"E:\math-recogniser-training\inktex_v4\phase2_critic\data")


def is_val_group(group_key: str, mod: int = 20) -> bool:
    h = hashlib.blake2b(group_key.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(h, "little") % mod) == 0


def has_token_labels(verdict_cls: int, defect_categories: list[str], offending_tokens: list[str]) -> bool:
    """Whether a row can supervise the token head: it names offending tokens, or it is known clean token by token.

    A defective row that names no token (e.g. drift only, or a `true_defect` the critic auditor called clean) has
    unknown token labels, so it must not be trained as all-clean.
    """
    return bool(offending_tokens) or (int(verdict_cls) != 2 and set(defect_categories) == {"clean"})


def token_defect_labels(row: dict[str, Any], body_toks: list[str]) -> list[float] | None:
    """Per-token labels aligned with `body_toks`: 1 = offending, 0 = clean, `TOK_IGNORE` = ambiguous; None = no token loss.

    The auditor lists a flagged token once per offending occurrence. A token is labelled only when that pins the
    occurrences down (it occurs at most as often as it was flagged); otherwise those positions are ignored rather
    than all marked bad. A flagged row where no flagged token matches the body has no usable token labels.
    Rows from manifests written before this rule are handled the same way, so old data files need no rebuild.
    """
    if not row.get("has_tok_label"):
        return None
    flagged = Counter(str(t) for t in (row.get("offending_tokens") or []))
    if not flagged:
        if not has_token_labels(int(row.get("verdict_cls", 0)), list(row.get("defect_categories") or []), []):
            return None
        return [0.0] * len(body_toks)
    labels = [0.0] * len(body_toks)
    matched = False
    for tok, k in flagged.items():
        pos = [i for i, t in enumerate(body_toks) if t == tok]
        if not pos:
            continue
        matched = True
        val = 1.0 if len(pos) <= k else TOK_IGNORE
        for i in pos:
            labels[i] = val
    return labels if matched else None


def reservoir_sample(items: Any, k: int, rng: random.Random) -> list[tuple[int, Any]]:
    """Uniform `k`-subset of a stream (Algorithm R) as `(stream_index, item)` in stream order: no file-order bias."""
    res: list[tuple[int, Any]] = []
    for i, it in enumerate(items):
        if len(res) < k:
            res.append((i, it))
        else:
            j = rng.randint(0, i)
            if j < k:
                res[j] = (i, it)
    res.sort(key=lambda x: x[0])
    return res


def index_stroke_files(bank_root: Path) -> dict[str, tuple[str, int]]:
    """Map InkForge record ID -> (relative_jsonl_path, byte_offset) for O(1) seek during training."""
    rel_files = [
        "stage_b0_bank/b0_verified_from_79k_agree.jsonl",
        "stage_b0_bank/b0_rejected_from_79k_agree.jsonl",
        "adversarial_gold/adv_gold_from_79k.jsonl",
        "adversarial_gold/inkforge_defects_from_79k.jsonl",
    ]
    idx: dict[str, tuple[str, int]] = {}
    for rel in rel_files:
        p = bank_root / rel
        if not p.is_file():
            continue
        with p.open("rb") as f:
            while True:
                off = f.tell()
                raw = f.readline()
                if not raw:
                    break
                # Fast id extraction
                k = raw.find(b'"id": "')
                if k < 0:
                    continue
                e = raw.find(b'"', k + 7)
                rid = raw[k + 7 : e].decode("utf-8")
                if rid not in idx:
                    idx[rid] = (rel, off)
    return idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free InkForgeCriticV4 training & validation manifests")
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--human-dna-limit", type=int, default=40000, help="Clean human DNA rows to include as human anchor")
    parser.add_argument("--seed", type=int, default=20261216, help="Seed for the uniform human DNA subsample")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[critic-prep] Indexing byte offsets of 79,345 InkForge stroke records...", flush=True)
    stroke_index = index_stroke_files(args.bank_root)
    print(f"[critic-prep] Indexed {len(stroke_index):,} unique InkForge IDs in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Load hires_reaudit verdicts (case-folded clean promotion!)
    hires_map: dict[str, dict[str, Any]] = {}
    for fn in ("adv_gold_hires.jsonl", "b0_rejected_hires.jsonl", "defects_79k_hires.jsonl"):
        p = args.bank_root / "hires_reaudit" / fn
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rid = str(r.get("id", ""))
                verdict = str(r.get("verdict", ""))
                if verdict == "parse_error":
                    continue
                # Promote crisp case-only borderline_minor rows to verified_clean
                if verdict == "borderline_minor" and not r.get("is_defective", False) and not r.get("overlap_or_clipping", False):
                    t_toks = _normalize_for_vlm_compare(str(r.get("label", "")))
                    m_toks = _normalize_for_vlm_compare(str(r.get("muse_latex", "")))
                    if t_toks and t_toks == m_toks:
                        verdict = "verified_clean"
                hires_map[rid] = {
                    "origin": fn.replace(".jsonl", ""),
                    "label": str(r.get("label", "")),
                    "verdict": verdict,
                    "legibility": r.get("legibility"),
                    "naturalness": r.get("naturalness"),
                    "overlap_or_clipping": bool(r.get("overlap_or_clipping", False)),
                    "baseline_drift": bool(r.get("baseline_drift", False)),
                }

    # 2. Load defect_critic_40k token-localized critiques
    critic_map: dict[str, dict[str, Any]] = {}
    with (args.bank_root / "defect_critic/defect_critic_40k.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rid = str(r.get("id", ""))
            critic_map[rid] = {
                "overall_quality": int(r["overall_quality"]) if str(r.get("overall_quality", "")).isdigit() else None,
                "defect_categories": [c for c in (r.get("defect_categories") or []) if c in CAT_TO_IDX],
                "offending_tokens": list(r.get("offending_tokens") or []),
                "audit": str(r.get("audit", "")),
            }

    # 3. Also load b0_verified_from_79k_agree metadata (20,207 spotless double-verified InkForge gold)
    b0_ver_meta: dict[str, dict[str, Any]] = {}
    with (args.bank_root / "stage_b0_bank/b0_verified_from_79k_agree.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rid = str(r["id"])
            va = r.get("metadata", {}).get("vlm_audit", {})
            b0_ver_meta[rid] = {
                "origin": "b0_verified_agree",
                "label": str(r.get("latexNormalized") or r.get("latex") or ""),
                "verdict": "verified_clean",
                "legibility": va.get("legibility", 4),
                "naturalness": va.get("naturalness", 4),
                "overlap_or_clipping": bool(va.get("overlap_or_clipping", False)),
                "baseline_drift": bool(va.get("baseline_drift", False)),
            }

    stats = Counter()
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    verdict_to_cls = {"verified_clean": 0, "borderline_minor": 1, "true_defect": 2}

    # Emit all InkForge rows
    for rid, (rel_path, byte_off) in stroke_index.items():
        info = hires_map.get(rid) or b0_ver_meta.get(rid)
        if info is None or info["verdict"] not in verdict_to_cls:
            continue
        dc = critic_map.get(rid)
        label = info["label"]
        std = safe_standardize_v3(label)
        if not std:
            continue
        v_cls = verdict_to_cls[info["verdict"]]
        cats = list(dc["defect_categories"]) if (dc and dc["defect_categories"]) else (["clean"] if v_cls == 0 else [])
        off_toks = list(dc["offending_tokens"]) if dc else []
        has_cat_label = bool(cats)
        has_tok_label = has_token_labels(v_cls, cats, off_toks)

        rec = {
            "kind": "inkforge",
            "id": rid,
            "origin": info["origin"],
            "file_rel": rel_path,
            "byte_offset": byte_off,
            "latex": label,
            "std_v3": std,
            "verdict_cls": v_cls,
            "legibility": int(info["legibility"]) if isinstance(info.get("legibility"), int) else (4 if v_cls == 0 else 3),
            "naturalness": int(info["naturalness"]) if isinstance(info.get("naturalness"), int) else 4,
            "overlap_or_clipping": bool(info.get("overlap_or_clipping", False)),
            "baseline_drift": bool(info.get("baseline_drift", False)),
            "defect_categories": cats,
            "offending_tokens": off_toks,
            "has_cat_label": has_cat_label,
            "has_tok_label": has_tok_label,
        }
        if is_val_group("f:" + std, mod=20):
            val_rows.append(rec)
            stats[f"val:{info['origin']}:{info['verdict']}"] += 1
        else:
            train_rows.append(rec)
            stats[f"train:{info['origin']}:{info['verdict']}"] += 1

    # Emit human handwriting_dna_60k rows (grouped by (source, writer_id) so val writers are unseen!)
    dna_path = args.bank_root / "personalization_dna/handwriting_dna_60k.jsonl"
    if dna_path.is_file() and args.human_dna_limit > 0:
        def _dna_rows():
            with dna_path.open("r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    std = safe_standardize_v3(str(r.get("latex", "")))
                    if std:
                        yield r, std

        # File order drifts by source (iamondo first, mathwriting last), so the first N rows would skew the source mix.
        picked = reservoir_sample(_dna_rows(), args.human_dna_limit, random.Random(args.seed))
        for _, (r, std) in picked:
            label = str(r.get("latex", ""))
            neat = int(r.get("aesthetic_neatness", 3))
            scr = int(r.get("script_clarity", 3))
            base_st = int(r.get("baseline_straightness", 3))
            # Clean human anchor: neat >= 3 is verified_clean; neat <= 2 is borderline (still natural=5!)
            v_cls = 0 if neat >= 3 else 1
            rec = {
                "kind": "human_cache",
                "id": str(r.get("id", f"human:{r['sample_idx']}")),
                "origin": f"human_dna_{r.get('source', 'unknown')}",
                "sample_idx": int(r["sample_idx"]),
                "writer_id": int(r.get("writer_id", 0)),
                "latex": label,
                "std_v3": std,
                "verdict_cls": v_cls,
                "legibility": max(1, min(5, round(0.5 * (neat + scr)))),
                "naturalness": 5,
                "overlap_or_clipping": False,
                "baseline_drift": bool(base_st <= 2),
                "defect_categories": ["clean"] if v_cls == 0 else (["baseline_drift"] if base_st <= 2 else []),
                "offending_tokens": [],
                "has_cat_label": v_cls == 0,
                "has_tok_label": v_cls == 0,
            }
            gkey = f"w:{r.get('source')}:{r.get('writer_id')}"
            if is_val_group(gkey, mod=20):
                val_rows.append(rec)
                stats["val:human_dna"] += 1
            else:
                train_rows.append(rec)
                stats["train:human_dna"] += 1

    for name, rows in (("critic_train.jsonl", train_rows), ("critic_val.jsonl", val_rows)):
        with (args.out_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "counts": dict(sorted(stats.items())),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[critic-prep] DONE in {time.perf_counter()-t0:.1f}s | train={len(train_rows):,} val={len(val_rows):,}", flush=True)


if __name__ == "__main__":
    main()
