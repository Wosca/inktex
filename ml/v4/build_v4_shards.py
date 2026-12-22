"""Phase 4 Data Prep: Build leak-free, surgically de-poisoned `v4-shards` (`inktex-shards-v3` compatible).

Performs fast tar-to-tar surgical cleaning on existing `v3-shards` + packs newly banked full-res verified pools:
  1. `val_crohme`, `val_mw`, `train_realink`, `train_online_mw_synth`:
     Hardlinked/copied untouched from `v3-shards` (100% locked benchmark parity!).
  2. `train_offline` (CLEANED!):
     Drops EVERY `hme100k_train` sample that failed full-res Muse audit (`~26,310` blurry/cropped/mislabeled
     `true_defect` images!), retaining all verified clean HME100K (`~42k`) + `unimer_printed` (`299,811`).
  3. `train_online_human` (CLEANED!):
     Drops all `555` two-model-consensus (`Muse == InkTeX v3 != GT`) quarantined mislabeled human rows
     from `triage_mined_2108.jsonl`, and duplicates the `226` `confirmed_hard_clean` human rows `2x`.
  4. `train_adv_gold_v4` (NEW!):
     All `~8,620` full-res `effort=high` verified Adversarial Gold rows (`Muse == target`, `InkTeX v3 != target`)
     rasterized & packed through exact `v3` `render_strokes_to_strip_v3` + `pack_raw_strokes_npz` + eval deny-list.
  5. `train_b0_gold_v4` (NEW!):
     All `~26,143` full-res double-verified Stage B0 Gold rows (`20,207` `b0_verified_from_79k_agree` +
     `5,936` rescued from `b0_rejected_hires`) rasterized & packed through exact `v3` pipeline + eval deny-list.

Outputs a standard `manifest_v3.json` so `v3/train_v3.py` trains directly on `v4-shards` with zero changes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Sequence

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from data.bimodal_raster import encode_png  # noqa: E402
from data.bimodal_shards import ShardWriter, sha256_file  # noqa: E402
from inkforge.verify_openrouter import _normalize_for_vlm_compare, record_strokes_to_arrays  # noqa: E402
from v2.pack_v2 import pack_raw_strokes_npz  # noqa: E402
from v3.shards_v3 import MANIFEST_V3  # noqa: E402
from v3.tokenizer_v3 import MAX_BODY_TOKENS_V3, standardize_latex_v3  # noqa: E402
from v3.vision_raster_v3 import render_strokes_to_strip_v3  # noqa: E402
from v4.prepare_phase1_lm_data import build_eval_denylist, compact_key  # noqa: E402


def invalidate_manifest(out_dir: Path) -> Path:
    """Retire the old manifest before any split dir is touched. The ``.stale`` marker stays until the new manifest is
    in place, and ``resolve_v3_shards`` refuses a root that has the marker but no manifest."""
    manifest, stale = out_dir / MANIFEST_V3, out_dir / f"{MANIFEST_V3}.stale"
    if manifest.is_file():
        os.replace(manifest, stale)
    elif not stale.is_file():
        stale.write_text("{}", encoding="utf-8")
    return stale


def write_manifest_atomic(out_dir: Path, manifest: dict[str, Any]) -> Path:
    path = out_dir / MANIFEST_V3
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    path.with_name(path.name + ".stale").unlink(missing_ok=True)
    return path


def _hardlink_or_copy_dir(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        target = dst / p.name
        if target.exists():
            target.unlink()
        try:
            os.link(p, target)
        except OSError:
            shutil.copy2(p, target)


def load_clean_hme100k_ids(bank_root: Path, hme_examples_jsonl: Path) -> set[str]:
    """Build exact set of `hme100k:<sha256>` IDs that passed full-res Muse audit (with case-folded clean promotion)."""
    clean_origins: set[str] = set()
    # 1. Reclassified HME100K exact_match_v2 == True
    with (bank_root / "hme100k_audit/hme100k_reclassified.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("exact_match_v2") is True:
                clean_origins.add(str(r["image_path"]))
    # 2. Full-res disputed HME100K rescues (verified_clean OR case-folded clean borderline_minor)
    with (bank_root / "hires_reaudit/hme100k_disputed_hires.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            v = str(r.get("verdict", ""))
            if v == "verified_clean":
                clean_origins.add(str(r["image_path"]))
            elif v == "borderline_minor" and not r.get("is_defective", False) and not r.get("overlap_or_clipping", False):
                t_toks = _normalize_for_vlm_compare(str(r.get("label", "")))
                m_toks = _normalize_for_vlm_compare(str(r.get("muse_latex", "")))
                if t_toks and t_toks == m_toks:
                    clean_origins.add(str(r["image_path"]))

    clean_ids: set[str] = set()
    with hme_examples_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if str(r.get("origin", "")) in clean_origins:
                clean_ids.add(str(r["id"]))
    print(f"[v4-shards] Clean HME100K origins={len(clean_origins):,} -> matched IDs={len(clean_ids):,}", flush=True)
    return clean_ids


def load_human_triage_sets(triage_jsonl: Path) -> tuple[set[str], set[str]]:
    quarantine: set[str] = set()
    hard_clean: set[str] = set()
    if not triage_jsonl.is_file():
        return quarantine, hard_clean
    with triage_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cat = r.get("triage", {}).get("category", "")
            rid = str(r.get("id", ""))
            if cat == "quarantine_likely_mislabeled":
                quarantine.add(rid)
            elif cat == "confirmed_hard_clean":
                hard_clean.add(rid)
    return quarantine, hard_clean


class _MultiShardWriter:
    def __init__(self, dst_dir: Path, shard_size: int = 4096) -> None:
        self.dst_dir = dst_dir
        self.shard_size = shard_size
        self.shard_idx = 0
        self.in_shard = 0
        self.global_idx = 0
        self.writer: ShardWriter | None = None
        self.shards: list[dict[str, Any]] = []

    def write(self, meta: dict[str, Any], png: bytes, npz: bytes | None = None) -> None:
        if self.writer is None or self.in_shard >= self.shard_size:
            if self.writer is not None:
                self.shards.append(self.writer.close())
            tar_path = self.dst_dir / f"shard-{self.shard_idx:05d}.tar"
            self.writer = ShardWriter(tar_path)
            self.shard_idx += 1
            self.in_shard = 0
        key = f"{self.global_idx:08d}"
        self.writer.write(key, meta, png, npz)
        self.in_shard += 1
        self.global_idx += 1

    def close(self) -> list[dict[str, Any]]:
        if self.writer is not None:
            self.shards.append(self.writer.close())
            self.writer = None
        return self.shards


def filter_tar_split(
    src_dir: Path,
    dst_dir: Path,
    *,
    drop_fn,
    dup_fn=None,
    shard_size: int = 4096,
) -> dict[str, Any]:
    """Stream-filter existing v3 tar shards into clean v4 tar shards preserving exact PNG/NPZ bytes."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    writer = _MultiShardWriter(dst_dir, shard_size=shard_size)
    accepted_by_source: Counter[str] = Counter()
    dropped_by_reason: Counter[str] = Counter()
    total_written = 0

    for tar_path in sorted(src_dir.glob("*.tar")):
        with tarfile.open(tar_path, "r") as tf:
            members = tf.getmembers()
            grouped: dict[str, dict[str, bytes]] = {}
            order: list[str] = []
            for m in members:
                if not m.isfile():
                    continue
                stem, ext = os.path.splitext(m.name)
                if stem not in grouped:
                    grouped[stem] = {}
                    order.append(stem)
                f = tf.extractfile(m)
                if f is not None:
                    grouped[stem][ext] = f.read()

            for stem in order:
                files = grouped[stem]
                if ".json" not in files:
                    continue
                meta = json.loads(files[".json"].decode("utf-8"))
                reason = drop_fn(meta)
                if reason is not None:
                    dropped_by_reason[reason] += 1
                    continue
                png_b = files.get(".png")
                npz_b = files.get(".npz")
                reps = 2 if (dup_fn is not None and dup_fn(meta)) else 1
                for r_i in range(reps):
                    # Same id on purpose (id joins and held-out splits must see one ink); shards_v3 seeds augmentation with the flag too
                    m_out = {**meta, "hard_clean_dup": True} if r_i > 0 else meta
                    writer.write(m_out, png_b, npz_b)
                    accepted_by_source[str(meta.get("source", "unknown"))] += 1
                    total_written += 1

    shards = writer.close()
    return {
        "directory": dst_dir.name,
        "samples": total_written,
        "accepted_by_source": dict(accepted_by_source),
        "dropped_by_reason": dict(dropped_by_reason),
        "shards": shards,
    }


def _extract_times(rec: dict[str, Any]) -> list[np.ndarray] | None:
    times: list[np.ndarray] = []
    for st in rec.get("strokes", []):
        pts = st.get("points", []) if isinstance(st, dict) else st
        if pts and isinstance(pts[0], dict) and ("t" in pts[0] or "time" in pts[0]):
            k = "t" if "t" in pts[0] else "time"
            times.append(np.asarray([float(pt[k]) for pt in pts], dtype=np.float64))
        else:
            return None
    return times if times else None


def _harvested_id(line: str) -> tuple[bool, str]:
    """``(is_critic_harvest, id)``: star_dpo rows were only judged by our own critic, never by the VLM."""
    if not any(k in line for k in ('"star_dpo:', '"p_clean"', '"vlm_verified"')):
        return False, ""  # skip the JSON parse for ordinary bank rows
    rec = json.loads(line)
    rid = str(rec.get("id") or "")
    return rid.startswith("star_dpo:") or rec.get("vlm_verified") is False or ("inktex_pred" in rec and "p_clean" in rec), rid


def pack_verified_inkforge_split(
    dst_dir: Path,
    source_label: str,
    wanted_ids: set[str],
    stroke_files: list[Path],
    deny: set[str],
    *,
    shard_size: int = 4096,
    vlm_verified_ids: set[str] | None = None,
) -> dict[str, Any]:
    """``vlm_verified_ids`` gates critic-harvested rows; pass it whenever ``wanted_ids`` holds more than VLM verdicts."""
    verified = wanted_ids if vlm_verified_ids is None else vlm_verified_ids
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    writer = _MultiShardWriter(dst_dir, shard_size=shard_size)
    dropped = Counter()
    seen_ids: set[str] = set()
    written = 0

    for sf in stroke_files:
        if not sf.is_file():
            continue
        with sf.open("r", encoding="utf-8") as f:
            for line in f:
                harvested, h_id = _harvested_id(line)
                if harvested and h_id not in verified:
                    dropped["harvested:not_vlm_verified" if h_id else "harvested:no_id"] += 1
                    continue
                # Fast id check before full JSON parse
                k = line.find('"id": "')
                if k < 0:
                    continue
                e = line.find('"', k + 7)
                rid = line[k + 7 : e]
                if rid not in wanted_ids or rid in seen_ids:
                    continue
                seen_ids.add(rid)
                rec = json.loads(line)
                raw = str(rec.get("latexNormalized") or rec.get("latex") or "")
                std = standardize_latex_v3(raw, max_body_tokens=MAX_BODY_TOKENS_V3)
                if std is None:
                    dropped["label_invalid"] += 1
                    continue
                if std in deny or compact_key(std) in deny:
                    dropped["leak:eval_deny"] += 1
                    continue
                strokes = record_strokes_to_arrays(rec)
                if not strokes:
                    dropped["empty_ink"] += 1
                    continue
                times = _extract_times(rec)
                try:
                    strip = render_strokes_to_strip_v3(strokes)
                    png_b = encode_png(strip.image)
                    npz_b = pack_raw_strokes_npz(strokes, times)
                except Exception as exc:
                    dropped[f"raster_err:{type(exc).__name__}"] += 1
                    continue
                meta = {
                    "id": rid,
                    "source": source_label,
                    "split": "train",
                    "latex": raw,
                    "normalized_latex": std,
                    "has_strokes": True,
                    "has_timing": times is not None,
                    "image_width": int(strip.image_width),
                    "bucket_width": int(strip.bucket_width),
                    "width_constrained": bool(strip.width_constrained),
                    "stroke_count": len(strokes),
                    "writer_id": str(rec.get("writerId", "")),
                    "synthetic": True,
                }
                writer.write(meta, png_b, npz_b)
                written += 1

    refused = {k: v for k, v in dropped.items() if k.startswith("harvested:")}
    if refused:
        print(f"[v4-shards] WARNING {dst_dir.name}: REFUSED {sum(refused.values()):,} critic-harvested rows without a VLM "
              f"verified_clean verdict: {refused}", flush=True)
    shards = writer.close()
    return {
        "directory": dst_dir.name,
        "samples": written,
        "accepted_by_source": {source_label: written},
        "dropped_by_reason": dict(dropped),
        "shards": shards,
    }


def collect_hires_clean_ids(hires_paths: list[Path]) -> set[str]:
    clean: set[str] = set()
    for p in hires_paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                v = str(r.get("verdict", ""))
                if v == "verified_clean":
                    clean.add(str(r["id"]))
                elif v == "borderline_minor" and not r.get("is_defective", False) and not r.get("overlap_or_clipping", False):
                    t_toks = _normalize_for_vlm_compare(str(r.get("label", "")))
                    m_toks = _normalize_for_vlm_compare(str(r.get("muse_latex", "")))
                    if t_toks and t_toks == m_toks:
                        clean.add(str(r["id"]))
    return clean


def require_files(paths: list[Path]) -> None:
    """The readers skip absent files, which would quietly undo the quarantine or empty a gold split."""
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing v4 build inputs: {missing}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build surgically de-poisoned v4-shards + Adversarial/B0 Gold splits")
    parser.add_argument("--v3-shards", type=Path, default=Path(r"E:\math-recogniser-training\v3-shards"))
    parser.add_argument("--bank-root", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data"))
    parser.add_argument("--hme-examples", type=Path, default=Path(r"E:\math-recogniser-datasets\offline\hme100k\examples.jsonl"))
    parser.add_argument("--triage-jsonl", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\human_triage\triage_mined_2108.jsonl"))
    parser.add_argument("--eval-json", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v3\eval\soup_top3_rerank_b5c_union.json"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\math-recogniser-training\v4-shards"))
    args = parser.parse_args(argv)
    if args.out_dir.resolve() == args.v3_shards.resolve():
        raise SystemExit("--out-dir must differ from --v3-shards: a rebuild deletes and relinks the splits in place")

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    v3_manifest = json.loads((args.v3_shards / "manifest_v3.json").read_text(encoding="utf-8"))

    # Read every input first: a missing file must fail while the previous build is still intact.
    adv_stroke_files = [
        args.bank_root / "adversarial_gold/adv_gold_from_79k.jsonl",
        args.bank_root / "adversarial_gold/inkforge_defects_from_79k.jsonl",
    ]
    b0_stroke_files = [
        args.bank_root / "stage_b0_bank/b0_verified_from_79k_agree.jsonl",
        args.bank_root / "stage_b0_bank/b0_rejected_from_79k_agree.jsonl",
    ]
    require_files([args.v3_shards / "tokenizer_v3.json", args.triage_jsonl, *adv_stroke_files, *b0_stroke_files])
    deny = build_eval_denylist(args.v3_shards, args.eval_json)
    print(f"[v4-shards] Eval deny-list keys={len(deny):,}", flush=True)
    clean_hme_ids = load_clean_hme100k_ids(args.bank_root, args.hme_examples)
    quar_ids, hard_ids = load_human_triage_sets(args.triage_jsonl)
    adv_clean_ids = collect_hires_clean_ids([
        args.bank_root / "hires_reaudit/adv_gold_hires.jsonl",
        args.bank_root / "hires_reaudit/defects_79k_hires.jsonl",
    ])
    b0_hires_ids = collect_hires_clean_ids([args.bank_root / "hires_reaudit/b0_rejected_hires.jsonl"])
    b0_clean_ids = set(b0_hires_ids)
    with (args.bank_root / "stage_b0_bank/b0_verified_from_79k_agree.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            k = line.find('"id": "')
            if k >= 0:
                b0_clean_ids.add(line[k + 7 : line.find('"', k + 7)])

    invalidate_manifest(args.out_dir)
    shutil.copy2(args.v3_shards / "tokenizer_v3.json", args.out_dir / "tokenizer_v3.json")
    stages_out: dict[str, Any] = {}

    # 1. Hardlink/copy untouched splits (zero extra disk on same NTFS drive!)
    for untouched in ("val_crohme", "val_mw", "train_realink", "train_online_mw_synth"):
        if (args.v3_shards / untouched).is_dir():
            print(f"[v4-shards] Linking untouched split: {untouched}", flush=True)
            _hardlink_or_copy_dir(args.v3_shards / untouched, args.out_dir / untouched)
            stages_out[untouched] = v3_manifest["stages"][untouched]

    # 2. Surgically clean `train_offline` (drop 26,310 poisoned HME100K images!)
    print("[v4-shards] Filtering train_offline (keeping clean HME100K + UniMER)...", flush=True)
    t1 = time.perf_counter()
    stages_out["train_offline"] = filter_tar_split(
        args.v3_shards / "train_offline",
        args.out_dir / "train_offline",
        drop_fn=lambda m: ("hme100k:muse_defect" if (m.get("source") == "hme100k_train" and m.get("id") not in clean_hme_ids) else None),
    )
    print(f"[v4-shards] train_offline done in {time.perf_counter()-t1:.1f}s: {stages_out['train_offline']['accepted_by_source']} dropped={stages_out['train_offline']['dropped_by_reason']}", flush=True)

    # 3. Surgically clean `train_online_human` (drop 555 quarantined, 2x upsample 226 confirmed hard clean!)
    print(f"[v4-shards] Filtering train_online_human (quarantine={len(quar_ids)}, 2x hard_clean={len(hard_ids)})...", flush=True)
    t2 = time.perf_counter()
    stages_out["train_online_human"] = filter_tar_split(
        args.v3_shards / "train_online_human",
        args.out_dir / "train_online_human",
        drop_fn=lambda m: ("human:muse_v3_consensus_quarantine" if m.get("id") in quar_ids else None),
        dup_fn=lambda m: m.get("id") in hard_ids,
    )
    print(f"[v4-shards] train_online_human done in {time.perf_counter()-t2:.1f}s: {stages_out['train_online_human']['accepted_by_source']} dropped={stages_out['train_online_human']['dropped_by_reason']}", flush=True)

    # 4. Pack `train_adv_gold_v4` (~8,620 full-res Adversarial Gold)
    print(f"[v4-shards] Packing train_adv_gold_v4 ({len(adv_clean_ids):,} clean IDs)...", flush=True)
    t3 = time.perf_counter()
    stages_out["train_adv_gold_v4"] = pack_verified_inkforge_split(
        args.out_dir / "train_adv_gold_v4",
        "inkforge_adv_gold_v4",
        adv_clean_ids,
        adv_stroke_files,
        deny,
    )
    print(f"[v4-shards] train_adv_gold_v4 done in {time.perf_counter()-t3:.1f}s: samples={stages_out['train_adv_gold_v4']['samples']:,} dropped={stages_out['train_adv_gold_v4']['dropped_by_reason']}", flush=True)

    # 5. Pack `train_b0_gold_v4` (~26,143 double-verified Stage B0 Gold)
    print(f"[v4-shards] Packing train_b0_gold_v4 ({len(b0_clean_ids):,} clean IDs)...", flush=True)
    t4 = time.perf_counter()
    stages_out["train_b0_gold_v4"] = pack_verified_inkforge_split(
        args.out_dir / "train_b0_gold_v4",
        "inkforge_b0_gold_v4",
        b0_clean_ids,
        b0_stroke_files,
        deny,
        vlm_verified_ids=b0_hires_ids,  # ids taken from the bank file itself prove nothing about a harvested row
    )
    print(f"[v4-shards] train_b0_gold_v4 done in {time.perf_counter()-t4:.1f}s: samples={stages_out['train_b0_gold_v4']['samples']:,} dropped={stages_out['train_b0_gold_v4']['dropped_by_reason']}", flush=True)

    manifest = {
        **v3_manifest,
        "format": "inktex-shards-v3",
        "v4_cleaned": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer_sha256": sha256_file(args.out_dir / "tokenizer_v3.json"),
        "stages": stages_out,
    }
    write_manifest_atomic(args.out_dir, manifest)
    print(f"[v4-shards] ALL DONE in {(time.perf_counter()-t0)/60:.1f}m -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
