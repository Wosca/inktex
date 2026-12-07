"""Leak-free offline hard-negative beam miner on `train_online_human` for InkTeX v3 Part 2.

Mines realistic bimodal + vision union beams (`bi5 ∪ vi5`) using `stage_b/best.pt` (which never
saw Stage C's 6x CROHME human cooldown) with mild coupled `AugmentV3Config` + decoder/fusion
MC-dropout (0.10) to prevent train-set memorization. Output is a compact JSONL pointing back to
`(shard, key)` so downstream `DiffBeamVerifierV3` and KL-Anchored Margin Polish stream raw ink
with fresh coupled augmentation per epoch at ~40 MB disk cost.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

from data.bimodal_shards import iter_shard
from v2.ink_preprocess import InkPreprocessV2Config

from .model_v3 import _key_bias, load_v3_checkpoint
from .shards_v3 import (
    AugmentV3Config,
    _decode_v3_record,
    collate_v3_batch,
    resolve_v3_shards,
)
from .tokenizer_v3 import MAX_SEQ_TOKENS_V3, safe_standardize_v3
from .verifier_v3 import levenshtein_distance


def _mild_mining_augment() -> AugmentV3Config:
    """Gentle coupled ink/raster warp so mined realizations are never memorized copies."""
    return AugmentV3Config(
        enabled=True,
        rotation_degrees=2.5,
        slant_degrees=4.0,
        aspect_jitter=(0.92, 1.08),
        stroke_shift=0.015,
        elastic_prob=0.35,
        elastic_alpha=0.025,
        elastic_waves=2,
        elastic_wavelength=(2.0, 5.0),
        post_resample_jitter=0.002,
        timing_dropout=0.25,
        stroke_order_swap_prob=0.05,
        stroke_reverse_prob=0.01,
        scale_jitter=(0.88, 1.12),
        stroke_width_range=(1.8, 3.4),
        blur_prob=0.10,
        blur_radius=(0.3, 0.7),
        morphology_prob=0.15,
        intensity_jitter=0.08,
        vision_band_mask_prob=0.0,
    )


def _enable_mc_dropout(model: nn.Module, p: float) -> None:
    """Keep encoder deterministic (eval), enable mild MC-dropout on fusion + decoder only."""
    model.eval()
    if p <= 0.0:
        return
    for parent_name in ("fusion", "decoder"):
        sub = getattr(model, parent_name, None)
        if sub is None:
            continue
        for m in sub.modules():
            if isinstance(m, nn.Dropout):
                m.p = float(p)
                m.train()


def _hash_u01(text: str, salt: int = 0) -> float:
    h = hashlib.blake2b(f"{salt}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") / float(1 << 64)


def _strip_specials(ids: list[int], eos_id: int, banned: set[int]) -> list[int]:
    out: list[int] = []
    for tid in ids:
        if tid == eos_id:
            break
        if tid not in banned:
            out.append(int(tid))
    return out


def _flush_batch(
    batch_items: list[dict[str, Any]],
    model: nn.Module,
    tokenizer,
    device: torch.device,
    *,
    beam_size: int,
    max_tokens: int,
    max_cands: int,
    noise_gold_floor: float,
    noise_ed_floor: int,
) -> tuple[list[dict[str, Any]], int]:
    """Run one batched `encode("auto")` + `bi5` + `vi5` + cached L2R scoring pass."""
    samples = [it["sample"] for it in batch_items]
    batch = collate_v3_batch(samples, pad_id=tokenizer.pad_id, static_buckets=False)

    def _to_dev(x):
        return x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else None

    images = _to_dev(batch["images"])
    image_widths = _to_dev(batch["image_widths"])
    chunk_points = _to_dev(batch["chunk_points"])
    chunk_point_mask = _to_dev(batch["chunk_point_mask"])
    chunk_meta = _to_dev(batch["chunk_meta"])
    chunk_mask = _to_dev(batch["chunk_mask"])

    eos_id = tokenizer.eos_id
    banned = {tokenizer.pad_id, tokenizer.bos_l2r_id, tokenizer.bos_r2l_id, tokenizer.unk_id}

    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        mem_bi, mask_bi, aux = model.encode(
            images=images,
            image_widths=image_widths,
            chunk_points=chunk_points,
            chunk_point_mask=chunk_point_mask,
            chunk_meta=chunk_meta,
            chunk_mask=chunk_mask,
            modality_mode="auto",
        )
        bsz = mem_bi.shape[0]
        bi_kv = [layer.project_memory(mem_bi) for layer in model.decoder.layers]
        bi_mb = _key_bias(mask_bi, bsz, mem_bi.shape[1], mem_bi.dtype, device)

        # Bimodal L2R beam (reuses pre-projected bi_kv)
        bi_out = model.decoder.decode_beam_cached(
            mem_bi,
            mask_bi,
            beam_size=beam_size,
            max_tokens=max_tokens,
            length_penalty=0.6,
            r2l_alpha=0.0,
            direction="l2r",
            mem_kv=bi_kv,
            mem_bias=bi_mb,
        )
        # Vision-only L2R beam (zero re-encode! reuses aux["vision_mem"])
        vi_mem = aux["vision_mem"]
        vi_mask = aux["vision_mask"]
        vi_out = model.decoder.decode_beam_cached(
            vi_mem,
            vi_mask,
            beam_size=beam_size,
            max_tokens=max_tokens,
            length_penalty=0.6,
            r2l_alpha=0.0,
            direction="l2r",
        )

        # Gather all unique candidates across the batch and score in ONE batched call
        per_item_cands: list[list[dict[str, Any]]] = []
        flat_hyps: list[list[int]] = []
        flat_bidx: list[int] = []
        flat_slices: list[tuple[int, int]] = []

        for idx, item in enumerate(batch_items):
            gold_ids: list[int] = item["gold_ids"]
            gold_canon = safe_standardize_v3(tokenizer.decode(gold_ids))
            pool: dict[str, dict[str, Any]] = {}

            def _add_beams(beam_rows: list[list[int]], src_key: str) -> None:
                for rank, raw_row in enumerate(beam_rows):
                    body = _strip_specials(raw_row, eos_id, banned)
                    if not body:
                        continue
                    canon = safe_standardize_v3(tokenizer.decode(body))
                    if canon not in pool:
                        pool[canon] = {
                            "ids": body,
                            "canon": canon,
                            "bi_rank": rank if src_key == "bi" else -1,
                            "vi_rank": rank if src_key == "vi" else -1,
                            "is_gold": (canon == gold_canon),
                            "ed": 0 if canon == gold_canon else levenshtein_distance(body, gold_ids),
                        }
                    else:
                        if src_key == "bi" and pool[canon]["bi_rank"] == -1:
                            pool[canon]["bi_rank"] = rank
                        if src_key == "vi" and pool[canon]["vi_rank"] == -1:
                            pool[canon]["vi_rank"] = rank

            _add_beams(bi_out["beam_tokens"][idx], "bi")
            _add_beams(vi_out["beam_tokens"][idx], "vi")

            cands = list(pool.values())
            cands.sort(key=lambda c: (c["bi_rank"] if c["bi_rank"] >= 0 else 99, c["vi_rank"] if c["vi_rank"] >= 0 else 99))
            cands = cands[:max_cands]
            per_item_cands.append(cands)

            start = len(flat_hyps)
            if cands:
                flat_hyps.append(gold_ids)
                flat_bidx.append(idx)
                for c in cands:
                    flat_hyps.append(c["ids"])
                    flat_bidx.append(idx)
            flat_slices.append((start, len(flat_hyps)))

        all_tok_lps, _ = model.decoder.score_sequences_cached(
            flat_hyps, flat_bidx, bi_kv, bi_mb, direction="l2r", max_chunk=128,
        )
        all_sums = [float(sum(lps)) for lps in all_tok_lps]

        out_records: list[dict[str, Any]] = []
        dropped_noise = 0
        for idx, item in enumerate(batch_items):
            cands = per_item_cands[idx]
            if not cands:
                continue
            s0, s1 = flat_slices[idx]
            gold_bi_score = all_sums[s0]
            cand_scores = all_sums[s0 + 1 : s1]
            gold_in_beam = any(c["is_gold"] for c in cands)
            top1_ed = cands[0]["ed"]
            if (not gold_in_beam) and gold_bi_score < noise_gold_floor and top1_ed >= noise_ed_floor:
                dropped_noise += 1
                continue

            compact_cands = []
            for c, sc in zip(cands, cand_scores):
                compact_cands.append({
                    "ids": c["ids"],
                    "bi_rank": c["bi_rank"],
                    "vi_rank": c["vi_rank"],
                    "is_gold": c["is_gold"],
                    "ed": c["ed"],
                    "bi_l2r": round(float(sc), 4),
                })

            out_records.append({
                "shard": item["shard"],
                "key": item["key"],
                "id": item["id"],
                "source": item["source"],
                "writer_id": item["writer_id"],
                "rep": item["rep"],
                "split": item["split"],
                "gold_ids": item["gold_ids"],
                "gold_bi_l2r": round(gold_bi_score, 4),
                "gold_in_beam": gold_in_beam,
                "cands": compact_cands,
            })
        return out_records, dropped_noise


def main() -> None:
    p = argparse.ArgumentParser(description="Mine leak-free hard negatives on train_online_human.")
    p.add_argument("--checkpoint", type=Path, required=True, help="e.g. stage_b/best.pt")
    p.add_argument("--shards-root", type=Path, required=True, help="e.g. E:/math-recogniser-training/v3-shards")
    p.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--max-cands", type=int, default=8)
    p.add_argument("--mc-dropout", type=float, default=0.10)
    p.add_argument("--crohme-reps", type=int, default=2, help="Augmented passes per crohme_train row")
    p.add_argument("--mw-keep-prob", type=float, default=0.196, help="~45k of 229.8k mathwriting_train")
    p.add_argument("--hwrt-keep-prob", type=float, default=0.017, help="~2.5k of 150.9k hwrt_train")
    p.add_argument("--dev-frac", type=float, default=0.03, help="Writer-grouped internal dev fraction")
    p.add_argument("--noise-gold-floor", type=float, default=-20.0)
    p.add_argument("--noise-ed-floor", type=int, default=5)
    p.add_argument("--max-records", type=int, default=0, help="0 = full stratified target; >0 for smoke test")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", action="store_true", help="Resume from existing output JSONL")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ckpt_meta = load_v3_checkpoint(args.checkpoint, device=device)
    _enable_mc_dropout(model, args.mc_dropout)
    print(f"[mine] Loaded {args.checkpoint} (step={ckpt_meta.get('step')}) on {device}; mc_dropout={args.mc_dropout}", flush=True)

    shards = resolve_v3_shards(args.shards_root, "train_online_human")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[tuple[str, str, int]] = set()
    if args.resume and args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done_keys.add((r["shard"], r["key"], int(r.get("rep", 0))))
                except Exception:
                    continue
        print(f"[mine] Resuming: {len(done_keys):,} already mined records loaded.", flush=True)

    aug = _mild_mining_augment()
    ink_cfg = InkPreprocessV2Config()
    mode = "a" if (args.resume and args.output.exists()) else "w"

    total_written = len(done_keys)
    total_dropped_noise = 0
    total_gold_in_beam = 0
    source_counts: dict[str, int] = {}
    t0 = time.time()
    pool_buf: list[dict[str, Any]] = []
    pool_flush_size = max(args.batch_size * 8, 256)

    def _drain_pool(drain_all: bool = False) -> None:
        nonlocal total_written, total_dropped_noise, total_gold_in_beam, stop_early
        if not pool_buf:
            return
        pool_buf.sort(key=lambda x: len(x["gold_ids"]))
        while len(pool_buf) >= args.batch_size or (drain_all and pool_buf):
            chunk = pool_buf[: args.batch_size]
            del pool_buf[: args.batch_size]
            rows, dn = _flush_batch(
                chunk, model, tokenizer, device,
                beam_size=args.beam_size,
                max_tokens=args.max_tokens,
                max_cands=args.max_cands,
                noise_gold_floor=args.noise_gold_floor,
                noise_ed_floor=args.noise_ed_floor,
            )
            total_dropped_noise += dn
            for r in rows:
                out_f.write(json.dumps(r, separators=(",", ":")) + "\n")
                total_written += 1
                total_gold_in_beam += int(r["gold_in_beam"])
                source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
            out_f.flush()
            if total_written % 1000 < args.batch_size:
                el = max(time.time() - t0, 1e-3)
                rate = (total_written - len(done_keys)) / el
                gb_rate = 100.0 * total_gold_in_beam / max(1, total_written - len(done_keys))
                print(
                    f"[mine] written={total_written:,} "
                    f"| rate={rate:.1f} ex/s | gold_in_beam={gb_rate:.1f}% | noise_drop={total_dropped_noise} "
                    f"| srcs={source_counts}",
                    flush=True,
                )
            if args.max_records > 0 and total_written >= args.max_records:
                stop_early = True
                pool_buf.clear()
                break

    with args.output.open(mode, encoding="utf-8") as out_f:
        stop_early = False
        for s_idx, shard_path in enumerate(shards):
            if stop_early:
                break
            shard_name = shard_path.name
            for rec in iter_shard(shard_path):
                meta = json.loads(rec["json"])
                src = str(meta.get("source", ""))
                sample_id = str(meta.get("id", rec["key"]))

                if src == "crohme_train":
                    reps = args.crohme_reps
                elif src == "mathwriting_train":
                    reps = 1 if _hash_u01(sample_id, salt=101) < args.mw_keep_prob else 0
                elif src == "hwrt_train":
                    reps = 1 if _hash_u01(sample_id, salt=202) < args.hwrt_keep_prob else 0
                else:
                    reps = 0
                if reps <= 0:
                    continue

                writer_id = meta.get("writer_id")
                group_key = f"{src}:w:{writer_id}" if writer_id else f"{src}:id:{sample_id}"
                split = "dev" if _hash_u01(group_key, salt=303) < args.dev_frac else "train"

                for rep in range(reps):
                    if (shard_name, rec["key"], rep) in done_keys:
                        continue
                    seed = (args.seed * 1000003 + zlib.crc32(sample_id.encode("utf-8")) + rep * 9973) & 0xFFFFFFFF
                    rng = np.random.default_rng(seed)
                    sample = _decode_v3_record(
                        rec,
                        tokenizer,
                        ink_cfg,
                        need_vision=True,
                        need_strokes=True,
                        rng=rng,
                        augment=aug,
                        max_seq_tokens=min(MAX_SEQ_TOKENS_V3, args.max_tokens),
                        drop_unk=True,
                        drop_overflow=True,
                    )
                    if sample is None:
                        continue
                    gold_ids = sample["l2r_tokens"][1:-1].tolist()
                    if not gold_ids:
                        continue
                    pool_buf.append({
                        "shard": shard_name,
                        "key": rec["key"],
                        "id": sample_id,
                        "source": src,
                        "writer_id": writer_id,
                        "rep": rep,
                        "split": split,
                        "gold_ids": gold_ids,
                        "sample": sample,
                    })
                    if len(pool_buf) >= pool_flush_size:
                        _drain_pool(drain_all=False)
                        if stop_early:
                            break
                if stop_early:
                    break

        if pool_buf and not stop_early:
            _drain_pool(drain_all=True)

    el = time.time() - t0
    new_n = max(1, total_written - len(done_keys))
    print(
        f"[mine] DONE in {el/60:.1f} min | total={total_written:,} (+{new_n:,}) "
        f"| rate={new_n/max(el,1e-3):.1f} ex/s | gold_in_beam={100.0*total_gold_in_beam/new_n:.1f}% "
        f"| noise_drop={total_dropped_noise} | srcs={source_counts}",
        flush=True,
    )


if __name__ == "__main__":
    main()
