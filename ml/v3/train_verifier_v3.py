"""Train `DiffBeamVerifierV3` over frozen `soup_top3.pt` encoder memories on mined human hard negatives.

Streams raw ink + raster from `train_online_human` tar shards indexed by the compact JSONL produced
by `v3.mine_hard_negatives_v3`, applies fresh coupled `AugmentV3Config` per epoch, mixes mined
beam hard negatives with confusion-aware targeted negatives, randomizes candidate order & anchor
position (zero positional shortcuts), and evaluates every epoch on BOTH internal writer-grouped dev
and locked `val_crohme` + `val_mw` (strict 5-fold grouped nested OOF + zero-shot cross-domain transfer).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from data.bimodal_shards import iter_shard
from v2.ink_preprocess import InkPreprocessV2Config

from .eval_v3 import load_locked_val_v3
from .eval_verifier_oof_v3 import (
    _cache_b5c_features,
    format_oof_summary,
    run_nested_oof_report,
    score_verifier_on_locked_val,
)
from .model_v3 import load_v3_checkpoint
from .shards_v3 import (
    AugmentV3Config,
    _decode_v3_record,
    collate_v3_batch,
    resolve_v3_shards,
)
from .tokenizer_v3 import MAX_SEQ_TOKENS_V3, safe_standardize_v3
from .verifier_v3 import (
    DiffBeamVerifierV3,
    DiffVerifierConfig,
    compute_group_diff_roles,
    compute_token_match_targets,
    compute_verifier_loss,
    generate_targeted_negatives,
    levenshtein_distance,
)


def _train_augment() -> AugmentV3Config:
    """Mild Stage-C coupled ink/raster augmentation for online verifier training."""
    return AugmentV3Config(
        enabled=True,
        rotation_degrees=3.0,
        slant_degrees=4.5,
        aspect_jitter=(0.90, 1.10),
        stroke_shift=0.015,
        elastic_prob=0.40,
        elastic_alpha=0.028,
        elastic_waves=2,
        elastic_wavelength=(1.8, 5.0),
        post_resample_jitter=0.003,
        timing_dropout=0.35,
        stroke_order_swap_prob=0.06,
        stroke_reverse_prob=0.02,
        scale_jitter=(0.86, 1.14),
        stroke_width_range=(1.7, 3.5),
        blur_prob=0.12,
        blur_radius=(0.3, 0.8),
        morphology_prob=0.20,
        intensity_jitter=0.10,
        vision_band_mask_prob=0.10,
        vision_band_mask_count=(1, 1),
        vision_band_mask_width=(12, 32),
        vision_band_mask_max_fraction=0.15,
    )


def _load_mined_index(jsonl_path: Path) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, dict[str, list[dict[str, Any]]]], dict[str, int]]:
    """Index mined records by `shard -> key -> [records]` for train and internal dev splits."""
    train_idx: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    dev_idx: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    counts = {"train": 0, "dev": 0}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sp = r.get("split", "train")
            if sp == "dev":
                dev_idx[r["shard"]][r["key"]].append(r)
                counts["dev"] += 1
            else:
                train_idx[r["shard"]][r["key"]].append(r)
                counts["train"] += 1
    return train_idx, dev_idx, counts


def _build_candidate_group(
    rec: dict[str, Any],
    tok,
    rng: random.Random,
    *,
    k_max: int = 6,
    max_target_negs: int = 2,
    is_train: bool = True,
) -> dict[str, Any] | None:
    """Build a randomized `K <= k_max` candidate group with diff roles & per-token gold targets."""
    gold_ids: list[int] = [int(t) for t in rec["gold_ids"]]
    if not gold_ids:
        return None
    gold_canon = safe_standardize_v3(tok.decode(gold_ids))
    seen_canon: set[str] = {gold_canon}

    # 1. Pick hardest mined wrong candidates (prioritize ed=1 & highest bi_l2r score)
    raw_negs = []
    for c in rec.get("cands", []):
        if c.get("is_gold"):
            continue
        ids = [int(t) for t in c["ids"]]
        if not ids:
            continue
        canon = safe_standardize_v3(tok.decode(ids))
        if canon in seen_canon:
            continue
        seen_canon.add(canon)
        ed = int(c.get("ed", levenshtein_distance(ids, gold_ids)))
        raw_negs.append((ids, ed, float(c.get("bi_l2r", -10.0))))

    # Separate hardest ed=1 & strongest unrestricted negative (Astra + Neon consensus)
    raw_negs_by_score = sorted(raw_negs, key=lambda x: -x[2])
    raw_negs_ed1 = [x for x in raw_negs_by_score if x[1] == 1]
    chosen_negs: list[tuple[list[int], int]] = []
    chosen_set: set[tuple[int, ...]] = set()

    # Always include top-1 unrestricted wrong + up to 2 hardest ed=1 rivals
    for src_list, cap in ((raw_negs_by_score[:1], 1), (raw_negs_ed1, 2), (raw_negs_by_score, k_max - 1)):
        for ids, ed, _ in src_list:
            key = tuple(ids)
            if key in chosen_set:
                continue
            chosen_set.add(key)
            chosen_negs.append((ids, ed))
            if len(chosen_negs) >= min(cap + len(chosen_set) - 1, k_max - 1):
                pass
            if len(chosen_negs) >= k_max - 1:
                break
        if len(chosen_negs) >= k_max - 1:
            break

    # 2. Mix in 1-2 fresh targeted confusion-aware negatives (case, repeated_same_sub, Greek, named-op, scope)
    n_targ = max_target_negs if is_train else 1
    targ_negs = generate_targeted_negatives(
        gold_ids, tok, rng, num_negatives=n_targ, exclude_canonical=seen_canon,
    )
    # Keep up to (k_max - 1 - len(targ_negs)) mined negatives + targeted negatives
    n_keep_mined = max(1, (k_max - 1) - len(targ_negs))
    final_negs: list[tuple[list[int], int]] = chosen_negs[:n_keep_mined]
    for tn in targ_negs:
        if len(final_negs) < k_max - 1:
            final_negs.append((tn, levenshtein_distance(tn, gold_ids)))
    # Top up from remaining mined negatives if space left
    for ids, ed in chosen_negs[n_keep_mined:]:
        if len(final_negs) >= k_max - 1:
            break
        final_negs.append((ids, ed))

    if not final_negs:
        return None

    # Assemble [gold, *negs] -> record hardest_neg before shuffling -> uniform shuffle
    entries: list[tuple[list[int], int, bool, bool]] = [(gold_ids, 0, True, False)]
    for i_n, (n_ids, n_ed) in enumerate(final_negs):
        entries.append((n_ids, n_ed, False, i_n == 0))
    rng.shuffle(entries)

    gold_idx = next(i for i, e in enumerate(entries) if e[2])
    anchor_idx = 0  # DiffBeamVerifierV3 is strictly permutation-equivariant across K

    seqs = [e[0] for e in entries]
    eds = [float(e[1]) for e in entries]
    diff_roles = compute_group_diff_roles(seqs, anchor_idx=anchor_idx)
    tok_targets = [compute_token_match_targets(s, gold_ids) for s in seqs]

    return {
        "seqs": seqs,
        "eds": eds,
        "diff_roles": diff_roles,
        "tok_targets": tok_targets,
        "gold_idx": gold_idx,
        "anchor_idx": anchor_idx,
    }


def _collate_verifier_batch(
    items: list[dict[str, Any]],
    pad_id: int,
    k_max: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Collate encoder inputs + padded `[B, K, L]` verifier candidate tensors."""
    enc_batch = collate_v3_batch([it["sample"] for it in items], pad_id=pad_id, static_buckets=False)
    enc_inputs = {
        k: (enc_batch[k].to(device, non_blocking=True) if isinstance(enc_batch[k], torch.Tensor) else None)
        for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
    }

    bsz = len(items)
    max_l = max(len(s) for it in items for s in it["group"]["seqs"])
    cand_ids = torch.full((bsz, k_max, max_l), pad_id, dtype=torch.long)
    cand_pad = torch.ones((bsz, k_max, max_l), dtype=torch.bool)
    diff_roles = torch.zeros((bsz, k_max, max_l), dtype=torch.long)
    tok_targets = torch.zeros((bsz, k_max, max_l), dtype=torch.float32)
    cand_mask = torch.ones((bsz, k_max), dtype=torch.bool)
    cand_eds = torch.zeros((bsz, k_max), dtype=torch.float32)
    gold_idx = torch.zeros((bsz,), dtype=torch.long)
    anchor_idx = torch.zeros((bsz,), dtype=torch.long)

    for bi, it in enumerate(items):
        g = it["group"]
        gold_idx[bi] = g["gold_idx"]
        anchor_idx[bi] = g["anchor_idx"]
        for ki, (s, r, t, ed) in enumerate(zip(g["seqs"], g["diff_roles"], g["tok_targets"], g["eds"])):
            L = len(s)
            cand_ids[bi, ki, :L] = torch.tensor(s, dtype=torch.long)
            cand_pad[bi, ki, :L] = False
            diff_roles[bi, ki, :L] = torch.tensor(r, dtype=torch.long)
            tok_targets[bi, ki, :L] = torch.tensor(t, dtype=torch.float32)
            cand_mask[bi, ki] = False
            cand_eds[bi, ki] = ed

    ver_inputs = {
        "cand_ids": cand_ids.to(device, non_blocking=True),
        "cand_pad_mask": cand_pad.to(device, non_blocking=True),
        "diff_roles": diff_roles.to(device, non_blocking=True),
        "tok_match_targets": tok_targets.to(device, non_blocking=True),
        "cand_mask": cand_mask.to(device, non_blocking=True),
        "cand_eds": cand_eds.to(device, non_blocking=True),
        "gold_idx": gold_idx.to(device, non_blocking=True),
        "anchor_idx": anchor_idx.to(device, non_blocking=True),
    }
    return enc_inputs, ver_inputs


def _iter_indexed_batches(
    shards: list[Path],
    index_map: dict[str, dict[str, list[dict[str, Any]]]],
    tok,
    ink_cfg: InkPreprocessV2Config,
    augment: AugmentV3Config | None,
    *,
    batch_size: int,
    k_max: int,
    epoch: int,
    seed: int,
    is_train: bool,
):
    """Stream tar shards matching `index_map`, shuffle inside a local buffer, and yield microbatches."""
    py_rng = random.Random(seed + epoch * 10007)
    np_rng = np.random.default_rng(seed + epoch * 10007)
    shard_order = [p for p in shards if p.name in index_map]
    if is_train:
        py_rng.shuffle(shard_order)

    buf: list[dict[str, Any]] = []
    buf_cap = batch_size * 16 if is_train else batch_size * 2

    for shard_path in shard_order:
        key_map = index_map[shard_path.name]
        for rec in iter_shard(shard_path):
            matched = key_map.get(rec["key"])
            if not matched:
                continue
            for mrec in matched:
                sample = _decode_v3_record(
                    rec,
                    tok,
                    ink_cfg,
                    need_vision=True,
                    need_strokes=True,
                    rng=np_rng if (is_train and augment is not None) else None,
                    augment=augment if is_train else None,
                    max_seq_tokens=MAX_SEQ_TOKENS_V3,
                    drop_unk=True,
                    drop_overflow=True,
                )
                if sample is None:
                    continue
                group = _build_candidate_group(mrec, tok, py_rng, k_max=k_max, is_train=is_train)
                if group is None:
                    continue
                buf.append({"sample": sample, "group": group})
                if len(buf) >= buf_cap:
                    if is_train:
                        py_rng.shuffle(buf)
                    while len(buf) >= batch_size:
                        yield buf[:batch_size]
                        del buf[:batch_size]

    if buf:
        if is_train:
            py_rng.shuffle(buf)
        while len(buf) >= batch_size:
            yield buf[:batch_size]
            del buf[:batch_size]
        if buf and not is_train:
            yield buf


def _prefetch_batches(gen, maxsize: int = 4):
    """Overlap CPU tar-shard decoding & ink augmentation with GPU forward/backward."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    sentinel = object()
    err_box: list[BaseException] = []

    def _worker() -> None:
        try:
            for item in gen:
                q.put(item)
        except BaseException as exc:
            err_box.append(exc)
        finally:
            q.put(sentinel)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item
    t.join()
    if err_box:
        raise err_box[0]


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        pe.mul_(decay).add_(p, alpha=1.0 - decay)
    for be, b in zip(ema_model.buffers(), model.buffers()):
        be.copy_(b)


@torch.inference_mode()
def _eval_internal_dev(
    base_model,
    verifier: DiffBeamVerifierV3,
    shards: list[Path],
    dev_idx: dict[str, dict[str, list[dict[str, Any]]]],
    tok,
    ink_cfg: InkPreprocessV2Config,
    device: torch.device,
    *,
    batch_size: int,
    k_max: int,
) -> dict[str, float]:
    verifier.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    tot_loss = tot_acc = tot_n = 0.0
    for items in _iter_indexed_batches(
        shards, dev_idx, tok, ink_cfg, None,
        batch_size=batch_size, k_max=k_max, epoch=0, seed=999, is_train=False,
    ):
        enc_in, ver_in = _collate_verifier_batch(items, tok.pad_id, k_max, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem_bi, mask_bi, aux = base_model.encode(**enc_in, modality_mode="auto")
            out = verifier(
                mem_bi=mem_bi, mask_bi=mask_bi,
                stroke_mem=aux["stroke_mem"], vision_mem=aux["vision_mem"],
                cand_ids=ver_in["cand_ids"], cand_pad_mask=ver_in["cand_pad_mask"],
                diff_roles=ver_in["diff_roles"], cand_mask=ver_in["cand_mask"],
                anchor_idx=ver_in["anchor_idx"],
            )
            loss, m = compute_verifier_loss(
                out["scores"], out["aux_tok_logits"],
                gold_idx=ver_in["gold_idx"], cand_mask=ver_in["cand_mask"],
                cand_eds=ver_in["cand_eds"], diff_roles=ver_in["diff_roles"],
                cand_pad_mask=ver_in["cand_pad_mask"], tok_match_targets=ver_in["tok_match_targets"],
            )
        bsz = len(items)
        tot_loss += m["loss"] * bsz
        tot_acc += m["group_acc"] * bsz
        tot_n += bsz
    return {"dev_loss": tot_loss / max(tot_n, 1.0), "dev_group_acc": tot_acc / max(tot_n, 1.0), "dev_n": tot_n}


def main() -> None:
    p = argparse.ArgumentParser(description="Train DiffBeamVerifierV3 over frozen InkTeX v3 encoder.")
    p.add_argument("--base-checkpoint", type=Path, required=True)
    p.add_argument("--mined-jsonl", type=Path, required=True)
    p.add_argument("--shards-root", type=Path, required=True)
    p.add_argument("--val-cache", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-steps", type=int, default=0, help=">0 for short smoke test")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # 1. Load frozen base encoder (`soup_top3.pt`)
    base_model, tok, base_meta = load_v3_checkpoint(args.base_checkpoint, device=device)
    base_model.eval()
    for param in base_model.parameters():
        param.requires_grad_(False)
    print(f"[ver] Loaded frozen base {args.base_checkpoint} on {device}", flush=True)

    # 2. Load mined index
    train_idx, dev_idx, idx_counts = _load_mined_index(args.mined_jsonl)
    shards = resolve_v3_shards(args.shards_root, "train_online_human")
    print(f"[ver] Indexed mined JSONL: train={idx_counts['train']:,}, dev={idx_counts['dev']:,} across {len(shards)} shards", flush=True)

    # 3. Build DiffBeamVerifierV3 + EMA + Optimizer
    cfg = DiffVerifierConfig(vocab_size=len(tok.tokens))
    verifier = DiffBeamVerifierV3(cfg, frozen_decoder_emb=base_model.decoder.token_embedding.weight).to(device)
    ema_verifier = copy.deepcopy(verifier).eval()
    for param in ema_verifier.parameters():
        param.requires_grad_(False)
    print(f"[ver] DiffBeamVerifierV3 trainable params: {verifier.parameter_count():,} ({verifier.parameter_count()/1e6:.2f}M)", flush=True)

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, idx_counts["train"] // eff_bs)
    total_steps = args.max_steps if args.max_steps > 0 else max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(20, int(0.05 * total_steps))

    decay_params = [p for n, p in verifier.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for n, p in verifier.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    start_epoch = 0
    global_step = 0
    best_oof_avg = -1.0
    rec_path = args.output_dir / "recovery.pt"
    if args.resume and rec_path.exists():
        ck = torch.load(rec_path, map_location="cpu", weights_only=False)
        verifier.load_state_dict(ck["model_state_dict"])
        ema_verifier.load_state_dict(ck["ema_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0))
        global_step = int(ck.get("global_step", 0))
        best_oof_avg = float(ck.get("best_oof_avg", -1.0))
        print(f"[ver] Resumed from {rec_path}: epoch={start_epoch}, step={global_step}, best_oof_avg={best_oof_avg*100:.2f}%", flush=True)

    # 4. Preload locked val cache + raw val rows once for fast per-epoch nested OOF checks
    val_cache = torch.load(args.val_cache, map_location="cpu", weights_only=False)
    precomputed_b5c = {
        ds: [_cache_b5c_features(r) for r in val_cache[ds]]
        for ds in ("val_crohme", "val_mw")
    }
    cached_val_rows = {
        ds: {r["id"]: r for r in load_locked_val_v3(args.shards_root, ds, tok, need_vision=True, need_strokes=True)}
        for ds in ("val_crohme", "val_mw")
    }

    ink_cfg = InkPreprocessV2Config()
    aug = _train_augment()

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        verifier.train()
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        run_loss = run_ce = run_bt = run_aux = run_acc = 0.0
        log_cnt = 0
        t_ep = time.time()

        for items in _prefetch_batches(
            _iter_indexed_batches(
                shards, train_idx, tok, ink_cfg, aug,
                batch_size=args.batch_size, k_max=args.k_max,
                epoch=epoch, seed=args.seed, is_train=True,
            ),
            maxsize=4,
        ):
            enc_in, ver_in = _collate_verifier_batch(items, tok.pad_id, args.k_max, device)
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                mem_bi, mask_bi, aux = base_model.encode(**enc_in, modality_mode="auto")
            mem_bi = mem_bi.detach()
            stroke_mem = aux["stroke_mem"].detach() if aux["stroke_mem"] is not None else None
            vision_mem = aux["vision_mem"].detach() if aux["vision_mem"] is not None else None

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = verifier(
                    mem_bi=mem_bi, mask_bi=mask_bi,
                    stroke_mem=stroke_mem, vision_mem=vision_mem,
                    cand_ids=ver_in["cand_ids"], cand_pad_mask=ver_in["cand_pad_mask"],
                    diff_roles=ver_in["diff_roles"], cand_mask=ver_in["cand_mask"],
                    anchor_idx=ver_in["anchor_idx"],
                )
                loss, m = compute_verifier_loss(
                    out["scores"], out["aux_tok_logits"],
                    gold_idx=ver_in["gold_idx"], cand_mask=ver_in["cand_mask"],
                    cand_eds=ver_in["cand_eds"], diff_roles=ver_in["diff_roles"],
                    cand_pad_mask=ver_in["cand_pad_mask"], tok_match_targets=ver_in["tok_match_targets"],
                )
            (loss / args.grad_accum).backward()
            run_loss += m["loss"]
            run_ce += m["loss_ce"]
            run_bt += m["loss_bt"]
            run_aux += m["loss_aux"]
            run_acc += m["group_acc"]
            log_cnt += 1
            micro += 1

            if micro % args.grad_accum == 0:
                lr = _lr_for_step(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                _update_ema(ema_verifier, verifier, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))
                global_step += 1

                if global_step % 50 == 0 or global_step <= 5:
                    vram_gb = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
                    el = max(time.time() - t_ep, 1e-3)
                    ex_s = (micro * args.batch_size) / el
                    print(
                        f"[ver] ep={epoch+1}/{args.epochs} step={global_step}/{total_steps} lr={lr:.2e} "
                        f"loss={run_loss/log_cnt:.4f} (ce={run_ce/log_cnt:.3f} bt={run_bt/log_cnt:.3f} aux={run_aux/log_cnt:.3f}) "
                        f"acc={run_acc/log_cnt*100:.1f}% | {ex_s:.1f} ex/s | peak_vram={vram_gb:.2f}GB",
                        flush=True,
                    )
                    run_loss = run_ce = run_bt = run_aux = run_acc = 0.0
                    log_cnt = 0

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        # Flush leftover microbatch if any
        if micro % args.grad_accum != 0 and (args.max_steps == 0 or global_step < args.max_steps):
            lr = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            _update_ema(ema_verifier, verifier, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))
            global_step += 1

        # Evaluate EMA verifier on internal dev + locked val nested OOF
        dev_m = _eval_internal_dev(
            base_model, ema_verifier, shards, dev_idx, tok, ink_cfg, device,
            batch_size=args.batch_size, k_max=args.k_max,
        )
        scored = score_verifier_on_locked_val(
            base_model, ema_verifier, tok, val_cache, args.shards_root, device,
            top_k=args.k_max, batch_size=args.batch_size,
            precomputed_b5c=precomputed_b5c, cached_val_rows=cached_val_rows,
        )
        oof_report = run_nested_oof_report(scored, val_cache)
        full_oof_avg = oof_report["full_union"]["oof_avg"]
        print(
            f"\n=== Epoch {epoch+1} Summary (step={global_step}, elapsed={(time.time()-t_start)/60:.1f}m) ===\n"
            f"Internal dev (n={int(dev_m['dev_n'])}): loss={dev_m['dev_loss']:.4f}, group_acc={dev_m['dev_group_acc']*100:.2f}%\n"
            f"{format_oof_summary(oof_report)}\n",
            flush=True,
        )

        payload = {
            "config": cfg.to_dict(),
            "model_state_dict": verifier.state_dict(),
            "ema_state_dict": ema_verifier.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1,
            "global_step": global_step,
            "best_oof_avg": max(best_oof_avg, full_oof_avg),
            "dev_metrics": dev_m,
            "oof_report": oof_report,
            "base_checkpoint": str(args.base_checkpoint),
        }
        torch.save(payload, rec_path)
        torch.save(
            {k: v for k, v in payload.items() if k != "optimizer_state_dict"},
            args.output_dir / f"epoch_{epoch+1}.pt",
        )
        if full_oof_avg > best_oof_avg:
            best_oof_avg = full_oof_avg
            torch.save(
                {k: v for k, v in payload.items() if k != "optimizer_state_dict"},
                args.output_dir / "best.pt",
            )
            (args.output_dir / "best_oof_report.json").write_text(json.dumps(oof_report, indent=2), encoding="utf-8")
            print(f"[ver] New best EMA checkpoint saved! full_union OOF avg = {best_oof_avg*100:.2f}%", flush=True)

        if args.max_steps > 0 and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
