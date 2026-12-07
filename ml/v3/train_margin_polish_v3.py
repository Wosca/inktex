"""Phase 2B: KL-Anchored Bounded Listwise Margin Polish on `soup_top3.pt`.

Implements the converged Astra + Neon preference-polish recipe:
  - Reuses the exact `mined_hard_negs.jsonl` produced by `v3.mine_hard_negatives_v3`.
  - Freezes vision encoder, stroke encoder, fusion, token embeddings, and lower 4 decoder layers;
    updates ONLY the upper 2 decoder layers (`decoder.layers[4:]`) and `decoder.norm` with
    dropout disabled for deterministic reference-KL matching.
  - Objective (averaged over L2R and R2L, sampling memory 50% bimodal / 30% vision / 20% stroke):
        L = L_NLL(gold) + lambda_rank * L_rank(margin=0.5, tau=0.5) + lambda_kl * KL(p_soup || p_theta)
    where L_rank is EXACTLY ZERO once gold beats every negative by 0.5 nat (preventing over-sharpening
    and preserving B5c cross-modal calibration & early-exit scale).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.bimodal_shards import iter_shard
from v2.ink_preprocess import InkPreprocessV2Config

from .mine_hard_negatives_v3 import _mild_mining_augment
from .model_v3 import InkTeXV3Model, load_v3_checkpoint
from .shards_v3 import (
    _decode_v3_record,
    collate_v3_batch,
    resolve_v3_shards,
)
from .tokenizer_v3 import MAX_SEQ_TOKENS_V3, safe_standardize_v3
from .verifier_v3 import generate_targeted_negatives, levenshtein_distance


def _select_competitors(
    rec: dict[str, Any],
    tok,
    rng: random.Random,
    *,
    max_negs: int = 3,
) -> list[list[int]]:
    """Pick up to 3 distinct wrong classes: top-1 wrong, hardest ed=1, strongest remaining rival."""
    gold_ids = [int(t) for t in rec["gold_ids"]]
    gold_canon = safe_standardize_v3(tok.decode(gold_ids))
    seen: set[str] = {gold_canon}

    wrongs: list[tuple[list[int], int, float]] = []
    for c in rec.get("cands", []):
        if c.get("is_gold"):
            continue
        ids = [int(t) for t in c["ids"]]
        if not ids:
            continue
        canon = safe_standardize_v3(tok.decode(ids))
        if canon in seen:
            continue
        seen.add(canon)
        ed = int(c.get("ed", levenshtein_distance(ids, gold_ids)))
        wrongs.append((ids, ed, float(c.get("bi_l2r", -10.0))))

    wrongs.sort(key=lambda x: -x[2])
    ed1 = [w for w in wrongs if w[1] == 1]

    selected: list[list[int]] = []
    sel_keys: set[tuple[int, ...]] = set()
    for pool in (wrongs[:1], ed1[:1], wrongs):
        for ids, _, _ in pool:
            k = tuple(ids)
            if k not in sel_keys:
                sel_keys.add(k)
                selected.append(ids)
                if len(selected) >= max_negs:
                    return selected

    if len(selected) < max_negs:
        targs = generate_targeted_negatives(gold_ids, tok, rng, num_negatives=max_negs - len(selected), exclude_canonical=seen)
        selected.extend(targs)
    return selected[:max_negs]


def _pack_sequences(
    seqs: list[list[int]],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    direction: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(seq_in, seq_tg, valid_mask)` for `[N, L_max+1]` L2R or R2L teacher forcing."""
    n = len(seqs)
    max_len = max((len(s) for s in seqs), default=0) + 1
    seq_in = torch.full((n, max_len), pad_id, dtype=torch.long, device=device)
    seq_tg = torch.full((n, max_len), pad_id, dtype=torch.long, device=device)
    valid = torch.zeros((n, max_len), dtype=torch.bool, device=device)
    for i, body in enumerate(seqs):
        ord_b = body if direction == "l2r" else list(reversed(body))
        L = len(ord_b)
        seq_in[i, 0] = bos_id
        if L > 0:
            t_b = torch.tensor(ord_b, dtype=torch.long, device=device)
            seq_in[i, 1 : L + 1] = t_b
            seq_tg[i, :L] = t_b
        seq_tg[i, L] = eos_id
        valid[i, : L + 1] = True
    return seq_in, seq_tg, valid


def _compute_directional_margin_kl_loss(
    student: InkTeXV3Model,
    ref_decoder: nn.Module,
    mem: torch.Tensor,           # [1, M, 512]
    mem_mask: torch.Tensor,      # [1, M]
    gold_ids: list[int],
    neg_ids_list: list[list[int]],
    *,
    direction: str,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    margin: float,
    rank_tau: float,
    lambda_rank: float,
    lambda_kl: float,
    replay_only: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable NLL + bounded log-mean-exp margin + full-vocab forward KL(p_ref || p_student)."""
    device = mem.device
    seqs = [gold_ids] if (replay_only or not neg_ids_list) else [gold_ids, *neg_ids_list]
    n_seq = len(seqs)
    seq_in, seq_tg, valid = _pack_sequences(seqs, bos_id, eos_id, pad_id, direction, device)
    pad_mask = ~valid
    mem_rep = mem.expand(n_seq, -1, -1)
    mm_rep = mem_mask.expand(n_seq, -1)

    # Student logits (differentiable!)
    s_logits = student.decoder(seq_in, mem_rep, mm_rep, token_padding_mask=pad_mask).float()
    s_logp = F.log_softmax(s_logits, dim=-1)

    # Frozen reference logits (no grad!)
    with torch.no_grad():
        r_logits = ref_decoder(seq_in, mem_rep, mm_rep, token_padding_mask=pad_mask).float()
        r_logp = F.log_softmax(r_logits, dim=-1)
        r_prob = r_logp.exp()

    # Token NLL on gold sequence (index 0)
    tok_lp = torch.gather(s_logp, 2, seq_tg.unsqueeze(-1)).squeeze(-1)  # [N, T]
    gold_valid = valid[0]
    loss_nll = -(tok_lp[0][gold_valid]).mean()

    # Full-vocab forward KL(p_ref || p_student) averaged per valid token across all prefixes
    kl_tok = (r_prob * (r_logp - s_logp)).sum(dim=-1)  # [N, T]
    loss_kl = kl_tok[valid].mean()

    # Bounded listwise margin rank loss (EXACTLY ZERO once gold beats every negative by `margin` nats!)
    if (not replay_only) and n_seq > 1:
        seq_sums = (tok_lp * valid.float()).sum(dim=-1)  # [N] raw sum including EOS
        g_score = seq_sums[0]
        neg_scores = seq_sums[1:]
        viol = F.relu(margin + neg_scores - g_score)
        loss_rank = rank_tau * (torch.logsumexp(viol / rank_tau, dim=0) - math.log(float(neg_scores.numel())))
        # Zero-shift so when all viol == 0, loss_rank == 0.0 exactly
        loss_rank = loss_rank - 0.0
        min_margin = float((g_score - neg_scores.max()).item())
    else:
        loss_rank = loss_nll.new_tensor(0.0)
        min_margin = 99.0

    total = loss_nll + lambda_rank * loss_rank + lambda_kl * loss_kl
    return total, {
        "loss": float(total.item()),
        "nll": float(loss_nll.item()),
        "rank": float(loss_rank.item()),
        "kl": float(loss_kl.item()),
        "min_margin": min_margin,
    }


def _disable_all_dropout(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if hasattr(m, "attn_drop"):
            m.attn_drop = 0.0


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        if p.requires_grad:
            pe.mul_(decay).add_(p, alpha=1.0 - decay)


def main() -> None:
    p = argparse.ArgumentParser(description="KL-Anchored Bounded Margin Polish on InkTeX v3 soup_top3.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mined-jsonl", type=Path, required=True)
    p.add_argument("--shards-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=750)
    p.add_argument("--eff-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--rank-tau", type=float, default=0.5)
    p.add_argument("--lambda-rank", type=float, default=0.15)
    p.add_argument("--lambda-kl", type=float, default=0.50)
    p.add_argument("--unfreeze-layers", type=int, default=2, help="Top N decoder layers to unfreeze")
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--no-aug", action="store_true", help="Disable mild coupled augmentation")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # 1. Load student + frozen reference decoder copy (dropout=0 for exact KL matching)
    student, tok, ckpt_meta = load_v3_checkpoint(args.checkpoint, device=device)
    _disable_all_dropout(student)
    ref_decoder = copy.deepcopy(student.decoder).eval().to(device)
    for param in ref_decoder.parameters():
        param.requires_grad_(False)

    # Freeze everything except top `unfreeze_layers` decoder layers + decoder.norm
    for param in student.parameters():
        param.requires_grad_(False)
    n_dec = len(student.decoder.layers)
    for li in range(n_dec - args.unfreeze_layers, n_dec):
        for param in student.decoder.layers[li].parameters():
            param.requires_grad_(True)
    for param in student.decoder.norm.parameters():
        param.requires_grad_(True)

    trainable = [p for p in student.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(
        f"[polish] Loaded {args.checkpoint} on {device} | trainable={n_train:,} ({n_train/1e6:.2f}M) "
        f"(top {args.unfreeze_layers} decoder layers + final norm)",
        flush=True,
    )

    ema_student = copy.deepcopy(student).eval()
    for param in ema_student.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))

    # 2. Index mined JSONL into hard (margin < 3.0 or wrong) vs easy/boundary buckets
    hard_map: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    easy_map: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    n_hard = n_easy = 0
    with args.mined_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("split", "train") != "train":
                continue
            wrongs = [c["bi_l2r"] for c in r.get("cands", []) if not c.get("is_gold")]
            best_w = max(wrongs) if wrongs else -99.0
            margin_gap = float(r.get("gold_bi_l2r", 0.0)) - best_w
            if margin_gap < 3.0:
                hard_map[r["shard"]][r["key"]].append(r)
                n_hard += 1
            else:
                easy_map[r["shard"]][r["key"]].append(r)
                n_easy += 1
    print(f"[polish] Mined train pool: hard/close={n_hard:,}, confident={n_easy:,}", flush=True)

    global_step = 0
    rec_path = args.output_dir / "recovery.pt"
    if args.resume and rec_path.exists():
        ck = torch.load(rec_path, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model_state_dict"])
        ema_student.load_state_dict(ck["ema_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        global_step = int(ck.get("step", 0))
        print(f"[polish] Resumed from {rec_path} at step {global_step}", flush=True)

    shards = resolve_v3_shards(args.shards_root, "train_online_human")
    ink_cfg = InkPreprocessV2Config()
    aug = None if args.no_aug else _mild_mining_augment()
    rng = random.Random(args.seed + global_step)
    np_rng = np.random.default_rng(args.seed + global_step)

    def _lr_for_step(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def _sample_stream():
        ep = 0
        while True:
            ep += 1
            order = list(shards)
            rng.shuffle(order)
            for sp in order:
                hm = hard_map.get(sp.name, {})
                em = easy_map.get(sp.name, {})
                if not hm and not em:
                    continue
                for rec in iter_shard(sp):
                    k = rec["key"]
                    h_list = hm.get(k)
                    e_list = em.get(k)
                    if h_list:
                        for mr in h_list:
                            yield rec, mr, True
                    elif e_list and rng.random() < 0.35:
                        yield rec, e_list[0], False

    stream = _sample_stream()
    student.eval()  # encoders stay deterministic; gradients still flow through unfrozen decoder layers!
    optimizer.zero_grad(set_to_none=True)

    t0 = time.time()
    acc_loss = acc_nll = acc_rank = acc_kl = 0.0
    acc_cnt = 0
    accum = 0

    def _save_snapshot(tag: str, step: int) -> None:
        base_ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ema_sd = {k: v.detach().cpu() for k, v in ema_student.state_dict().items()}
        out_ck = {
            **base_ck,
            "model_state_dict": ema_sd,
            "ema_state_dict": ema_sd,
            "global_step": step,
            "step": step,
            "polish_config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        torch.save(out_ck, args.output_dir / f"{tag}.pt")
        torch.save(
            {
                "model_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                "ema_state_dict": ema_sd,
                "optimizer_state_dict": optimizer.state_dict(),
                "step": step,
            },
            rec_path,
        )

    while global_step < args.steps:
        rec, mrec, is_hard = next(stream)
        sample = _decode_v3_record(
            rec, tok, ink_cfg,
            need_vision=True, need_strokes=True,
            rng=np_rng if aug is not None else None,
            augment=aug,
            max_seq_tokens=MAX_SEQ_TOKENS_V3,
            drop_unk=True, drop_overflow=True,
        )
        if sample is None:
            continue

        batch = collate_v3_batch([sample], pad_id=tok.pad_id, static_buckets=False)
        enc_in = {
            k: (batch[k].to(device, non_blocking=True) if isinstance(batch[k], torch.Tensor) else None)
            for k in ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")
        }

        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem_bi, mask_bi, aux = student.encode(**enc_in, modality_mode="auto")

        # Sample one memory: 50% bimodal, 30% vision, 20% stroke (Astra recipe)
        u_m = rng.random()
        if u_m < 0.50:
            mem, mm = mem_bi.detach(), mask_bi
        elif u_m < 0.80 and aux["vision_mem"] is not None:
            mem, mm = aux["vision_mem"].detach(), aux["vision_mask"]
        elif aux["stroke_mem"] is not None:
            mem, mm = aux["stroke_mem"].detach(), aux["stroke_mask"]
        else:
            mem, mm = mem_bi.detach(), mask_bi

        # 25% pure NLL+KL replay on confident examples; hard/boundary get margin rank loss
        replay_only = (not is_hard) and (rng.random() < 0.50)
        gold_ids = [int(t) for t in mrec["gold_ids"]]
        negs = [] if replay_only else _select_competitors(mrec, tok, rng, max_negs=3)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            l_l2r, m_l2r = _compute_directional_margin_kl_loss(
                student, ref_decoder, mem, mm, gold_ids, negs,
                direction="l2r", bos_id=tok.bos_l2r_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
                margin=args.margin, rank_tau=args.rank_tau,
                lambda_rank=args.lambda_rank, lambda_kl=args.lambda_kl,
                replay_only=replay_only,
            )
            l_r2l, m_r2l = _compute_directional_margin_kl_loss(
                student, ref_decoder, mem, mm, gold_ids, negs,
                direction="r2l", bos_id=tok.bos_r2l_id, eos_id=tok.eos_id, pad_id=tok.pad_id,
                margin=args.margin, rank_tau=args.rank_tau,
                lambda_rank=args.lambda_rank, lambda_kl=args.lambda_kl,
                replay_only=replay_only,
            )
            loss = 0.5 * (l_l2r + l_r2l)

        (loss / args.eff_batch).backward()
        acc_loss += 0.5 * (m_l2r["loss"] + m_r2l["loss"])
        acc_nll += 0.5 * (m_l2r["nll"] + m_r2l["nll"])
        acc_rank += 0.5 * (m_l2r["rank"] + m_r2l["rank"])
        acc_kl += 0.5 * (m_l2r["kl"] + m_r2l["kl"])
        acc_cnt += 1
        accum += 1

        if accum >= args.eff_batch:
            lr = _lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            _update_ema(ema_student, student, min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step)))
            global_step += 1
            accum = 0

            if global_step % 25 == 0 or global_step <= 5:
                vram = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
                el = (time.time() - t0) / 60.0
                print(
                    f"[polish] step={global_step}/{args.steps} lr={lr:.2e} "
                    f"loss={acc_loss/acc_cnt:.4f} (nll={acc_nll/acc_cnt:.4f} rank={acc_rank/acc_cnt:.4f} kl={acc_kl/acc_cnt:.4f}) "
                    f"| vram={vram:.2f}GB | {el:.1f}m",
                    flush=True,
                )
                acc_loss = acc_nll = acc_rank = acc_kl = 0.0
                acc_cnt = 0

            if global_step % args.save_every == 0 or global_step == args.steps:
                _save_snapshot(f"polish_step{global_step}", global_step)
                print(f"[polish] Saved snapshot polish_step{global_step}.pt", flush=True)

    print(f"[polish] DONE {args.steps} steps in {(time.time()-t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
