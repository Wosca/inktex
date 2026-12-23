"""Phase 1 Trainer: Stage 1A Bidirectional LaTeX Math LM + Stage 1B Listwise Beam Reranker.

Runs smoothly on RTX 4070 Ti (12 GB) in bf16 + Flash SDPA:
  - Stage 1A: ~15-20 min (2 epochs over ~1.3M unique clean STEM + human math formulas, L2R+R2L)
              -> saves `lm_pretrained_best.pt` (zero synthetic-beam shift + InkTeX v4 decoder prior)
  - Stage 1B: ~15-20 min (listwise cross-candidate reranker over shuffled Top-5 HMER beam bundles)
              -> saves `reranker_best.pt` (permutation-equivariant, zero rank bias)

`--preset mini --teacher-lm lm_pretrained_best.pt --rerank-steps 0` distills Stage 1A into the ~8M parameter LM. Its checkpoint loads with
`load_latex_prior_v4`, so `v3.export_onnx_v3 --lm-checkpoint` takes it as is. The reranker head stays untrained.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.latex_prior_v4 import (  # noqa: E402
    LATEX_PRIOR_PRESETS,
    LatexPriorV4,
    LatexPriorV4Config,
    load_latex_prior_v4,
    pack_l2r_r2l_batch,
)


def lm_kd_loss(
    model: LatexPriorV4, teacher: LatexPriorV4, seq_ids: Tensor, sample_weights: Tensor | None, *, alpha: float, temperature: float
) -> Tensor:
    """`alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE` per target token, averaged exactly like `compute_lm_loss`."""
    x, y = seq_ids[:, :-1], seq_ids[:, 1:]
    with torch.no_grad():
        t_logp = F.log_softmax(teacher.forward_backbone(x)[1].float() / temperature, dim=-1)
    logits = model.forward_backbone(x)[1].float()
    kl = F.kl_div(F.log_softmax(logits / temperature, dim=-1), t_logp, reduction="none", log_target=True).sum(-1) * temperature**2
    ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    valid = (y != model.cfg.pad_id).float()
    tok_loss = (alpha * kl + (1.0 - alpha) * ce) * valid
    if sample_weights is None:
        return tok_loss.sum() / valid.sum().clamp_min(1.0)
    w = sample_weights.to(tok_loss.dtype)
    return (tok_loss.sum(1) / valid.sum(1).clamp_min(1.0) * w).sum() / w.sum().clamp_min(1e-6)


def rerank_batch_loss(
    model: LatexPriorV4, l2r: Tensor, r2l: Tensor, group_sizes: list[int], winners: Tensor, lm_anchor: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Listwise CE + `lm_anchor` x bidirectional LM loss on each group's winner -> `(loss, loss_rr, loss_anc, logits)`.

    Winners are already in the candidate batch, so the anchor reuses that forward pass instead of encoding them again:
    mean winner token NLL = -sum(sum_lp) / sum(lengths), which is `compute_lm_loss` on the winners (padding is causal-safe).
    """
    logits, pad_mask, stats = model.score_candidate_groups(l2r, r2l, group_sizes)
    loss_rr = F.cross_entropy(logits.float().masked_fill(pad_mask, -1e9), winners)
    if lm_anchor > 0.0:
        starts = torch.as_tensor(np.r_[0, np.cumsum(group_sizes)[:-1]], dtype=torch.long, device=winners.device)
        flat_win = starts + winners
        n_tok = stats["lengths"][flat_win].sum()
        loss_anc = -0.5 * (stats["lm_l2r_sum"][flat_win].sum() + stats["lm_r2l_sum"][flat_win].sum()) / n_tok
    else:
        loss_anc = logits.new_zeros((), dtype=torch.float32)
    return loss_rr + lm_anchor * loss_anc, loss_rr, loss_anc, logits


class RaggedTokenArray:
    def __init__(self, data_dir: Path, prefix: str) -> None:
        self.tokens = np.load(data_dir / f"{prefix}_tokens.npy")
        self.offsets = np.load(data_dir / f"{prefix}_offsets.npy")
        w_path = data_dir / f"{prefix}_weights.npy"
        self.weights = np.load(w_path) if w_path.is_file() else None
        self.lengths = (self.offsets[1:] - self.offsets[:-1]).astype(np.int32)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def get_seq(self, idx: int) -> np.ndarray:
        a, b = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return self.tokens[a:b]


class RerankGroupDataset:
    def __init__(self, data_dir: Path, split: str) -> None:
        self.cands = RaggedTokenArray(data_dir, f"rerank_{split}_cands")
        self.group_sizes = np.load(data_dir / f"rerank_{split}_group_sizes.npy")
        self.winners = np.load(data_dir / f"rerank_{split}_winners.npy")
        self.group_offsets = np.zeros(len(self.group_sizes) + 1, dtype=np.int64)
        np.cumsum(self.group_sizes, out=self.group_offsets[1:])

    def __len__(self) -> int:
        return len(self.group_sizes)

    def get_group(self, g_idx: int) -> tuple[list[np.ndarray], int]:
        a, b = int(self.group_offsets[g_idx]), int(self.group_offsets[g_idx + 1])
        return [self.cands.get_seq(i) for i in range(a, b)], int(self.winners[g_idx])


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * max(1e-3, (step + 1) / max(1, warmup_steps))
    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def update_ema(ema_model: LatexPriorV4, model: LatexPriorV4, decay: float) -> None:
    for pe, pm in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)


@torch.inference_mode()
def eval_lm_dev(
    model: LatexPriorV4,
    dev_arr: RaggedTokenArray,
    device: torch.device,
    *,
    batch_size: int = 256,
    max_samples: int = 8000,
) -> dict[str, float]:
    model.eval()
    n = min(len(dev_arr), max_samples)
    l2r_loss_sum = r2l_loss_sum = 0.0
    tok_count = 0
    use_amp = device.type == "cuda"
    for s in range(0, n, batch_size):
        idxs = range(s, min(s + batch_size, n))
        bodies = [dev_arr.get_seq(i).tolist() for i in idxs]
        l2r, r2l = pack_l2r_r2l_batch(bodies, max_seq_len=model.cfg.max_seq_len)
        l2r, r2l = l2r.to(device, non_blocking=True), r2l.to(device, non_blocking=True)
        valid_toks = int((l2r[:, 1:] != model.cfg.pad_id).sum().item())
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            l1 = float(model.compute_lm_loss(l2r).item())
            l2 = float(model.compute_lm_loss(r2l).item())
        l2r_loss_sum += l1 * valid_toks
        r2l_loss_sum += l2 * valid_toks
        tok_count += valid_toks
    l2r_ce = l2r_loss_sum / max(1, tok_count)
    r2l_ce = r2l_loss_sum / max(1, tok_count)
    return {
        "dev_l2r_ce": round(l2r_ce, 4),
        "dev_r2l_ce": round(r2l_ce, 4),
        "dev_avg_ce": round(0.5 * (l2r_ce + r2l_ce), 4),
        "dev_ppl": round(math.exp(min(20.0, 0.5 * (l2r_ce + r2l_ce))), 3),
    }


@torch.inference_mode()
def eval_rerank_dev(
    model: LatexPriorV4,
    dev_ds: RerankGroupDataset,
    device: torch.device,
    *,
    batch_groups: int = 48,
    max_groups: int = 4000,
) -> dict[str, float]:
    model.eval()
    n = min(len(dev_ds), max_groups)
    lm_hits = list_hits = total = 0
    loss_sum = 0.0
    use_amp = device.type == "cuda"
    for s in range(0, n, batch_groups):
        e = min(s + batch_groups, n)
        flat_bodies: list[list[int]] = []
        gsizes: list[int] = []
        winners: list[int] = []
        for gi in range(s, e):
            cands, win = dev_ds.get_group(gi)
            flat_bodies.extend(c.tolist() for c in cands)
            gsizes.append(len(cands))
            winners.append(win)
        l2r, r2l = pack_l2r_r2l_batch(flat_bodies, max_seq_len=model.cfg.max_seq_len)
        l2r, r2l = l2r.to(device, non_blocking=True), r2l.to(device, non_blocking=True)
        w_t = torch.tensor(winners, dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, pad_mask, flat_stats = model.score_candidate_groups(l2r, r2l, gsizes)
            loss_sum += float(F.cross_entropy(logits.float().masked_fill(pad_mask, -1e9), w_t).item()) * len(winners)

        pred_list = logits.argmax(dim=-1).cpu().tolist()
        lm_sum = (0.5 * (flat_stats["lm_l2r_sum"] + flat_stats["lm_r2l_sum"])).cpu().tolist()
        pos = 0
        for g_i, k in enumerate(gsizes):
            grp_lm = lm_sum[pos : pos + k]
            pos += k
            lm_pred = int(np.argmax(grp_lm))
            lm_hits += int(lm_pred == winners[g_i])
            list_hits += int(pred_list[g_i] == winners[g_i])
            total += 1
    return {
        "dev_rr_loss": round(loss_sum / max(1, total), 4),
        "dev_lm_top1": round(lm_hits / max(1, total), 4),
        "dev_listwise_top1": round(list_hits / max(1, total), 4),
        "dev_groups": total,
    }


def make_length_bucketed_batches(
    lengths: np.ndarray,
    max_batch_size: int,
    rng: np.random.Generator,
    max_tokens_per_dir: int = 8192,
) -> list[np.ndarray]:
    """Mega-batch sort by length with dynamic token-budget capping (prevents Windows WDDM VRAM spillover)."""
    n = len(lengths)
    perm = rng.permutation(n)
    mega = max_batch_size * 48
    batches: list[np.ndarray] = []
    for s in range(0, n, mega):
        chunk = perm[s : s + mega]
        chunk = chunk[np.argsort(lengths[chunk])]
        cur: list[int] = []
        cur_max = 0
        for idx in chunk:
            L = int(lengths[idx]) + 2
            new_max = max(cur_max, L)
            if cur and (len(cur) >= max_batch_size or new_max * (len(cur) + 1) > max_tokens_per_dir):
                batches.append(np.asarray(cur, dtype=np.int64))
                cur = [int(idx)]
                cur_max = L
            else:
                cur.append(int(idx))
                cur_max = new_max
        if len(cur) >= 4:
            batches.append(np.asarray(cur, dtype=np.int64))
    rng.shuffle(batches)
    return batches


def save_ckpt(path: Path, model: LatexPriorV4, cfg: LatexPriorV4Config, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "inktex-latex-prior-v4",
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "meta": meta,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 Bidirectional LaTeX Math Prior + Listwise Beam Reranker")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(LATEX_PRIOR_PRESETS), default="base")
    for name in ("d-model", "n-layers", "n-heads", "d-ff"):
        parser.add_argument(f"--{name}", type=int, default=None, help="override the preset")
    parser.add_argument("--teacher-lm", type=Path, default=None, help="distill Stage 1A from this LatexPriorV4 checkpoint")
    parser.add_argument("--kd-alpha", type=float, default=0.7)
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--lm-epochs", type=int, default=2)
    parser.add_argument("--lm-max-steps", type=int, default=0, help="Optional cap on Stage 1A steps (0=full epochs)")
    parser.add_argument("--lm-batch-size", type=int, default=128)
    parser.add_argument("--lm-max-tokens", type=int, default=8192)
    parser.add_argument("--lm-lr", type=float, default=6.0e-4)
    parser.add_argument("--rerank-steps", type=int, default=12000)
    parser.add_argument("--rerank-batch-groups", type=int, default=24)
    parser.add_argument("--rerank-head-lr", type=float, default=3.0e-4)
    parser.add_argument("--rerank-backbone-lr", type=float, default=4.0e-5)
    parser.add_argument("--rerank-lm-anchor", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--skip-lm", action="store_true")
    parser.add_argument("--init-lm", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
    vocab_size = int(summary["vocab_size"])

    sizes = {k: getattr(args, k) for k in ("d_model", "n_layers", "n_heads", "d_ff") if getattr(args, k) is not None}
    cfg = LatexPriorV4Config(vocab_size=vocab_size, **{**LATEX_PRIOR_PRESETS[args.preset], **sizes})
    model = LatexPriorV4(cfg).to(device)
    if args.init_lm and args.init_lm.is_file():
        ck = torch.load(args.init_lm, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        print(f"[phase1] Loaded initial weights from {args.init_lm}", flush=True)

    teacher = None
    if args.teacher_lm is not None:
        teacher = load_latex_prior_v4(args.teacher_lm, device)[0].requires_grad_(False)
        if teacher.cfg.vocab_size != vocab_size:
            raise ValueError(f"The teacher LM has {teacher.cfg.vocab_size} tokens, the data {vocab_size}")

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    print(
        f"[phase1] LatexPriorV4 ({model.parameter_count()/1e6:.2f}M params) on {device} | "
        f"vocab={vocab_size} d={cfg.d_model} L={cfg.n_layers}",
        flush=True,
    )

    lm_train = RaggedTokenArray(args.data_dir, "lm_train")
    lm_dev = RaggedTokenArray(args.data_dir, "lm_dev")
    rr_train = RerankGroupDataset(args.data_dir, "train")
    rr_dev = RerankGroupDataset(args.data_dir, "dev")
    print(
        f"[phase1] Loaded arrays: lm_train={len(lm_train):,} lm_dev={len(lm_dev):,} | "
        f"rr_train={len(rr_train):,} rr_dev={len(rr_dev):,}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    log_path = args.out_dir / "train_metrics.jsonl"
    use_amp = device.type == "cuda"

    # ===================== STAGE 1A: Bidirectional Generative LM =====================
    lm_best_path = args.out_dir / "lm_pretrained_best.pt"
    if not args.skip_lm and args.lm_epochs > 0:
        first_batches = make_length_bucketed_batches(lm_train.lengths, args.lm_batch_size, rng, max_tokens_per_dir=args.lm_max_tokens)
        est_steps_per_epoch = max(1, len(first_batches))
        total_lm_steps = args.lm_max_steps if args.lm_max_steps > 0 else (est_steps_per_epoch * args.lm_epochs)
        warmup_lm = min(500, max(20, total_lm_steps // 15))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lm_lr, betas=(0.9, 0.95), weight_decay=0.05)

        best_ce = 1e9
        step = 0
        t0 = time.perf_counter()
        loss_acc = 0.0
        toks_acc = 0

        print(f"[stage1a] Starting Bidirectional LM pretrain: target_steps={total_lm_steps:,} (max_bs={args.lm_batch_size}, max_tok={args.lm_max_tokens})", flush=True)
        for ep in range(args.lm_epochs):
            batches = first_batches if ep == 0 else make_length_bucketed_batches(lm_train.lengths, args.lm_batch_size, rng, max_tokens_per_dir=args.lm_max_tokens)
            for idxs in batches:
                if step >= total_lm_steps:
                    break
                lr = cosine_lr(step, total_lm_steps, warmup_lm, args.lm_lr, min_ratio=0.05)
                for pg in opt.param_groups:
                    pg["lr"] = lr

                bodies = [lm_train.get_seq(int(i)) for i in idxs]
                w_np = lm_train.weights[idxs] if lm_train.weights is not None else None
                l2r, r2l = pack_l2r_r2l_batch(bodies, max_seq_len=cfg.max_seq_len)
                both = torch.cat([l2r, r2l], dim=0).to(device, non_blocking=True)
                w_t = torch.from_numpy(np.concatenate([w_np, w_np])).to(device, non_blocking=True) if w_np is not None else None

                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    if teacher is None:
                        loss = model.compute_lm_loss(both, w_t)
                    else:
                        loss = lm_kd_loss(model, teacher, both, w_t, alpha=args.kd_alpha, temperature=args.kd_temperature)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema_model, model, 0.998 if step > 200 else 0.98)

                step += 1
                loss_acc += float(loss.item())
                toks_acc += int((l2r != cfg.pad_id).sum().item()) * 2

                if step % 200 == 0 or step == total_lm_steps:
                    dt = max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[stage1a] ep={ep+1} step={step:,}/{total_lm_steps:,} | "
                        f"loss={loss_acc/min(200, step):.4f} | lr={lr:.2e} | {toks_acc/dt/1e3:.1f}k tok/s",
                        flush=True,
                    )
                    loss_acc = 0.0

                if step % args.eval_every == 0 or step == total_lm_steps:
                    m_lm = eval_lm_dev(ema_model, lm_dev, device)
                    m_rr = eval_rerank_dev(ema_model, rr_dev, device, max_groups=2000)
                    rec = {"stage": "1a_lm", "step": step, "elapsed_m": round((time.perf_counter() - t0) / 60, 2), **m_lm, **m_rr}
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"[stage1a EVAL] {json.dumps(rec)}", flush=True)
                    if m_lm["dev_avg_ce"] < best_ce:
                        best_ce = m_lm["dev_avg_ce"]
                        save_ckpt(lm_best_path, ema_model, cfg, rec)
            if step >= total_lm_steps:
                break

        # Reload best EMA weights before Stage 1B
        if lm_best_path.is_file():
            ck = torch.load(lm_best_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            ema_model.load_state_dict(ck["model_state_dict"], strict=True)
            print(f"[stage1a] DONE -> {lm_best_path} (best dev_avg_ce={best_ce:.4f})", flush=True)

    # ===================== STAGE 1B: Listwise Cross-Candidate Reranker =====================
    if args.rerank_steps > 0 and len(rr_train) > 0:
        rr_best_path = args.out_dir / "reranker_best.pt"
        head_params = list(model.rerank_head.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.rerank_backbone_lr, "base_lr": args.rerank_backbone_lr},
                {"params": head_params, "lr": args.rerank_head_lr, "base_lr": args.rerank_head_lr},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.05,
        )
        warmup_rr = min(400, max(20, args.rerank_steps // 15))
        best_top1 = -1.0
        step = 0
        t0 = time.perf_counter()
        loss_rr_acc = loss_anc_acc = acc_sum = 0.0
        n_log = 0

        print(
            f"[stage1b] Starting Listwise Beam Reranker: steps={args.rerank_steps:,} "
            f"(batch_groups={args.rerank_batch_groups}, backbone_lr={args.rerank_backbone_lr}, head_lr={args.rerank_head_lr})",
            flush=True,
        )
        while step < args.rerank_steps:
            order = rng.permutation(len(rr_train))
            for s in range(0, len(order), args.rerank_batch_groups):
                if step >= args.rerank_steps:
                    break
                g_idxs = order[s : s + args.rerank_batch_groups]
                if len(g_idxs) < 4:
                    continue

                for pg in opt.param_groups:
                    pg["lr"] = cosine_lr(step, args.rerank_steps, warmup_rr, float(pg["base_lr"]), min_ratio=0.05)

                flat_bodies: list[list[int]] = []
                gsizes: list[int] = []
                winners: list[int] = []
                for gi in g_idxs:
                    cands, win = rr_train.get_group(int(gi))
                    flat_bodies.extend(cands)
                    gsizes.append(len(cands))
                    winners.append(win)

                l2r, r2l = pack_l2r_r2l_batch(flat_bodies, max_seq_len=cfg.max_seq_len)
                l2r, r2l = l2r.to(device, non_blocking=True), r2l.to(device, non_blocking=True)
                w_t = torch.tensor(winners, dtype=torch.long, device=device)

                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss, loss_rr, loss_anc, logits = rerank_batch_loss(model, l2r, r2l, gsizes, w_t, args.rerank_lm_anchor)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema_model, model, 0.997 if step > 200 else 0.97)

                step += 1
                loss_rr_acc += float(loss_rr.item())
                loss_anc_acc += float(loss_anc.item())
                acc_sum += float((logits.argmax(dim=-1) == w_t).float().mean().item())
                n_log += 1

                if step % 200 == 0 or step == args.rerank_steps:
                    dt = max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[stage1b] step={step:,}/{args.rerank_steps:,} | "
                        f"rr_loss={loss_rr_acc/max(1,n_log):.4f} anc={loss_anc_acc/max(1,n_log):.4f} "
                        f"tr_top1={100*acc_sum/max(1,n_log):.1f}% | {step/dt:.1f} step/s",
                        flush=True,
                    )
                    loss_rr_acc = loss_anc_acc = acc_sum = 0.0
                    n_log = 0

                if step % args.eval_every == 0 or step == args.rerank_steps:
                    m_rr = eval_rerank_dev(ema_model, rr_dev, device, max_groups=4000)
                    m_lm = eval_lm_dev(ema_model, lm_dev, device, max_samples=4000)
                    rec = {"stage": "1b_rerank", "step": step, "elapsed_m": round((time.perf_counter() - t0) / 60, 2), **m_rr, **m_lm}
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"[stage1b EVAL] {json.dumps(rec)}", flush=True)
                    if m_rr["dev_listwise_top1"] > best_top1:
                        best_top1 = m_rr["dev_listwise_top1"]
                        save_ckpt(rr_best_path, ema_model, cfg, rec)

        print(f"[stage1b] DONE -> {rr_best_path} (best dev_listwise_top1={best_top1*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
