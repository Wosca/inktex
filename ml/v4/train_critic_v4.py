"""Phase 2 Trainer: Train `InkForgeCriticV4` on 79k Full-Res Muse Audits + 45k Token Defect Critiques + 40k Human DNA.

Uses InkTeX v3's exact high-res strip rasterizer (`render_strokes_to_strip_v3`) and initializes the
`ConvNeXt-V2-Tiny` vision trunk directly from `soup_top3.pt`. Evaluates on strictly leak-free held-out
validation splits including:
  - Overall 3-class verdict accuracy & `true_defect` AUROC
  - `b0_rejected_hires` echo-chamber defect recall (defects InkTeX v3 read straight through!)
  - Unseen-writer `human_dna` false-defect rate (must stay low so clean human ink is never rejected!)

Batches hold one width bucket and are padded exactly as `score_rollouts_with_critic_v4` pads at deployment, so
validation measures the deployed critic. Validation also reports prior-corrected (`*_cal`) numbers, since the 2x
`true_defect` class weight inflates raw `p_defect` (see `v4.critic_v4`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from torch.utils.data import DataLoader, Dataset, Sampler

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.audit_human_cache_meta import decode_strokes_from_cache  # noqa: E402
from inkforge.verify_openrouter import record_strokes_to_arrays  # noqa: E402
from v3.tokenizer_v3 import MAX_BODY_TOKENS_V3, LatexTokenizerV3  # noqa: E402
from v3.vision_raster_v3 import render_strokes_to_strip_v3, select_width_bucket_v3, strip_to_array  # noqa: E402
from v4.critic_v4 import (  # noqa: E402
    CRITIC_FORMAT,
    VALID_DOMAIN,
    InkForgeCriticV4,
    InkForgeCriticV4Config,
    pack_critic_strips,
    prior_correct_probs,
)
from v4.prepare_critic_v4_data import CAT_TO_IDX, DEFECT_CATEGORIES, token_defect_labels  # noqa: E402


class CriticV4Dataset(Dataset):
    def __init__(
        self,
        manifest_jsonl: Path,
        bank_root: Path,
        human_cache_dir: Path,
        tok: LatexTokenizerV3,
        *,
        max_samples: int = 0,
    ) -> None:
        self.bank_root = bank_root
        self.human_cache_dir = human_cache_dir
        self.tok = tok
        self.rows: list[dict[str, Any]] = []
        with manifest_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                self.rows.append(json.loads(line))
                if max_samples > 0 and len(self.rows) >= max_samples:
                    break
        # Lazy per-worker file handles & memmaps
        self._handles: dict[str, Any] = {}
        self._xy = None
        self._pen = None
        self._pt_off = None

    def __getstate__(self) -> dict[str, Any]:
        # Spawned DataLoader workers (Windows) pickle the dataset: open handles and memmaps must not travel.
        st = dict(self.__dict__)
        st.update(_handles={}, _xy=None, _pen=None, _pt_off=None)
        return st

    def _ensure_human_cache(self) -> None:
        if self._xy is None:
            tr = self.human_cache_dir / "train"
            self._xy = np.load(tr / "points_xy.npy", mmap_mode="r")
            self._pen = np.load(tr / "points_pen.npy", mmap_mode="r")
            self._pt_off = np.load(tr / "pt_offsets.npy", mmap_mode="r")

    def _read_inkforge_strokes(self, file_rel: str, byte_offset: int) -> list[np.ndarray]:
        fh = self._handles.get(file_rel)
        if fh is None:
            fh = (self.bank_root / file_rel).open("rb")
            self._handles[file_rel] = fh
        fh.seek(byte_offset)
        rec = json.loads(fh.readline().decode("utf-8"))
        return record_strokes_to_arrays(rec)

    def __len__(self) -> int:
        return len(self.rows)

    def _render(self, idx: int) -> Any:
        r = self.rows[idx]
        if r["kind"] == "inkforge":
            strokes = self._read_inkforge_strokes(r["file_rel"], int(r["byte_offset"]))
        else:
            self._ensure_human_cache()
            sidx = int(r["sample_idx"])
            p0, p1 = int(self._pt_off[sidx]), int(self._pt_off[sidx + 1])
            strokes = decode_strokes_from_cache(self._xy[p0:p1], self._pen[p0:p1])
        return render_strokes_to_strip_v3(strokes)

    def width_bucket(self, idx: int) -> int:
        """The width bucket deployment would put this row in (renders the strip, so it costs one `__getitem__`)."""
        return select_width_bucket_v3(int(self._render(idx).image_width))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        strip = self._render(idx)
        img = torch.from_numpy(strip_to_array(strip))  # (2, 192, W) uint8
        img_w = int(strip.image_width)

        body_ids = self.tok.encode_body(r["std_v3"])[: MAX_BODY_TOKENS_V3]
        if not body_ids:
            body_ids = [self.tok.unk_id]
        # Index the vocab directly: decode_tokens drops special ids, which would misalign labels and ids.
        body_toks = [self.tok.tokens[i] for i in body_ids]
        tok_labels = token_defect_labels(r, body_toks)
        has_tok = tok_labels is not None

        cat_vec = np.zeros(len(DEFECT_CATEGORIES), dtype=np.float32)
        for c in (r.get("defect_categories") or []):
            if c in CAT_TO_IDX:
                cat_vec[CAT_TO_IDX[c]] = 1.0

        return {
            "img": img,
            "img_w": img_w,
            "body_ids": body_ids,
            "tok_labels": tok_labels if has_tok else [0.0] * len(body_ids),
            "verdict_cls": int(r["verdict_cls"]),
            "cat_vec": cat_vec,
            "has_cat": 1.0 if r.get("has_cat_label") else 0.0,
            "has_tok": 1.0 if has_tok else 0.0,
            "legibility": float(r.get("legibility", 4)) / 5.0,
            "naturalness": float(r.get("naturalness", 4)) / 5.0,
            "overlap": 1.0 if r.get("overlap_or_clipping") else 0.0,
            "drift": 1.0 if r.get("baseline_drift") else 0.0,
            "origin": r["origin"],
        }


class WidthBucketBatchSampler(Sampler[list[int]]):
    """Batches of one width bucket each, so a strip is padded to its own bucket exactly as at deployment.

    `shuffle=True`: rows are shuffled within each bucket and the batch order is shuffled, both seeded by
    `(seed, epoch)` (call `set_epoch`); `drop_last` drops the short tail of buckets that fill at least one batch. `shuffle=False` keeps file
    order inside each bucket and yields every row exactly once (validation).
    """

    def __init__(self, buckets: Any, batch_size: int, *, shuffle: bool, seed: int = 0, drop_last: bool = False) -> None:
        self.buckets = np.asarray(buckets, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle, self.seed, self.drop_last = bool(shuffle), int(seed), bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def batches(self) -> list[list[int]]:
        rng = np.random.default_rng([self.seed, self.epoch])
        out: list[list[int]] = []
        for bk in np.unique(self.buckets):
            idx = np.flatnonzero(self.buckets == bk)
            if self.shuffle:
                idx = rng.permutation(idx)
            for s in range(0, len(idx), self.batch_size):
                chunk = idx[s : s + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size <= len(idx):
                    continue
                out.append([int(i) for i in chunk])
        if self.shuffle:
            out = [out[i] for i in rng.permutation(len(out))]
        return out

    def __iter__(self):
        return iter(self.batches())

    def __len__(self) -> int:
        _, counts = np.unique(self.buckets, return_counts=True)
        if self.drop_last:
            return int(sum(max(1, int(c) // self.batch_size) for c in counts))
        return int(sum(-(-int(c) // self.batch_size) for c in counts))


class _BucketProbe(Dataset):
    def __init__(self, ds: CriticV4Dataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> int:
        return self.ds.width_bucket(idx)


def compute_row_buckets(ds: CriticV4Dataset, *, num_workers: int = 0, cache_path: Path | None = None, cache_key: str = "") -> np.ndarray:
    """Width bucket of every row (one render pass), cached next to the run since it is fixed for a manifest."""
    if cache_path is not None and cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        if str(z["key"]) == cache_key and len(z["buckets"]) == len(ds):
            return z["buckets"]
    loader = DataLoader(_BucketProbe(ds), batch_size=256, num_workers=num_workers, collate_fn=list)
    buckets = np.asarray([b for chunk in loader for b in chunk], dtype=np.int64)
    if cache_path is not None:
        np.savez(cache_path, buckets=buckets, key=np.asarray(cache_key))
    return buckets


def collate_critic_batch(batch: list[dict[str, Any]], *, pad_id: int = 0, cls_id: int = 1) -> dict[str, Any]:
    B = len(batch)
    images, widths = pack_critic_strips([(b["img"], b["img_w"]) for b in batch])

    max_len = max(len(b["body_ids"]) for b in batch)
    tok_ids = torch.full((B, 1 + max_len), pad_id, dtype=torch.long)
    tok_ids[:, 0] = cls_id
    tok_labels = torch.zeros((B, max_len), dtype=torch.float32)
    tok_mask = torch.zeros((B, max_len), dtype=torch.float32)
    for i, b in enumerate(batch):
        n = len(b["body_ids"])
        tok_ids[i, 1 : n + 1] = torch.tensor(b["body_ids"], dtype=torch.long)
        lab = torch.tensor(b["tok_labels"], dtype=torch.float32)
        # Negative labels are ambiguous positions: no token loss there.
        tok_labels[i, :n] = lab.clamp_min(0.0)
        tok_mask[i, :n] = float(b["has_tok"]) * (lab >= 0).float()

    return {
        "images": images,
        "image_widths": widths,
        "tok_ids": tok_ids,
        "tok_labels": tok_labels,
        "tok_mask": tok_mask,
        "verdict_cls": torch.tensor([b["verdict_cls"] for b in batch], dtype=torch.long),
        "cat_vec": torch.from_numpy(np.stack([b["cat_vec"] for b in batch], axis=0)),
        "has_cat": torch.tensor([b["has_cat"] for b in batch], dtype=torch.float32),
        "quality_reg": torch.tensor([[b["legibility"], b["naturalness"]] for b in batch], dtype=torch.float32),
        "quality_flags": torch.tensor([[b["overlap"], b["drift"]] for b in batch], dtype=torch.float32),
        "origins": [b["origin"] for b in batch],
    }


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney AUROC with tied scores sharing their average rank (a tie counts 0.5); 0.5 for one-class input."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    s = y_score[order]
    new_grp = np.r_[True, s[1:] != s[:-1]]
    starts = np.flatnonzero(new_grp)
    ends = np.r_[starts[1:], len(s)]
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = ((starts + 1 + ends) / 2.0)[np.cumsum(new_grp) - 1]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_critic_loss(out: dict[str, Tensor], batch: dict[str, Tensor], class_weights: Tensor) -> tuple[Tensor, dict[str, float]]:
    l_verdict = F.cross_entropy(out["verdict_logits"].float(), batch["verdict_cls"], weight=class_weights)

    cat_bce = F.binary_cross_entropy_with_logits(out["defect_cat_logits"].float(), batch["cat_vec"], reduction="none").mean(dim=-1)
    has_cat = batch["has_cat"]
    l_cat = (cat_bce * has_cat).sum() / has_cat.sum().clamp_min(1.0)

    q = out["quality_out"].float()
    l_reg = F.smooth_l1_loss(torch.sigmoid(q[:, :2]), batch["quality_reg"])
    l_flags = F.binary_cross_entropy_with_logits(q[:, 2:], batch["quality_flags"])

    tok_bce = F.binary_cross_entropy_with_logits(out["tok_defect_logits"].float(), batch["tok_labels"], reduction="none")
    tok_m = batch["tok_mask"]
    l_tok = (tok_bce * tok_m).sum() / tok_m.sum().clamp_min(1.0)

    loss = l_verdict + 0.6 * l_cat + 0.4 * l_reg + 0.3 * l_flags + 0.5 * l_tok
    return loss, {
        "loss": float(loss.item()),
        "l_ver": float(l_verdict.item()),
        "l_cat": float(l_cat.item()),
        "l_tok": float(l_tok.item()),
    }


def build_critic_checkpoint(cfg: InkForgeCriticV4Config, state_dict: dict[str, Tensor], metrics: dict[str, Any], class_weights: Tensor) -> dict[str, Any]:
    """Checkpoint layout `load_critic_v4` accepts; the class weights let consumers undo the training prior."""
    return {
        "format": CRITIC_FORMAT,
        "valid_domain": VALID_DOMAIN,
        "class_weights": class_weights.detach().cpu().tolist(),
        "config": cfg.to_dict(),
        "model_state_dict": state_dict,
        "metrics": metrics,
    }


@torch.inference_mode()
def evaluate_critic(model: InkForgeCriticV4, loader: DataLoader, device: torch.device, class_weights: Tensor) -> dict[str, Any]:
    model.eval()
    all_y: list[int] = []
    all_probs: list[np.ndarray] = []
    all_origins: list[str] = []
    loss_sum = 0.0
    n_tot = 0
    use_amp = device.type == "cuda"

    for batch in loader:
        origins = batch.pop("origins")
        tbatch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(tbatch["images"], tbatch["image_widths"], tbatch["tok_ids"])
            loss, _ = compute_critic_loss(out, tbatch, class_weights)
        probs = F.softmax(out["verdict_logits"].float(), dim=-1).cpu().numpy()
        y = tbatch["verdict_cls"].cpu().tolist()
        all_y.extend(y)
        all_probs.append(probs)
        all_origins.extend(origins)
        loss_sum += float(loss.item()) * len(y)
        n_tot += len(y)

    P = np.concatenate(all_probs, axis=0)
    Y = np.asarray(all_y, dtype=np.int64)
    echo_mask = np.array([o == "b0_rejected_hires" for o in all_origins])
    hum_mask = np.array([o.startswith("human_dna_") for o in all_origins])

    def _verdict_metrics(P: np.ndarray, sfx: str) -> dict[str, float]:
        preds = P.argmax(axis=-1)
        echo_def_mask = echo_mask & (Y == 2)
        return {
            f"val_acc{sfx}": round(float((preds == Y).mean()), 4),
            f"auroc_clean{sfx}": round(compute_auroc((Y == 0).astype(np.int64), P[:, 0]), 4),
            # Echo-chamber slice (`b0_rejected_hires`): defects that InkTeX v3 read straight through!
            f"echo_b0_defect_recall{sfx}": round(float((preds[echo_def_mask] == 2).mean()) if echo_def_mask.any() else 0.0, 4),
            # Human safety check (unseen human writers should almost never be marked true_defect!)
            f"human_false_defect_rate{sfx}": round(float((preds[hum_mask] == 2).mean()) if hum_mask.any() else 0.0, 4),
            f"defect_gate_0.30_rate{sfx}": round(float((P[:, 2] >= 0.30).mean()), 4),
        }

    raw = _verdict_metrics(P, "")
    # Prior-corrected view: what the probabilities mean without the training class weights (defect AUROC is unchanged).
    cal = _verdict_metrics(prior_correct_probs(P, class_weights.detach().cpu().tolist()), "_cal")
    auroc_defect = compute_auroc((Y == 2).astype(np.int64), P[:, 2])
    echo_auroc = compute_auroc((Y[echo_mask] == 2).astype(np.int64), P[echo_mask, 2]) if echo_mask.any() else 0.5

    return {
        "val_loss": round(loss_sum / max(1, n_tot), 4),
        "val_acc": raw["val_acc"],
        "auroc_true_defect": round(auroc_defect, 4),
        "auroc_clean": raw["auroc_clean"],
        "echo_b0_auroc_defect": round(echo_auroc, 4),
        "echo_b0_defect_recall": raw["echo_b0_defect_recall"],
        "human_false_defect_rate": raw["human_false_defect_rate"],
        "defect_gate_0.30_rate": raw["defect_gate_0.30_rate"],
        **cal,
        "val_n": n_tot,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train InkForgeCriticV4 local vision+token defect verifier")
    parser.add_argument("--data-dir", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v4\phase2_critic\data"))
    parser.add_argument("--bank-root", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\imac_bank_v4\data"))
    parser.add_argument("--human-cache-dir", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_data_v3_spelled"))
    parser.add_argument("--v3-ckpt", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v3\stage_c\soup_top3.pt"))
    parser.add_argument("--v3-tok", type=Path, default=Path(r"E:\math-recogniser-training\v3-shards\tokenizer_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v4\phase2_critic\run_v1"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--vision-lr", type=float, default=6.0e-5)
    parser.add_argument("--head-lr", type=float, default=3.0e-4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-val", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = LatexTokenizerV3.load(args.v3_tok)
    v3_ck = torch.load(args.v3_ckpt, map_location="cpu", weights_only=False)
    v3_mcfg = v3_ck["model_config"]
    del v3_ck

    cfg = InkForgeCriticV4Config(vocab_size=len(tok), vision_cfg=v3_mcfg)
    model = InkForgeCriticV4(cfg, vision_pretrained=False)
    loaded_n = model.init_vision_from_v3_ckpt(args.v3_ckpt)
    model = model.to(device)
    print(
        f"[critic] InkForgeCriticV4 ({model.parameter_count()/1e6:.2f}M params, {loaded_n} vision tensors from {args.v3_ckpt.name}) on {device}",
        flush=True,
    )

    tr_ds = CriticV4Dataset(args.data_dir / "critic_train.jsonl", args.bank_root, args.human_cache_dir, tok, max_samples=args.max_train)
    va_ds = CriticV4Dataset(args.data_dir / "critic_val.jsonl", args.bank_root, args.human_cache_dir, tok, max_samples=args.max_val)
    print(f"[critic] Datasets: train={len(tr_ds):,} val={len(va_ds):,}", flush=True)

    def _buckets(ds: CriticV4Dataset, path: Path, max_n: int) -> np.ndarray:
        st = path.stat()
        key = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{max_n}|{args.bank_root.resolve()}|{args.human_cache_dir.resolve()}"
        return compute_row_buckets(ds, num_workers=args.num_workers, cache_path=args.out_dir / f"buckets_{path.stem}.npz", cache_key=key)

    t_b = time.perf_counter()
    tr_sampler = WidthBucketBatchSampler(
        _buckets(tr_ds, args.data_dir / "critic_train.jsonl", args.max_train), args.batch_size, shuffle=True, seed=args.seed, drop_last=True
    )
    va_sampler = WidthBucketBatchSampler(
        _buckets(va_ds, args.data_dir / "critic_val.jsonl", args.max_val), args.batch_size * 2, shuffle=False
    )
    bk_counts = dict(zip(*(a.tolist() for a in np.unique(tr_sampler.buckets, return_counts=True))))
    print(f"[critic] Width buckets ready in {time.perf_counter()-t_b:.1f}s: train rows per bucket {bk_counts}", flush=True)

    tr_loader = DataLoader(
        tr_ds,
        batch_sampler=tr_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_critic_batch,
        persistent_workers=(args.num_workers > 0),
    )
    va_loader = DataLoader(
        va_ds,
        batch_sampler=va_sampler,
        num_workers=min(4, args.num_workers),
        pin_memory=True,
        collate_fn=collate_critic_batch,
        persistent_workers=(args.num_workers > 0),
    )

    # Mild class reweighting so `true_defect` (minority ~11k) gets strong recall without hurting clean precision.
    # It multiplies the defect odds by 2 (raw p_defect 0.30 ~ true 0.18): stored in the checkpoint for prior correction.
    class_weights = torch.tensor([1.0, 1.0, 2.0], dtype=torch.float32, device=device)

    vis_params = list(model.vision_encoder.parameters())
    vis_ids = {id(p) for p in vis_params}
    head_params = [p for p in model.parameters() if id(p) not in vis_ids]
    opt = torch.optim.AdamW(
        [
            {"params": vis_params, "lr": args.vision_lr, "base_lr": args.vision_lr},
            {"params": head_params, "lr": args.head_lr, "base_lr": args.head_lr},
        ],
        betas=(0.9, 0.98),
        weight_decay=0.05,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    total_opt_steps = max(1, (len(tr_loader) // args.grad_accum) * args.epochs)
    warmup = min(300, max(20, total_opt_steps // 15))
    opt_step = 0
    best_score = -1.0
    use_amp = device.type == "cuda"
    t0 = time.perf_counter()
    log_path = args.out_dir / "train_metrics.jsonl"

    for ep in range(args.epochs):
        tr_sampler.set_epoch(ep)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_micro = 0
        for step_i, batch in enumerate(tr_loader, start=1):
            batch.pop("origins")
            tbatch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(tbatch["images"], tbatch["image_widths"], tbatch["tok_ids"])
                loss, _ = compute_critic_loss(out, tbatch, class_weights)
                loss = loss / args.grad_accum
            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            n_micro += 1

            if step_i % args.grad_accum == 0 or step_i == len(tr_loader):
                for pg in opt.param_groups:
                    prog = min(1.0, max(0.0, (opt_step - warmup) / max(1, total_opt_steps - warmup)))
                    scale = ((opt_step + 1) / max(1, warmup)) if opt_step < warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    pg["lr"] = float(pg["base_lr"]) * scale
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                decay = 0.996 if opt_step > 150 else 0.97
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)
                opt_step += 1

                if opt_step % 100 == 0:
                    dt = max(1e-6, time.perf_counter() - t0)
                    eqs = opt_step * args.batch_size * args.grad_accum
                    print(
                        f"[critic] ep={ep+1}/{args.epochs} step={opt_step}/{total_opt_steps} | "
                        f"loss={run_loss/max(1,n_micro):.4f} | {eqs/dt:.1f} eq/s",
                        flush=True,
                    )
                    run_loss = 0.0
                    n_micro = 0

        metrics = evaluate_critic(ema_model, va_loader, device, class_weights)
        rec = {"epoch": ep + 1, "opt_step": opt_step, "elapsed_m": round((time.perf_counter() - t0) / 60, 2), **metrics}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[critic EVAL] {json.dumps(rec)}", flush=True)

        sel = 0.5 * metrics["auroc_true_defect"] + 0.3 * metrics["auroc_clean"] + 0.2 * metrics["echo_b0_auroc_defect"]
        if sel > best_score:
            best_score = sel
            torch.save(build_critic_checkpoint(cfg, ema_model.state_dict(), rec, class_weights), args.out_dir / "critic_v4_best.pt")
            print(f"[critic] Saved new best -> {args.out_dir / 'critic_v4_best.pt'} (sel={sel:.4f})", flush=True)

    print(f"[critic] DONE in {(time.perf_counter()-t0)/60:.1f}m (best_sel={best_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
