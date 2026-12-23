"""InkTeX v3 unified trainer.

Stages (``stage:`` in the YAML):
  - ``stage_a_stroke``   Stroke foundation (stroke-only memory). L2R + R2L co-training from step 0.
  - ``stage_b0_vision``  Vision alignment on train_offline + train_online strips. ``--init-from`` Stage A
                         skips ``vision_encoder.*`` / ``fusion.blocks.*`` by default so the FCMAE
                         ConvNeXt-V2 init is never overwritten; stroke branch frozen.
  - ``stage_b_bimodal``  Joint high-res bimodal fusion: modality dropout + zero-re-encode mutual KD
                         (fused -> stroke-only and fused -> vision-only) on ``undropped_both`` rows.
  - ``stage_c_human``    Human-only cooldown; optional EMA snapshots for ``soup_v3_checkpoints``.

Hardening carried over from v2: hard-fail ``--resume`` (needs a ``recovery.pt`` with live weights,
optimizer and EMA, and an identical model config / tokenizer / stage), ``recovery.pt`` every
``save_every_steps``, deduplicated EMA, non-finite grad-norm skip, BF16 autocast, activation
checkpointing across stroke / vision (backbone + global) / fusion / decoder, fast BF16 KV-cached greedy
eval on the full locked ``val_crohme`` and ``val_mw``.

CLI:
  python -m v3.train_v3 --config configs/v3_stage_a.yaml --shards E:/.../v3-shards --output E:/.../stage_a
  python -m v3.train_v3 soup --checkpoint a.pt --checkpoint b.pt --output soup.pt
  python -m v3.train_v3 --gpu-smoke [--preset inktex_v3_125m --batch-size 4 --width 1536 --seq-len 96]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset
import yaml

from tokenizer.latex_tokenizer import tokenize_latex
from training.metrics import edit_distance
from v2.soup_v2 import _first_diff, sha256_file
from v2.train_v2 import (
    MixedSplitV2Dataset,
    ModelEMA,
    compute_seq_ce,
    corrupt_decoder_inputs,
    lr_multiplier,
)

from .model_v3 import CHECKPOINT_FORMAT_V3, InkTeXV3Config, InkTeXV3Model, get_v3_config
from .shards_v3 import (
    TOKENIZER_FILE_V3,
    AugmentV3Config,
    InkTeXV3EvalDataset,
    InkTeXV3ShardDataset,
    collate_v3_batch,
)
from .tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3
from .vision_raster_v3 import WIDTH_BUCKETS_V3

STAGES_V3 = ("stage_a_stroke", "stage_b0_vision", "stage_b_bimodal", "stage_c_human", "lora")
SOUP_FORMAT_V3 = "inktex-v3-soup-v1"
DEFAULT_MODALITY = {
    "stage_a_stroke": "stroke",
    "stage_b0_vision": "vision",
    "stage_b_bimodal": "auto",
    "stage_c_human": "auto",
    "lora": "stroke",
}


# --------------------------------------------------------------------------- Optimizer


def build_optimizer_groups_v3(
    model: InkTeXV3Model,
    *,
    lr: float,
    stroke_lr: float | None = None,
    vision_lr: float | None = None,
    vision_backbone_lr: float | None = None,
    decoder_lr: float | None = None,
    weight_decay: float = 0.03,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if name.startswith("stroke_encoder."):
            p_lr = stroke_lr if stroke_lr is not None else lr
        elif name.startswith("vision_encoder.backbone."):
            p_lr = vision_backbone_lr if vision_backbone_lr is not None else (vision_lr if vision_lr is not None else lr)
        elif name.startswith("vision_encoder."):
            p_lr = vision_lr if vision_lr is not None else lr
        elif name.startswith("decoder."):
            p_lr = decoder_lr if decoder_lr is not None else lr
        else:
            p_lr = lr
        no_decay = (param.ndim <= 1 or name.endswith(".bias") or "norm" in name or "embedding" in name
                    or "gate" in name or "mod_emb" in name or "film_scale" in name)
        buckets.setdefault((float(p_lr), 0.0 if no_decay else float(weight_decay)), []).append(param)
    return [{"params": ps, "lr": l, "base_lr": l, "weight_decay": wd} for (l, wd), ps in buckets.items()]


def load_optimizer_config_wins(optimizer: torch.optim.Optimizer, state: dict[str, Any]) -> list[str]:
    """Restore moments + step counts, but keep the group hyperparameters of the CURRENT config.

    ``load_state_dict`` replaces the whole param group, so a plain resume silently discards an edited
    lr / weight_decay / betas. Returns one line per overridden value (empty when nothing was edited).
    """
    want = [{k: g[k] for k in ("base_lr", "weight_decay", "betas")} for g in optimizer.param_groups]
    have = state["param_groups"]
    sizes = [len(g["params"]) for g in optimizer.param_groups]
    if [len(g["params"]) for g in have] != sizes:
        raise ValueError(f"--resume optimizer groups differ: checkpoint sizes {[len(g['params']) for g in have]} != config sizes "
                         f"{sizes} (groups are keyed by lr, so an lr edit that makes two groups equal or splits one cannot be resumed)")
    for i, (w, h) in enumerate(zip(want, have)):
        if (float(w["weight_decay"]) == 0.0) != (float(h["weight_decay"]) == 0.0):
            raise ValueError(f"--resume optimizer group {i}: decay/no-decay order differs from the checkpoint")
    optimizer.load_state_dict(state)
    notes: list[str] = []
    for i, (g, w) in enumerate(zip(optimizer.param_groups, want)):
        for p in g["params"]:
            m = optimizer.state.get(p, {}).get("exp_avg")
            if m is not None and m.shape != p.shape:
                raise ValueError(f"--resume optimizer group {i}: moment shape {tuple(m.shape)} != param {tuple(p.shape)} (group order differs)")
        for k, new in w.items():
            old = g.get(k)
            if (tuple(old) if k == "betas" and old is not None else old) != (tuple(new) if k == "betas" else new):
                notes.append(f"group {i} ({len(g['params'])} tensors) {k}: checkpoint {old} -> config {new}")
                g[k] = new
                if k == "base_lr":
                    g["lr"] = new  # the schedule rescales it before the next optimizer step
    return notes


def apply_stage_freezing(model: InkTeXV3Model, stage: str) -> None:
    """Exact per-stage requires_grad (keeps optimizer state clean and frozen branches drift-free)."""
    for p in model.parameters():
        p.requires_grad_(True)
    for p in model.lora_parameters():
        p.requires_grad_(False)
    model.set_lora_enabled(False)
    if stage == "stage_a_stroke":
        for mod in (model.vision_encoder, model.fusion.blocks, model.style_encoder):
            for p in mod.parameters():
                p.requires_grad_(False)
        model.fusion.vision_mod_emb.requires_grad_(False)
        for p in model.fusion.vision_norm.parameters():
            p.requires_grad_(False)
        for blk in model.stroke_encoder.blocks:
            if blk.has_film:
                blk.film.weight.requires_grad_(False)
                blk.film_scale.requires_grad_(False)
    elif stage == "stage_b0_vision":
        for mod in (model.stroke_encoder, model.style_encoder, model.fusion.stroke_to_dec, model.fusion.stroke_norm,
                    model.fusion.blocks):
            for p in mod.parameters():
                p.requires_grad_(False)
        model.fusion.stroke_mod_emb.requires_grad_(False)
    elif stage in ("stage_b_bimodal", "stage_c_human"):
        for p in model.style_encoder.parameters():
            p.requires_grad_(False)
        for blk in model.stroke_encoder.blocks:
            if blk.has_film:
                blk.film.weight.requires_grad_(False)
                blk.film_scale.requires_grad_(False)
    elif stage == "lora":
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.lora_parameters():
            p.requires_grad_(True)
        model.set_lora_enabled(True)
    else:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES_V3}")


def set_stage_train_modes(model: InkTeXV3Model, stage: str) -> None:
    model.train()
    if stage == "stage_a_stroke":
        model.vision_encoder.eval()
        model.fusion.blocks.eval()
        model.style_encoder.eval()
    elif stage == "stage_b0_vision":
        model.stroke_encoder.eval()
        model.fusion.blocks.eval()
        model.style_encoder.eval()
    elif stage in ("stage_b_bimodal", "stage_c_human"):
        model.style_encoder.eval()


# --------------------------------------------------------------------------- Eval / checkpoints


def _batch_inputs(batch: dict[str, Any], device: torch.device, *, use_vision: bool, use_strokes: bool) -> dict[str, Any]:
    has_img = batch["images"] is not None and use_vision
    has_ink = batch["chunk_points"] is not None and use_strokes
    mv = lambda key, ok: batch[key].to(device, non_blocking=True) if ok else None  # noqa: E731
    return {
        "images": mv("images", has_img),
        "image_widths": mv("image_widths", has_img),
        "chunk_points": mv("chunk_points", has_ink),
        "chunk_point_mask": mv("chunk_point_mask", has_ink),
        "chunk_meta": mv("chunk_meta", has_ink),
        "chunk_mask": mv("chunk_mask", has_ink),
    }


def _amp(device: torch.device) -> tuple[bool, torch.dtype]:
    use_amp = device.type == "cuda"
    return use_amp, (torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16)


def _vram_report(device: torch.device) -> str:
    """``max_memory_allocated`` hides the caching allocator's pool, which is what actually overflows a 12 GB card."""
    if device.type != "cuda":
        return "vram=n/a"
    gb = 1024**3
    return (f"peak_alloc={torch.cuda.max_memory_allocated() / gb:.2f}GB peak_reserved={torch.cuda.max_memory_reserved() / gb:.2f}GB "
            f"reserved_now={torch.cuda.memory_reserved() / gb:.2f}GB")


@torch.inference_mode()
def greedy_eval_v3(
    model: InkTeXV3Model,
    loader: DataLoader,
    tok: LatexTokenizerV3,
    device: torch.device,
    *,
    modality_mode: str = "auto",
    max_tokens: int = MAX_SEQ_TOKENS_V3,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Fast BF16 KV-cached greedy L2R eval (exact match + token CER + long40) on a locked split."""
    model.eval()
    use_amp, amp_dtype = _amp(device)
    exact = total = ed_sum = ref_len = long_n = long_ok = 0
    use_vision = modality_mode != "stroke"
    use_strokes = modality_mode != "vision"
    for batch in loader:
        inputs = _batch_inputs(batch, device, use_vision=use_vision, use_strokes=use_strokes)
        if inputs["images"] is None and inputs["chunk_points"] is None:
            continue
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mem, mem_mask, _ = model.encode(**inputs, modality_mode=modality_mode)
            preds = model.decoder.decode_greedy_cached(
                mem, mem_mask, bos_id=tok.bos_l2r_id, eos_id=tok.eos_id, pad_id=tok.pad_id, max_tokens=max_tokens,
            ).cpu().tolist()
        refs = batch["normalized_latex"]
        take = len(refs) if max_samples is None else min(len(refs), max_samples - total)
        for p_ids, ref in zip(preds[:take], refs[:take]):
            p_toks = tok.decode_tokens(p_ids)
            r_toks = tokenize_latex(ref)
            hit = int(p_toks == r_toks)
            exact += hit
            ed_sum += edit_distance(p_toks, r_toks)
            ref_len += max(len(r_toks), 1)
            if len(r_toks) >= 40:
                long_n += 1
                long_ok += hit
            total += 1
        if max_samples is not None and total >= max_samples:
            break
    return {
        "samples": total,
        "exact": exact / max(total, 1),
        "token_cer": ed_sum / max(ref_len, 1),
        "long40_samples": long_n,
        "long40_exact": long_ok / max(long_n, 1),
    }


def save_v3_checkpoint(
    path: Path,
    model: InkTeXV3Model,
    tokenizer: LatexTokenizerV3,
    *,
    stage: str,
    step: int,
    epoch: int,
    metrics: dict[str, Any],
    train_config: dict[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    ema: ModelEMA | None = None,
    best_score: float | None = None,
) -> None:
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT_V3,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "global_step": int(step),
        "epoch": int(epoch),
        "model_config": model.config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": (ema.shadow if ema is not None else model).state_dict(),
        "lora_enabled": stage == "lora",
        "metrics": metrics,
        "train_config": train_config,
    }
    if ema is not None:
        payload["ema_updates"] = int(ema.updates)
    if optimizer is not None:
        payload["live_state_dict"] = model.state_dict()
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["best_score"] = best_score
        if scaler is not None:
            payload["scaler_state_dict"] = scaler.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# --------------------------------------------------------------------------- Souping


def soup_v3_checkpoints(
    paths: Sequence[str | Path],
    output: str | Path,
    *,
    weights: Sequence[float] | None = None,
    require_same_step: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Weighted average of the EMA ``model_state_dict`` of compatible v3 checkpoints.

    Strict: same format, model_config and tokenizer, no LoRA, no nested soups, identical key sets /
    shapes / dtypes; floats averaged in float64, non-float tensors must be bit-identical. Inputs are
    never modified; the output is an eval-only ``inktex-v3-checkpoint-v1`` loadable by
    ``load_v3_checkpoint``.
    """
    srcs = [Path(p) for p in paths]
    out = Path(output)
    if len(srcs) < 2:
        raise ValueError("soup needs >= 2 checkpoints")
    if any(out.resolve() == s.resolve() for s in srcs):
        raise ValueError("soup output may not overwrite an input checkpoint")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists (pass overwrite=True)")
    w = [1.0 / len(srcs)] * len(srcs) if weights is None else [float(x) for x in weights]
    if len(w) != len(srcs) or abs(sum(w) - 1.0) > 1e-6 or min(w) < 0:
        raise ValueError(f"weights must be non-negative, one per checkpoint, summing to 1: {w}")
    digests = [sha256_file(s) for s in srcs]
    payloads = [torch.load(s, map_location="cpu", weights_only=False) for s in srcs]
    ref = payloads[0]
    for s, p in zip(srcs, payloads):
        if p.get("format") != CHECKPOINT_FORMAT_V3:
            raise ValueError(f"{s}: format {p.get('format')!r} != {CHECKPOINT_FORMAT_V3!r}")
        if p.get("soup") is not None:
            raise ValueError(f"{s}: is already a soup")
        if p.get("lora_enabled"):
            raise ValueError(f"{s}: LoRA checkpoints are not souped")
        for fld in ("model_config", "tokenizer") + (("global_step",) if require_same_step else ()):
            a, b = ref[fld], p[fld]
            if fld == "model_config":
                a, b = {**a, "vision_pretrained": None}, {**b, "vision_pretrained": None}
            d = _first_diff(a, b)
            if d:
                raise ValueError(f"{srcs[0]} vs {s}: {fld} differs ({d})")
    ref_sd = ref["model_state_dict"]
    for s, p in zip(srcs[1:], payloads[1:]):
        sd = p["model_state_dict"]
        if set(sd) != set(ref_sd):
            raise ValueError(f"{s}: state keys differ ({sorted(set(sd) ^ set(ref_sd))[:5]})")
        for k, t in ref_sd.items():
            if tuple(t.shape) != tuple(sd[k].shape) or t.dtype != sd[k].dtype:
                raise ValueError(f"{s}: {k} shape/dtype mismatch")
            if not t.is_floating_point() and not torch.equal(t, sd[k]):
                raise ValueError(f"{s}: non-float tensor {k} differs")
    souped: dict[str, torch.Tensor] = {}
    for k, t in ref_sd.items():
        if t.is_floating_point():
            acc = torch.zeros(t.shape, dtype=torch.float64)
            for wi, p in zip(w, payloads):
                acc += wi * p["model_state_dict"][k].double()
            souped[k] = acc.to(t.dtype)
        else:
            souped[k] = t.clone()
    payload = {
        "format": CHECKPOINT_FORMAT_V3,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "stage": ref.get("stage"),
        "global_step": max(int(p.get("global_step", 0)) for p in payloads),
        "epoch": max(int(p.get("epoch", 0)) for p in payloads),
        "model_config": ref["model_config"],
        "tokenizer": ref["tokenizer"],
        "model_state_dict": souped,
        "lora_enabled": False,
        "metrics": {},
        "soup": {
            "format": SOUP_FORMAT_V3,
            "weights": w,
            "sources": [{"path": str(s.resolve()), "sha256": d, "global_step": p.get("global_step"),
                         "stage": p.get("stage")} for s, d, p in zip(srcs, digests, payloads)],
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    if [sha256_file(s) for s in srcs] != digests:
        raise RuntimeError("A soup input changed while souping")
    return payload["soup"]


# --------------------------------------------------------------------------- GPU smoke


def gpu_smoke(
    *,
    preset: str = "inktex_v3_125m",
    batch_size: int = 4,
    width: int = 1536,
    seq_len: int = 96,
    chunks: int = 512,
    vocab_size: int = 448,
    steps: int = 3,
    grad_checkpointing: bool = True,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Bimodal BF16 forward+backward (L2R + R2L + mutual KD) at full W on synthetic tensors."""
    if not torch.cuda.is_available():
        raise RuntimeError("gpu_smoke requires CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = InkTeXV3Model(get_v3_config(preset, vocab_size=vocab_size, vision_pretrained=pretrained)).to(device)
    model.set_grad_checkpointing(grad_checkpointing)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, fused=True)
    g = torch.Generator(device="cpu").manual_seed(0)
    b = batch_size
    inputs = {
        "images": torch.rand(b, 2, 192, width, generator=g).to(device),
        "image_widths": torch.full((b,), width, dtype=torch.long).to(device),
        "chunk_points": torch.randn(b, chunks, 8, 20, generator=g).to(device),
        "chunk_point_mask": torch.zeros(b, chunks, 8, dtype=torch.bool, device=device),
        "chunk_meta": torch.randn(b, chunks, 10, generator=g).to(device),
        "chunk_mask": torch.zeros(b, chunks, dtype=torch.bool, device=device),
    }
    toks = torch.randint(5, vocab_size, (b, seq_len + 1), generator=g).to(device)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(toks[:, :-1], None, toks[:, :-1], None, modality_mode="auto", **inputs)
            loss = F.cross_entropy(out["logits"].flatten(0, 1).float(), toks[:, 1:].flatten())
            loss = loss + 0.5 * F.cross_entropy(out["r2l_logits"].flatten(0, 1).float(), toks[:, 1:].flatten())
            aux = out["aux"]
            st = model.decoder(toks[:, :-1], aux["stroke_mem"], aux["stroke_mask"])
            vi = model.decoder(toks[:, :-1], aux["vision_mem"], aux["vision_mask"])
            p_t = F.softmax(out["logits"].detach().float(), -1)
            loss = loss + 0.2 * F.kl_div(F.log_softmax(st.float(), -1), p_t, reduction="batchmean")
            loss = loss + 0.1 * F.kl_div(F.log_softmax(vi.float(), -1), p_t, reduction="batchmean")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    summary = model.parameter_summary()
    return {
        "preset": preset,
        "params_total": summary["total"],
        "params": summary,
        "batch_size": b,
        "width": width,
        "vision_tokens": 24 * (width // 16),
        "stroke_chunks": chunks,
        "seq_len": seq_len,
        "grad_checkpointing": grad_checkpointing,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "step_times_s": times,
        "steady_step_s": min(times[1:]) if len(times) > 1 else times[0],
        "loss": float(loss.detach()),
    }


# --------------------------------------------------------------------------- Training


def _load_init(model: InkTeXV3Model, path: Path, tokenizer: LatexTokenizerV3, stage: str, tr_cfg: dict[str, Any]) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"--init-from checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT_V3:
        raise ValueError(f"--init-from {path}: format {payload.get('format')!r} != {CHECKPOINT_FORMAT_V3!r}")
    if payload.get("tokenizer") != tokenizer.to_dict():
        raise ValueError(f"--init-from tokenizer mismatch between {path} and the shard tokenizer")
    src_sd = payload["model_state_dict"]
    default_skips = ("vision_encoder.", "fusion.blocks.") if stage == "stage_b0_vision" else ()
    skips = tuple(tr_cfg.get("init_skip_prefixes", default_skips))
    if skips:
        src_sd = {k: v for k, v in src_sd.items() if not k.startswith(skips)}
    missing, unexpected = model.load_state_dict(src_sd, strict=False)
    bad_missing = [k for k in missing if not (skips and k.startswith(skips))]
    if unexpected or bad_missing:
        raise RuntimeError(f"--init-from mismatch: unexpected={unexpected[:5]} ({len(unexpected)}), "
                           f"unskipped_missing={bad_missing[:5]} ({len(bad_missing)})")
    print(f"[init] Loaded {path} (skipped prefixes={skips}, skipped_missing={len(missing)})", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train InkTeX v3 (Stage A / B0 / B / C).")
    p.add_argument("--config", type=Path)
    p.add_argument("--shards", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--bench-steps", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--gpu-smoke", action="store_true")
    p.add_argument("--preset", default="inktex_v3_125m")
    p.add_argument("--width", type=int, default=1536)
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--no-pretrained", action="store_true")
    return p


class WidthBucketBatchIterable(IterableDataset):
    """Per-worker width-bucket batching so ConvNeXt-V2 never pads 256px strips to 1536px."""

    def __init__(self, base_ds: MixedSplitV2Dataset, batch_size: int, collate_fn: Any,
                 by_width: dict[int, int] | None = None) -> None:
        super().__init__()
        self.base_ds = base_ds
        self.batch_size = int(batch_size)
        self.by_width = {int(k): int(v) for k, v in (by_width or {}).items()}
        if any(k not in WIDTH_BUCKETS_V3 or v < 1 for k, v in self.by_width.items()):
            raise ValueError(f"batch_size_by_width needs sizes >= 1 for buckets in {WIDTH_BUCKETS_V3}, got {self.by_width}")
        self.collate_fn = collate_fn

    def set_epoch(self, epoch: int) -> None:
        self.base_ds.set_epoch(epoch)

    def __iter__(self):
        from .vision_raster_v3 import select_width_bucket_v3

        bins: dict[int, list[dict[str, Any]]] = {}
        for sample in self.base_ds:
            img = sample.get("image")
            w = int(img.shape[2]) if img is not None else int(sample.get("image_width") or 256)
            bk = select_width_bucket_v3(w)
            buf = bins.setdefault(bk, [])
            buf.append(sample)
            if len(buf) >= self.by_width.get(bk, self.batch_size):
                yield self.collate_fn(buf)
                bins[bk] = []
        for buf in bins.values():
            if buf:
                yield self.collate_fn(buf)


def train(args: argparse.Namespace) -> dict[str, Any]:
    for name in ("config", "shards", "output"):
        if getattr(args, name) is None:
            raise SystemExit(f"--{name} is required for training")
    cfg_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    stage = str(cfg_yaml["stage"])
    if stage not in STAGES_V3:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES_V3}")
    tr_cfg: dict[str, Any] = dict(cfg_yaml["train"])
    if args.batch_size > 0:
        tr_cfg["batch_size"] = int(args.batch_size)
        tr_cfg.pop("batch_size_by_width", None)  # an explicit CLI size must not be silently overruled per bucket
    if args.grad_accum > 0:
        tr_cfg["grad_accum"] = int(args.grad_accum)
        tr_cfg.pop("samples_per_step", None)
    model_overrides = dict(cfg_yaml.get("model", {}))
    seed = int(cfg_yaml.get("seed", 1337))
    torch.manual_seed(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)

    tokenizer = LatexTokenizerV3.load(args.shards / TOKENIZER_FILE_V3)
    preset = model_overrides.pop("preset", "inktex_v3_125m")
    if args.resume is not None:
        model_overrides["vision_pretrained"] = False  # weights come from the recovery checkpoint
    model = InkTeXV3Model(get_v3_config(preset, vocab_size=len(tokenizer), **model_overrides))
    model.set_grad_checkpointing(bool(tr_cfg.get("grad_checkpointing", False)))
    if args.init_from is not None and args.resume is None:
        _load_init(model, args.init_from, tokenizer, stage, tr_cfg)
    apply_stage_freezing(model, stage)
    model.to(device)
    ema = ModelEMA(model, decay=float(tr_cfg.get("ema_decay", 0.999))) if stage != "lora" else None

    modality_mode = str(tr_cfg.get("modality_mode", DEFAULT_MODALITY[stage]))
    need_vision = modality_mode != "stroke"
    need_strokes = modality_mode != "vision"
    static_buckets = bool(tr_cfg.get("static_buckets", need_vision))
    aug_cfg = AugmentV3Config.from_dict(tr_cfg.get("augment"))
    split_specs = tr_cfg.get("train_splits") or [{"split": "train_online_human", "weight": 1.0}]
    sub = [
        InkTeXV3ShardDataset(
            args.shards, spec["split"], tokenizer,
            need_vision=need_vision, need_strokes=need_strokes, train=True, seed=seed + idx * 17,
            shuffle_buffer=int(tr_cfg.get("shuffle_buffer", 2048)),
            max_seq_tokens=int(tr_cfg.get("max_seq_tokens", MAX_SEQ_TOKENS_V3)),
            clean_human_only=bool(tr_cfg.get("clean_human_only", False)),
            allowed_sources=tr_cfg.get("allowed_sources"),
            source_upsample=tr_cfg.get("source_upsample"),
            augment=aug_cfg,
        )
        for idx, spec in enumerate(split_specs)
    ]
    tr_ds = MixedSplitV2Dataset(sub, [float(s.get("weight", 1.0)) for s in split_specs], seed=seed)
    collate_fn = partial(collate_v3_batch, pad_id=tokenizer.pad_id, static_buckets=static_buckets)
    n_workers = int(tr_cfg.get("num_workers", 4))
    bucket_train = bool(tr_cfg.get("bucket_train_batches", False)) and need_vision
    if bucket_train:
        tr_ds = WidthBucketBatchIterable(tr_ds, int(tr_cfg["batch_size"]), collate_fn,
                                         tr_cfg.get("batch_size_by_width"))
        dl_kwargs: dict[str, Any] = {"batch_size": None, "num_workers": n_workers,
                                     "pin_memory": (device.type == "cuda"), "persistent_workers": False}
        if n_workers > 0:
            dl_kwargs["prefetch_factor"] = 2
        tr_loader = DataLoader(tr_ds, **dl_kwargs)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=int(tr_cfg["batch_size"]), num_workers=n_workers, collate_fn=collate_fn,
                               pin_memory=(device.type == "cuda"), persistent_workers=False)

    eval_mode = "stroke" if modality_mode == "stroke" else ("vision" if modality_mode == "vision" else "auto")
    val_bs = int(tr_cfg.get("val_batch_size", 32))

    def make_val_loader(split: str, mode: str) -> DataLoader:
        ds = InkTeXV3EvalDataset(args.shards, split, tokenizer, need_vision=mode != "stroke", need_strokes=mode != "vision")
        if mode != "stroke":
            return DataLoader(ds, batch_sampler=ds.width_bucket_batches(val_bs), num_workers=0, collate_fn=collate_fn)
        return DataLoader(ds, batch_size=val_bs, num_workers=0, collate_fn=collate_fn)

    val_loaders = {s: make_val_loader(s, eval_mode) for s in ("val_crohme", "val_mw")}
    extra_eval_modes = [m for m in tr_cfg.get("extra_eval_modes", ["stroke", "vision"] if eval_mode == "auto" else [])]
    extra_loaders = {m: make_val_loader("val_crohme", m) for m in extra_eval_modes}

    groups = build_optimizer_groups_v3(
        model,
        lr=float(tr_cfg["lr"]),
        stroke_lr=tr_cfg.get("stroke_lr"),
        vision_lr=tr_cfg.get("vision_lr"),
        vision_backbone_lr=tr_cfg.get("vision_backbone_lr"),
        decoder_lr=tr_cfg.get("decoder_lr"),
        weight_decay=float(tr_cfg.get("weight_decay", 0.03)),
    )
    optimizer = torch.optim.AdamW(groups, betas=tuple(tr_cfg.get("betas", (0.9, 0.98))), fused=(device.type == "cuda"))
    use_amp, amp_dtype = _amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    cfg_total = int(args.total_steps) if args.total_steps > 0 else int(tr_cfg["total_steps"])
    total_steps = int(args.bench_steps) if args.bench_steps > 0 else cfg_total
    grad_accum = int(tr_cfg.get("grad_accum", 1))
    samples_per_step = int(tr_cfg.get("samples_per_step", 0))  # > 0: step once this many samples are accumulated
    warmup = int(tr_cfg.get("warmup_steps", max(1, int(0.04 * total_steps))))
    min_lr_ratio = float(tr_cfg.get("min_lr_ratio", 0.05))
    r2l_weight = float(tr_cfg.get("r2l_weight", 0.5))
    label_smoothing = float(tr_cfg.get("label_smoothing", 0.02))
    corrupt = float(tr_cfg.get("token_corrupt_prob", 0.0))
    v_drop = float(tr_cfg.get("vision_drop_prob", 0.0))
    s_drop = float(tr_cfg.get("stroke_drop_prob", 0.0))
    kd_s = float(tr_cfg.get("mutual_kd_weight", 0.0))
    kd_v = float(tr_cfg.get("mutual_kd_vision_weight", 0.0))
    kd_temp = float(tr_cfg.get("mutual_kd_temperature", 1.0))
    eval_every = int(tr_cfg.get("eval_every_steps", 2000))
    save_every = int(tr_cfg.get("save_every_steps", 500))
    snapshot_every = int(tr_cfg.get("snapshot_every_steps", 0))
    log_every = int(tr_cfg.get("log_every_steps", 100))
    val_max = int(tr_cfg.get("val_max_samples", 0) or 0) or None
    grad_clip = float(tr_cfg.get("grad_clip", 1.0))

    step = epoch = 0
    best = -1.0
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"--resume checkpoint does not exist: {args.resume}")
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ck.get("format") != CHECKPOINT_FORMAT_V3:
            raise ValueError(f"--resume {args.resume}: format {ck.get('format')!r} != {CHECKPOINT_FORMAT_V3!r}")
        if "optimizer_state_dict" not in ck or "live_state_dict" not in ck:
            raise ValueError(f"--resume needs a recovery.pt with live weights + optimizer: {args.resume}")
        if ck.get("stage") != stage:
            raise ValueError(f"--resume stage {ck.get('stage')!r} != config stage {stage!r}")
        if ck.get("tokenizer") != tokenizer.to_dict():
            raise ValueError("--resume tokenizer differs from the shard tokenizer")
        live_cfg = {**model.config.to_dict(), "vision_pretrained": None}
        ck_cfg = {**ck["model_config"], "vision_pretrained": None}
        d = _first_diff(ck_cfg, live_cfg)
        if d:
            raise ValueError(f"--resume model_config differs: {d}")
        if ema is not None and "ema_updates" not in ck:
            raise ValueError("--resume checkpoint has no EMA state")
        model.load_state_dict(ck["live_state_dict"], strict=True)
        if ema is not None:
            ema.shadow.load_state_dict(ck["model_state_dict"], strict=True)
            ema.updates = int(ck["ema_updates"])
        overrides = load_optimizer_config_wins(optimizer, ck["optimizer_state_dict"])
        if "scaler_state_dict" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler_state_dict"])
        step, epoch = int(ck["global_step"]), int(ck.get("epoch", 0))
        best = float(ck.get("best_score") if ck.get("best_score") is not None else -1.0)
        print(f"[resume] {args.resume} at step={step} epoch={epoch} best={best:.4f}", flush=True)
        for note in overrides:
            print(f"[resume] override {note}", flush=True)
        del ck  # ~2.9 GB of host RAM

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    total_params = model.parameter_summary()["total"] / 1e6
    print(f"[train_v3:{stage}] params={total_params:.2f}M trainable={trainable:.2f}M device={device} "
          f"mode={modality_mode} steps={step}/{total_steps}", flush=True)

    metrics_file = args.output / "metrics.jsonl"
    t_wall = t_log = time.perf_counter()
    seen_log = micro = skipped = acc = micro_log = kd_log = 0
    loss_acc = torch.zeros((), device=device)
    grad_norm = torch.zeros(())
    result: dict[str, Any] = {"stage": stage, "start_step": step}

    def ckpt(path: Path, metrics: dict[str, Any], *, live: bool) -> None:
        save_v3_checkpoint(
            path, model, tokenizer, stage=stage, step=step, epoch=epoch, metrics=metrics, train_config=cfg_yaml,
            optimizer=optimizer if live else None, scaler=scaler if live else None, ema=ema, best_score=best,
        )

    set_stage_train_modes(model, stage)
    optimizer.zero_grad(set_to_none=True)
    done = step >= total_steps
    while not done:
        tr_ds.set_epoch(epoch)
        epoch += 1
        n_batches = 0
        for batch in tr_loader:
            n_batches += 1
            inputs = _batch_inputs(batch, device, use_vision=need_vision, use_strokes=need_strokes)
            l2r = batch["l2r_tokens"].to(device, non_blocking=True)
            l2r_m = batch["l2r_mask"].to(device, non_blocking=True)
            r2l = batch["r2l_tokens"].to(device, non_blocking=True)
            r2l_m = batch["r2l_mask"].to(device, non_blocking=True)
            l2r_in = corrupt_decoder_inputs(l2r[:, :-1], prob=corrupt, vocab_size=len(tokenizer))
            r2l_in = corrupt_decoder_inputs(r2l[:, :-1], prob=corrupt, vocab_size=len(tokenizer))

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    l2r_in, l2r_m[:, :-1], r2l_decoder_input=r2l_in, r2l_token_padding_mask=r2l_m[:, :-1],
                    modality_mode=modality_mode, vision_drop_prob=v_drop, stroke_drop_prob=s_drop, **inputs,
                )
                loss = compute_seq_ce(out["logits"].float(), l2r[:, 1:], tokenizer.pad_id, label_smoothing)
                if r2l_weight > 0:
                    loss = loss + r2l_weight * compute_seq_ce(out["r2l_logits"].float(), r2l[:, 1:], tokenizer.pad_id,
                                                              label_smoothing)
                aux = out["aux"]
                rows = aux.get("undropped_both")
                if (kd_s > 0 or kd_v > 0) and rows is not None and bool(rows.any()):
                    kd_log += 1
                    valid = l2r[rows, 1:].ne(tokenizer.pad_id)
                    p_t = F.softmax(out["logits"][rows].detach().float() / kd_temp, dim=-1)
                    for w_kd, mem_key, mask_key in ((kd_s, "stroke_mem", "stroke_mask"), (kd_v, "vision_mem", "vision_mask")):
                        if w_kd <= 0:
                            continue
                        st = model.decoder(l2r_in[rows], aux[mem_key][rows], aux[mask_key][rows], l2r_m[rows, :-1])
                        kl = F.kl_div(F.log_softmax(st.float() / kd_temp, dim=-1), p_t, reduction="none").sum(-1)
                        loss = loss + w_kd * (kd_temp ** 2) * (kl * valid).sum() / valid.sum().clamp_min(1)
            n = len(batch["normalized_latex"])
            scaler.scale(loss * n if samples_per_step else loss / grad_accum).backward()
            loss_acc += loss.detach().float() * n
            seen_log += n
            acc += n
            micro += 1
            micro_log += 1
            if (acc < samples_per_step) if samples_per_step else (micro % grad_accum):
                continue

            scaler.unscale_(optimizer)
            if samples_per_step:  # per-sample mean over the window, whatever the micro-batch sizes were
                torch._foreach_mul_([p.grad for p in model.parameters() if p.grad is not None], 1.0 / acc)
            acc = 0
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
            if not bool(torch.isfinite(grad_norm)):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
            mult = lr_multiplier(step, total_steps, warmup, min_lr_ratio)
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * mult
            prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled() and scaler.get_scale() < prev_scale:
                skipped += 1
                continue
            if ema is not None:
                ema.update(model)
            step += 1

            if step % log_every == 0 or step == total_steps:
                dt = max(time.perf_counter() - t_log, 1e-3)
                kd_cov = f"kd={kd_log / max(micro_log, 1):.1%} of {micro_log} micro " if (kd_s > 0 or kd_v > 0) else ""
                print(f"[{stage}] step {step}/{total_steps} ep={epoch} loss={float(loss_acc) / max(seen_log, 1):.4f} "
                      f"gnorm={float(grad_norm):.2f} lr={optimizer.param_groups[0]['lr']:.2e} "
                      f"rate={seen_log / dt:.1f} ex/s {kd_cov}{_vram_report(device)} skip={skipped}", flush=True)
                t_log = time.perf_counter()
                seen_log = micro_log = kd_log = 0
                loss_acc.zero_()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()  # peaks are per log window, not since launch

            bench = args.bench_steps > 0
            if not bench and (step % save_every == 0 or step % eval_every == 0 or step == total_steps):
                ckpt(args.output / "recovery.pt", {"step": step}, live=True)
            if not bench and snapshot_every > 0 and step % snapshot_every == 0:
                ckpt(args.output / f"snapshot_step{step:07d}.pt", {"step": step}, live=False)
            if not bench and (step % eval_every == 0 or step == total_steps):
                if device.type == "cuda":
                    torch.cuda.empty_cache()  # eval needs far larger blocks than training; never stack both pools
                    torch.cuda.reset_peak_memory_stats()
                eval_model = ema.shadow if ema is not None else model
                rec: dict[str, Any] = {"step": step, "epoch": epoch, "skipped_steps": skipped}
                for split, loader in val_loaders.items():
                    rec[split] = greedy_eval_v3(eval_model, loader, tokenizer, device, modality_mode=eval_mode, max_samples=val_max)
                for m, loader in extra_loaders.items():
                    rec[f"val_crohme_{m}_only"] = greedy_eval_v3(eval_model, loader, tokenizer, device, modality_mode=m, max_samples=val_max)
                score = 0.5 * rec["val_crohme"]["exact"] + 0.5 * rec["val_mw"]["exact"]
                rec["score"] = score
                with metrics_file.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                print(f"[{stage}:eval@{step}] eval-only {_vram_report(device)}", flush=True)
                vc, vm = rec["val_crohme"], rec["val_mw"]
                print(f"[{stage}:eval@{step}] CROHME={vc['exact']:.2%} (cer={vc['token_cer']:.2%}, n={vc['samples']}) "
                      f"| MW={vm['exact']:.2%} (cer={vm['token_cer']:.2%}, n={vm['samples']}) | avg={score:.2%}", flush=True)
                if score > best:
                    best = score
                    ckpt(args.output / "best.pt", rec, live=False)
                    print(f"[{stage}] saved best.pt at step {step} (avg={score:.2%})", flush=True)
                ckpt(args.output / "recovery.pt", rec, live=True)
                result["last_eval"] = rec
                set_stage_train_modes(model, stage)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                t_log = time.perf_counter()

            if args.max_wall_minutes > 0 and (time.perf_counter() - t_wall) / 60.0 >= args.max_wall_minutes:
                print(f"[{stage}] wall-clock limit reached at step {step}{'' if bench else '; saving recovery.pt'}", flush=True)
                if not bench:  # a bench honours the limit but never writes checkpoints
                    ckpt(args.output / "recovery.pt", {"paused": True, "step": step}, live=True)
                result.update(step=step, paused=True, best=best, skipped=skipped)
                return result
            if step >= total_steps:
                done = True
                break
        if n_batches == 0:
            raise RuntimeError("Training loader produced 0 batches in an epoch")

    print(f"[{stage}] DONE in {(time.perf_counter() - t_wall) / 60:.1f}m | best_avg={best:.2%} | skipped={skipped}", flush=True)
    result.update(step=step, best=best, skipped=skipped)
    return result


def main(argv: Sequence[str] | None = None) -> Any:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "soup":
        sp = argparse.ArgumentParser(prog="v3.train_v3 soup", description="Uniform/weighted soup of v3 checkpoints")
        sp.add_argument("--checkpoint", type=Path, action="append", required=True)
        sp.add_argument("--weights", type=float, nargs="*", default=None)
        sp.add_argument("--output", type=Path, required=True)
        sp.add_argument("--require-same-step", action="store_true")
        sp.add_argument("--overwrite", action="store_true")
        a = sp.parse_args(argv[1:])
        info = soup_v3_checkpoints(a.checkpoint, a.output, weights=a.weights,
                                   require_same_step=a.require_same_step, overwrite=a.overwrite)
        print(json.dumps(info, indent=2))
        return info
    args = build_arg_parser().parse_args(argv)
    if args.gpu_smoke:
        res = gpu_smoke(preset=args.preset, batch_size=args.batch_size or 4, width=args.width, seq_len=args.seq_len,
                        pretrained=not args.no_pretrained)
        print(json.dumps(res, indent=2))
        return res
    return train(args)


if __name__ == "__main__":
    main()
