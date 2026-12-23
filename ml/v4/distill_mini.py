"""InkTeX v4-Mini: 2-teacher sequence KD (v4 Base + v3 Tiny -> the ``v4_mini`` preset, ~60M params, ~119 MB FP16).

Loss, per decoding direction (L2R, plus ``r2l_weight`` x R2L), on non-padding target tokens only::

    alpha * T^2 * KL(p_teacher^T || q_student^T) + (1 - alpha) * CE(labels, q_student)

The KL is exact over the full vocabulary (443 tokens), so there is no top-K truncation.

Teacher modes:
  - ``ensemble``:    both frozen teachers on every micro-batch, KL to ``0.5 * p_v4 + 0.5 * p_v3``.
  - ``alternating``: one teacher per micro-batch, v4 / v3 in turn. For the same batch,
                     ``0.5 KL(p_v4||q) + 0.5 KL(p_v3||q) = KL(mean p||q) + JSD(p_v4, p_v3)`` and the JSD does not depend on the
                     student, so the expected gradient equals ``ensemble`` at one teacher forward per micro-batch (more noise).

Teachers always read the full bimodal input; the student gets modality dropout, so rows that lost a modality are distilled from
the privileged teacher (this replaces the mutual KD of ``v3.train_v3``). ``warm_start: true`` copies evenly spaced teacher layers.

Checkpoints are plain ``inktex-v3-checkpoint-v1`` files: ``load_v3_checkpoint``, ``v3.eval_v3`` and the exporters read them as is.
Evaluation only ever reads the locked ``val_crohme`` / ``val_mw`` shard splits.

CLI (from ``ml/``):
  python -m v4.distill_mini --config configs/v4_mini_distill_pilot.yaml --output E:/.../phase8_distill_mini/pilot
  python -m v4.distill_mini --config ... --output ... --resume E:/.../recovery.pt
  python -m v4.distill_mini --config ... --output bench_dir --bench-steps 20     # ensemble vs alternating
"""
from __future__ import annotations

import argparse
from functools import partial
import gc
import json
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from v2.soup_v2 import _first_diff, sha256_file
from v2.train_v2 import MixedSplitV2Dataset, ModelEMA, compute_seq_ce, lr_multiplier
from v3.model_v3 import CHECKPOINT_FORMAT_V3, InkTeXV3Model, get_v3_config, load_v3_checkpoint
from v3.shards_v3 import TOKENIZER_FILE_V3, AugmentV3Config, InkTeXV3EvalDataset, InkTeXV3ShardDataset, collate_v3_batch
from v3.tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3
from v3.train_v3 import (
    WidthBucketBatchIterable,
    _amp,
    _batch_inputs,
    _vram_report,
    apply_stage_freezing,
    build_optimizer_groups_v3,
    greedy_eval_v3,
    load_optimizer_config_wins,
    save_v3_checkpoint,
    set_stage_train_modes,
)

STAGE = "distill_mini"
TEACHER_MODES = ("ensemble", "alternating")
VAL_SPLITS = ("val_crohme", "val_mw")  # locked validation only: this module has no test-set loader


# --------------------------------------------------------------------------- Loss


def kd_ce_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    pad_id: int,
    alpha: float,
    temperature: float,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(alpha * KL + (1 - alpha) * CE, KL, CE)``; KL is T^2-scaled and both are means over non-pad target tokens.

    ``teacher_probs`` are already softened with the same ``temperature`` (see ``TeacherPair.probs``).
    """
    logits = student_logits.float()
    ce = compute_seq_ce(logits, targets, pad_id, label_smoothing)
    valid = targets.ne(pad_id)
    log_q = F.log_softmax(logits[valid] / temperature, dim=-1)
    kl = F.kl_div(log_q, teacher_probs[valid].float(), reduction="sum") / valid.sum().clamp_min(1) * temperature ** 2
    return alpha * kl + (1.0 - alpha) * ce, kl, ce


# --------------------------------------------------------------------------- Convolution layout


def _contiguous_input(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return (args[0].contiguous(memory_format=torch.contiguous_format), *args[1:])


def force_contiguous_depthwise(model: InkTeXV3Model) -> InkTeXV3Model:
    """Feed the ConvNeXt depthwise convs contiguous tensors. Same maths and state_dict, only the memory layout changes.

    timm's NHWC -> NCHW permute leaves channels-last strides, for which cuDNN 9 compiles kernels per input shape: ~1.6 s for each
    new shape against ~1 ms contiguous. Modality dropout varies the encoded row count, so new shapes keep arriving.
    """
    for m in model.vision_encoder.backbone.modules():
        if isinstance(m, nn.Conv2d) and m.groups > 1:
            m.register_forward_pre_hook(_contiguous_input)
    return model


# --------------------------------------------------------------------------- Teachers


class TeacherPair:
    """Two frozen teachers and the ensemble / alternating choice. Not a module: it never reaches an optimizer or checkpoint."""

    def __init__(self, teachers: Sequence[InkTeXV3Model], mode: str):
        if mode not in TEACHER_MODES:
            raise ValueError(f"Unknown teacher_mode {mode!r}; expected one of {TEACHER_MODES}")
        if len(teachers) != 2:
            raise ValueError(f"Expected 2 teachers, got {len(teachers)}")
        if len({t.config.vocab_size for t in teachers}) != 1:
            raise ValueError("Teachers must share one vocabulary")
        self.teachers = [t.eval().requires_grad_(False) for t in teachers]
        self.mode = mode

    def select(self, step: int, micro: int) -> list[int]:
        """Teacher indices for micro-batch ``micro`` of optimizer step ``step``. Adding the step also balances odd accumulation."""
        return [0, 1] if self.mode == "ensemble" else [(step + micro) % 2]

    @torch.no_grad()  # not inference_mode: the KL saves these probabilities for the student's backward
    def probs(
        self,
        which: Sequence[int],
        l2r_in: torch.Tensor,
        l2r_mask: torch.Tensor,
        r2l_in: torch.Tensor,
        r2l_mask: torch.Tensor,
        inputs: dict[str, Any],
        *,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean over ``which`` of the temperature-softened L2R and R2L distributions."""
        total: list[torch.Tensor] | None = None
        for i in which:
            out = self.teachers[i](l2r_in, l2r_mask, r2l_in, r2l_mask, modality_mode="auto", **inputs)
            cur = [F.softmax(out[k].float() / temperature, dim=-1) / len(which) for k in ("logits", "r2l_logits")]
            total = cur if total is None else [a + b for a, b in zip(total, cur)]
        assert total is not None
        return total[0], total[1]


def load_teachers(paths: Sequence[Path], tokenizer: LatexTokenizerV3, device: torch.device, mode: str) -> TeacherPair:
    """Load frozen teachers (bf16 weights on CUDA) and check that they speak exactly the shard vocabulary."""
    models = []
    for path in paths:
        model, tok, _ = load_v3_checkpoint(path, "cpu")
        if tok.to_dict() != tokenizer.to_dict():
            raise ValueError(f"Teacher tokenizer differs from the shard tokenizer: {path}")
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            model.to(torch.bfloat16)
        models.append(force_contiguous_depthwise(model).to(device))
    return TeacherPair(models, mode)


# --------------------------------------------------------------------------- Warm start


def layer_map(n_src: int, n_dst: int) -> list[int]:
    """Evenly spaced source layers including the first and last (a single target layer takes the last one)."""
    if not 1 <= n_dst <= n_src:
        raise ValueError(f"Cannot pick {n_dst} of {n_src} layers")
    return [n_src - 1] if n_dst == 1 else [round(i * (n_src - 1) / (n_dst - 1)) for i in range(n_dst)]


@torch.no_grad()
def warm_start_from_teacher(student: InkTeXV3Model, teacher: InkTeXV3Model) -> dict[str, Any]:
    """Copy every same-shape teacher tensor into the student, subsampling the four layer stacks with ``layer_map``.

    The vision backbone keeps its ImageNet init. FPN tensors whose shape depends on the backbone, and LoRA factors, stay fresh.
    """
    s, t = student.config, teacher.config
    stacks = {
        "stroke_encoder.blocks.": layer_map(t.stroke_layers, s.stroke_layers),
        "vision_encoder.global_blocks.": layer_map(t.vision_global_layers, s.vision_global_layers),
        "fusion.blocks.": layer_map(t.fusion_layers, s.fusion_layers),
        "decoder.layers.": layer_map(t.decoder_layers, s.decoder_layers),
    }
    src = teacher.state_dict()
    copied, fresh, total = 0, [], 0
    for name, param in student.named_parameters():  # tied embedding / output appear once
        total += param.numel()
        key = name
        for prefix, picks in stacks.items():
            if name.startswith(prefix):
                idx, rest = name[len(prefix):].split(".", 1)
                key = f"{prefix}{picks[int(idx)]}.{rest}"
        if name.startswith("vision_encoder.backbone.") or "lora_" in name or key not in src or src[key].shape != param.shape:
            fresh.append(name)
            continue
        param.copy_(src[key].to(param))
        copied += param.numel()
    return {"copied_params": copied, "total_params": total, "layers": {k.rstrip("."): v for k, v in stacks.items()},
            "fresh_outside_backbone": [n for n in fresh if not n.startswith("vision_encoder.backbone.") and "lora_" not in n]}


# --------------------------------------------------------------------------- One micro-batch


def micro_loss(
    student: InkTeXV3Model,
    teachers: TeacherPair,
    which: Sequence[int],
    batch: dict[str, Any],
    device: torch.device,
    cfg: dict[str, Any],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss, L2R KL, L2R CE)`` of one micro-batch; the graph reaches the student only."""
    inputs = _batch_inputs(batch, device, use_vision=True, use_strokes=True)
    l2r, l2r_m, r2l, r2l_m = (batch[k].to(device, non_blocking=True) for k in ("l2r_tokens", "l2r_mask", "r2l_tokens", "r2l_mask"))
    seqs = (l2r[:, :-1], l2r_m[:, :-1], r2l[:, :-1], r2l_m[:, :-1])
    temperature, r2l_weight = float(cfg["temperature"]), float(cfg.get("r2l_weight", 0.5))
    use_amp, amp_dtype = _amp(device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        p_l2r, p_r2l = teachers.probs(which, *seqs, inputs, temperature=temperature)
        out = student(*seqs, modality_mode="auto", vision_drop_prob=float(cfg.get("vision_drop_prob", 0.0)),
                      stroke_drop_prob=float(cfg.get("stroke_drop_prob", 0.0)), **inputs)
    kw = {"pad_id": pad_id, "alpha": float(cfg["alpha"]), "temperature": temperature,
          "label_smoothing": float(cfg.get("label_smoothing", 0.0))}
    loss, kl, ce = kd_ce_loss(out["logits"], p_l2r, l2r[:, 1:], **kw)
    if r2l_weight > 0:
        loss = loss + r2l_weight * kd_ce_loss(out["r2l_logits"], p_r2l, r2l[:, 1:], **kw)[0]
    return loss, kl.detach(), ce.detach()


# --------------------------------------------------------------------------- Setup


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    kd = cfg["train"]
    if kd["teacher_mode"] not in TEACHER_MODES:
        raise ValueError(f"teacher_mode must be one of {TEACHER_MODES}")
    if not 0.0 <= float(kd["alpha"]) <= 1.0 or float(kd["temperature"]) <= 0:
        raise ValueError("alpha must be in [0, 1] and temperature > 0")
    return cfg


def make_train_loader(cfg: dict[str, Any], tokenizer: LatexTokenizerV3, device: torch.device) -> tuple[Any, DataLoader]:
    """Same split mixing, augmentation and per-width batching as ``v3.train_v3``."""
    tr, seed = cfg["train"], int(cfg.get("seed", 1337))
    aug = AugmentV3Config.from_dict(tr.get("augment"))
    specs = tr["train_splits"]
    if any(str(s["split"]).startswith(("val", "test")) for s in specs):
        raise ValueError(f"train_splits must be training splits, got {[s['split'] for s in specs]}")
    subs = [
        InkTeXV3ShardDataset(
            cfg["shards"], s["split"], tokenizer, need_vision=True, need_strokes=True, train=True, seed=seed + i * 17,
            shuffle_buffer=int(tr.get("shuffle_buffer", 2048)), max_seq_tokens=int(tr.get("max_seq_tokens", MAX_SEQ_TOKENS_V3)),
            clean_human_only=bool(tr.get("clean_human_only", False)), allowed_sources=tr.get("allowed_sources"),
            source_upsample=tr.get("source_upsample"), augment=aug,
        )
        for i, s in enumerate(specs)
    ]
    collate = partial(collate_v3_batch, pad_id=tokenizer.pad_id, static_buckets=True)
    ds = WidthBucketBatchIterable(MixedSplitV2Dataset(subs, [float(s.get("weight", 1.0)) for s in specs], seed=seed),
                                  int(tr["batch_size"]), collate, tr.get("batch_size_by_width"))
    workers = int(tr.get("num_workers", 8))
    extra = {"prefetch_factor": int(tr.get("prefetch_factor", 4))} if workers else {}
    return ds, DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=device.type == "cuda", **extra)


def make_val_loader(cfg: dict[str, Any], split: str, tokenizer: LatexTokenizerV3, mode: str) -> DataLoader:
    if split not in VAL_SPLITS:
        raise ValueError(f"{split!r} is not a locked validation split {VAL_SPLITS}")
    ds = InkTeXV3EvalDataset(cfg["shards"], split, tokenizer, need_vision=mode != "stroke", need_strokes=mode != "vision")
    collate = partial(collate_v3_batch, pad_id=tokenizer.pad_id, static_buckets=True)
    return DataLoader(ds, batch_sampler=ds.width_bucket_batches(int(cfg["train"].get("val_batch_size", 16))), num_workers=0,
                      collate_fn=collate)


def build_student(cfg: dict[str, Any], vocab_size: int, *, pretrained: bool) -> InkTeXV3Model:
    over = dict(cfg.get("model", {}))
    preset = over.pop("preset", "v4_mini")
    if not pretrained:
        over["vision_pretrained"] = False
    return force_contiguous_depthwise(InkTeXV3Model(get_v3_config(preset, vocab_size=vocab_size, **over)))


def prepare_student(student: InkTeXV3Model, cfg: dict[str, Any], device: torch.device) -> torch.optim.Optimizer:
    tr = cfg["train"]
    student.set_grad_checkpointing(bool(tr.get("grad_checkpointing", False)))
    apply_stage_freezing(student, "stage_b_bimodal")  # everything but FiLM / style encoder / LoRA (personalization stays off)
    student.to(device)
    for p in student.parameters():
        if p.requires_grad:  # persistent buffers: grads re-allocated each step end up between activations and fragment the pool
            p.grad = torch.zeros_like(p)
    set_stage_train_modes(student, "stage_b_bimodal")
    groups = build_optimizer_groups_v3(
        student, lr=float(tr["lr"]), stroke_lr=tr.get("stroke_lr"), vision_lr=tr.get("vision_lr"),
        vision_backbone_lr=tr.get("vision_backbone_lr"), decoder_lr=tr.get("decoder_lr"),
        weight_decay=float(tr.get("weight_decay", 0.05)),
    )
    return torch.optim.AdamW(groups, betas=tuple(tr.get("betas", (0.9, 0.98))), fused=device.type == "cuda")


def setup_device(cfg: dict[str, Any], device: torch.device) -> None:
    torch.manual_seed(int(cfg.get("seed", 1337)))
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Past the physical 12 GB, Windows silently spills into shared memory. Under a cap the allocator drops cached blocks first
    # and then raises, so the budget is enforced instead of only measured.
    cap = float(cfg["train"].get("vram_cap_gb", 0) or 0)
    if cap > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 1024**3 / torch.cuda.get_device_properties(0).total_memory))


# --------------------------------------------------------------------------- Training


def optimizer_step(student: InkTeXV3Model, optimizer: torch.optim.Optimizer, samples: int, mult: float, clip: float) -> float | None:
    """Per-sample mean of the accumulated gradients, clip, step. Returns the grad norm, or None for a skipped non-finite step."""
    params = [p for p in student.parameters() if p.grad is not None]
    torch._foreach_mul_([p.grad for p in params], 1.0 / samples)
    norm = float(nn.utils.clip_grad_norm_(params, clip))
    finite = norm == norm and norm != float("inf")
    if finite:
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * mult
        optimizer.step()
    optimizer.zero_grad(set_to_none=False)
    return norm if finite else None


def endless_batches(ds: Any, loader: DataLoader, start_epoch: int) -> Iterator[tuple[int, dict[str, Any]]]:
    epoch = start_epoch
    while True:
        ds.set_epoch(epoch)
        epoch += 1
        empty = True
        for batch in loader:
            empty = False
            yield epoch, batch
        if empty:
            raise RuntimeError("Training loader produced 0 batches in an epoch")


def train(cfg: dict[str, Any], output: Path, *, resume: Path | None = None, device: torch.device | None = None,
          max_steps: int = 0) -> dict[str, Any]:
    """Distill to ``total_steps``. ``max_steps`` > 0 stops early (with a recovery.pt) without changing the LR schedule."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = cfg["train"]
    setup_device(cfg, device)
    output.mkdir(parents=True, exist_ok=True)
    if resume is None and (output / "recovery.pt").exists():
        raise FileExistsError(f"{output} already holds a run: pass --resume {output / 'recovery.pt'} or use another --output")
    tokenizer = LatexTokenizerV3.load(Path(cfg["shards"]) / TOKENIZER_FILE_V3)
    paths = [Path(p) for p in cfg["teachers"]]
    provenance = {**cfg, "teacher_sha256": [sha256_file(p) for p in paths]}
    teachers = load_teachers(paths, tokenizer, device, str(tr["teacher_mode"]))

    student = build_student(cfg, len(tokenizer), pretrained=resume is None)
    if resume is None and bool(tr.get("warm_start", True)):
        info = warm_start_from_teacher(student, teachers.teachers[0])
        print(f"[{STAGE}] warm start: {info['copied_params'] / 1e6:.2f}M of {info['total_params'] / 1e6:.2f}M params copied, "
              f"layers={info['layers']}, fresh={info['fresh_outside_backbone']}", flush=True)
    optimizer = prepare_student(student, cfg, device)
    ema = ModelEMA(student, decay=float(tr.get("ema_decay", 0.999)))

    step = epoch = skipped = 0
    best = -1.0
    if resume is not None:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck.get("format") != CHECKPOINT_FORMAT_V3 or ck.get("stage") != STAGE or "optimizer_state_dict" not in ck:
            raise ValueError(f"--resume needs a {STAGE} recovery.pt: {resume}")
        if ck["tokenizer"] != tokenizer.to_dict():
            raise ValueError("--resume tokenizer differs from the shard tokenizer")
        diff = _first_diff({**ck["model_config"], "vision_pretrained": None}, {**student.config.to_dict(), "vision_pretrained": None})
        if diff:
            raise ValueError(f"--resume model_config differs: {diff}")
        if ck["train_config"]["teacher_sha256"] != provenance["teacher_sha256"]:
            raise ValueError("--resume teachers differ from the checkpoint's teachers")
        student.load_state_dict(ck["live_state_dict"], strict=True)
        ema.shadow.load_state_dict(ck["model_state_dict"], strict=True)
        ema.updates = int(ck["ema_updates"])
        for note in load_optimizer_config_wins(optimizer, ck["optimizer_state_dict"]):
            print(f"[resume] override {note}", flush=True)
        step, epoch, best = int(ck["global_step"]), int(ck["epoch"]), float(ck["best_score"])
        print(f"[resume] {resume} at step={step} epoch={epoch} best={best:.4f}", flush=True)
        del ck

    total = int(tr["total_steps"])
    stop = min(total, max_steps) if max_steps > 0 else total
    samples_per_step = int(tr["samples_per_step"])
    warmup, min_lr = int(tr["warmup_steps"]), float(tr.get("min_lr_ratio", 0.05))
    eval_every, save_every, log_every = (int(tr.get(k, d)) for k, d in (("eval_every_steps", 500), ("save_every_steps", 250),
                                                                        ("log_every_steps", 25)))
    val_max = int(tr.get("val_max_samples", 0) or 0) or None
    ds, loader = make_train_loader(cfg, tokenizer, device)
    val_loaders = {s: make_val_loader(cfg, s, tokenizer, "auto") for s in VAL_SPLITS}

    def ckpt(name: str, metrics: dict[str, Any], *, live: bool) -> None:
        save_v3_checkpoint(output / name, student, tokenizer, stage=STAGE, step=step, epoch=epoch, metrics=metrics,
                           train_config=provenance, optimizer=optimizer if live else None, ema=ema, best_score=best)

    def evaluate(final: bool) -> dict[str, Any]:
        nonlocal best
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rec: dict[str, Any] = {"step": step, "epoch": epoch, "samples_seen": seen_total, "skipped_steps": skipped}
        for split, val in val_loaders.items():
            rec[split] = greedy_eval_v3(ema.shadow, val, tokenizer, device, max_samples=val_max)
        for mode in tr.get("final_eval_modes", []) if final else []:
            for split in VAL_SPLITS:
                rec[f"{split}_{mode}_only"] = greedy_eval_v3(ema.shadow, make_val_loader(cfg, split, tokenizer, mode), tokenizer, device,
                                                             modality_mode=mode, max_samples=val_max)
        rec["score"] = 0.5 * (rec["val_crohme"]["exact"] + rec["val_mw"]["exact"])
        rec["eval_seconds"] = round(time.perf_counter() - t0, 1)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        vc, vm = rec["val_crohme"], rec["val_mw"]
        print(f"[{STAGE}:eval@{step}] CROHME={vc['exact']:.2%} (cer={vc['token_cer']:.2%}) | MW={vm['exact']:.2%} "
              f"(cer={vm['token_cer']:.2%}) | avg={rec['score']:.2%} | {rec['eval_seconds']}s {_vram_report(device)}", flush=True)
        if rec["score"] > best:
            best = rec["score"]
            ckpt("best.pt", rec, live=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return rec

    summary = student.parameter_summary()
    print(f"[{STAGE}] student={summary['total'] / 1e6:.2f}M mode={teachers.mode} device={device} steps={step}/{stop} (schedule {total})",
          flush=True)
    seen_total = seen_log = 0
    result: dict[str, Any] = {"start_step": step, "params": summary}
    if step == 0 and bool(tr.get("eval_at_start", False)):
        result["last_eval"] = evaluate(False)
    sums = torch.zeros(3, device=device)
    used = [0, 0]
    t_start = t_log = time.perf_counter()
    batches = endless_batches(ds, loader, epoch)
    acc = micro = 0
    peak = 0.0
    while step < stop:
        epoch, batch = next(batches)
        n = len(batch["normalized_latex"])
        which = teachers.select(step, micro)
        loss, kl, ce = micro_loss(student, teachers, which, batch, device, tr, tokenizer.pad_id)
        (loss * n).backward()
        sums += torch.stack([loss.detach(), kl, ce]) * n
        for i in which:
            used[i] += n
        acc, micro, seen_log = acc + n, micro + 1, seen_log + n
        if acc < samples_per_step:
            continue
        norm = optimizer_step(student, optimizer, acc, lr_multiplier(step, total, warmup, min_lr), float(tr.get("grad_clip", 1.0)))
        seen_total += acc
        acc = micro = 0
        if norm is None:
            skipped += 1
            if skipped > 50:
                raise RuntimeError("More than 50 non-finite optimizer steps")
            continue
        ema.update(student)
        step += 1

        if step % log_every == 0 or step == stop:
            loss_v, kl_v, ce_v = (sums / max(seen_log, 1)).tolist()
            dt = max(time.perf_counter() - t_log, 1e-3)
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_reserved() / 1024**3)
            print(f"[{STAGE}] step {step}/{stop} ep={epoch} loss={loss_v:.4f} kl={kl_v:.4f} ce={ce_v:.4f} gnorm={norm:.2f} "
                  f"lr={optimizer.param_groups[0]['lr']:.2e} rate={seen_log / dt:.1f} ex/s teachers={used} {_vram_report(device)} "
                  f"skip={skipped}", flush=True)
            sums.zero_()
            seen_log = 0
            t_log = time.perf_counter()
        did_eval = step % eval_every == 0 or step == stop
        if did_eval:
            result["last_eval"] = evaluate(step == stop)
            set_stage_train_modes(student, "stage_b_bimodal")
        if did_eval or step % save_every == 0:
            ckpt("recovery.pt", result["last_eval"] if did_eval else {"step": step}, live=True)
            t_log, seen_log = time.perf_counter(), 0
            sums.zero_()

    ckpt("latest.pt", result.get("last_eval", {}), live=False)
    result.update(step=step, best=best, skipped=skipped, samples_seen=seen_total, samples_per_teacher=used,
                  peak_reserved_gib=round(peak, 2), wall_minutes=round((time.perf_counter() - t_start) / 60, 2))
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{STAGE}] DONE step={step} best_avg={best:.2%} in {result['wall_minutes']}m peak_reserved={peak:.2f}GB", flush=True)
    return result


# --------------------------------------------------------------------------- Throughput / VRAM benchmark


def benchmark(cfg: dict[str, Any], output: Path, *, steps: int, device: torch.device) -> dict[str, Any]:
    """Time ``steps`` optimizer steps of each teacher mode on the SAME preloaded micro-batches (real width mix, GPU cost only)."""
    setup_device(cfg, device)
    tr = cfg["train"]
    tokenizer = LatexTokenizerV3.load(Path(cfg["shards"]) / TOKENIZER_FILE_V3)
    ds, loader = make_train_loader(cfg, tokenizer, device)
    warm = 3
    windows: list[list[dict[str, Any]]] = [[]]
    t0, t_first, loaded, first = time.perf_counter(), 0.0, 0, 0
    for _, batch in endless_batches(ds, loader, 0):
        n = len(batch["normalized_latex"])
        if not loaded:
            t_first, first = time.perf_counter(), n
        loaded += n
        windows[-1].append(batch)
        if sum(len(b["normalized_latex"]) for b in windows[-1]) >= int(tr["samples_per_step"]):
            if len(windows) == steps + warm:
                break
            windows.append([])
    res: dict[str, Any] = {"steps": steps, "samples_per_step": tr["samples_per_step"], "batch_size_by_width": tr.get("batch_size_by_width"),
                           "loader_first_batch_s": round(t_first - t0, 1),
                           "loader_samples_per_s": round((loaded - first) / (time.perf_counter() - t_first), 1), "modes": {}}
    del loader
    teachers = load_teachers([Path(p) for p in cfg["teachers"]], tokenizer, device, "ensemble")
    for timed, mode in ((False, "ensemble"), (True, "ensemble"), (True, "alternating")):  # untimed pass: per-shape kernel setup
        teachers.mode = mode
        torch.manual_seed(0)
        student = build_student(cfg, len(tokenizer), pretrained=False)
        warm_start_from_teacher(student, teachers.teachers[0])
        optimizer = prepare_student(student, cfg, device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        n_samples, start = 0, 0.0
        for step, window in enumerate(windows):
            if step == warm:
                torch.cuda.synchronize()
                start = time.perf_counter()
            size = 0
            for micro, batch in enumerate(window):
                n = len(batch["normalized_latex"])
                loss, _, _ = micro_loss(student, teachers, teachers.select(step, micro), batch, device, tr, tokenizer.pad_id)
                (loss * n).backward()
                size += n
            optimizer_step(student, optimizer, size, 0.01, 1.0)
            n_samples += size if step >= warm else 0
        torch.cuda.synchronize()
        dt = time.perf_counter() - start
        gib = 1024**3
        del optimizer, loss
        if not timed:
            continue
        res["modes"][mode] = {
            "samples_per_s": round(n_samples / dt, 2), "steps_per_s": round(steps / dt, 3),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
            "device_used_gib_after": round((lambda f: f[1] - f[0])(torch.cuda.mem_get_info()) / gib, 2),
        }
        print(f"[bench] {mode}: {res['modes'][mode]}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "teacher_mode_bench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Distill InkTeX v4-Mini from v4 Base + v3 Tiny")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this step; the LR schedule still spans total_steps")
    p.add_argument("--bench-steps", type=int, default=0, help="only benchmark ensemble vs alternating for N steps each")
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.bench_steps > 0:
        return benchmark(cfg, a.output, steps=a.bench_steps, device=device)
    return train(cfg, a.output, resume=a.resume, device=device, max_steps=a.max_steps)


if __name__ == "__main__":
    main()
