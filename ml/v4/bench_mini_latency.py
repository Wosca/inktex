"""Size and single-expression latency of InkTeX checkpoints / presets (encoder + KV-cached greedy decode, batch 1).

Inputs are locked ``val_crohme`` + ``val_mw`` rows. Every model decodes the same fixed number of tokens (EOS disabled), so the
numbers compare architectures and do not depend on how well a checkpoint is trained. The first pass warms up and is not timed.

  python -m v4.bench_mini_latency --model "v4 Base=E:/.../soup_bc_top3.pt" --model "v4-Mini=preset:v4_mini" --output latency.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

import torch

from v3.model_v3 import InkTeXV3Model, get_v3_config, load_v3_checkpoint
from v3.shards_v3 import TOKENIZER_FILE_V3, InkTeXV3EvalDataset, collate_v3_batch
from v3.tokenizer_v3 import LatexTokenizerV3
from v3.train_v3 import _amp, _batch_inputs


def load_model(spec: str, vocab_size: int, device: torch.device) -> InkTeXV3Model:
    if spec.startswith("preset:"):
        return InkTeXV3Model(get_v3_config(spec[7:], vocab_size=vocab_size, vision_pretrained=False)).to(device).eval()
    return load_v3_checkpoint(spec, device)[0]


@torch.inference_mode()
def time_model(model: InkTeXV3Model, batches: Sequence[dict[str, Any]], device: torch.device, *, tokens: int, repeats: int) -> dict[str, float]:
    use_amp, amp_dtype = _amp(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    enc: list[float] = []
    dec: list[float] = []
    for rep in range(repeats + 1):
        for batch in batches:
            inputs = _batch_inputs(batch, device, use_vision=True, use_strokes=True)
            sync()
            t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                mem, mask, _ = model.encode(**inputs)
                sync()
                t1 = time.perf_counter()
                model.decoder.decode_greedy_cached(mem, mask, bos_id=1, eos_id=-1, pad_id=0, max_tokens=tokens + 1)
            sync()
            if rep:
                enc.append((t1 - t0) * 1e3)
                dec.append((time.perf_counter() - t1) * 1e3)
    total = [a + b for a, b in zip(enc, dec)]
    return {"encoder_ms": statistics.median(enc), "decode_ms": statistics.median(dec), "total_ms": statistics.median(total),
            "decode_ms_per_token": statistics.median(dec) / tokens, "total_mean_ms": statistics.fmean(total)}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", action="append", required=True, help="NAME=checkpoint.pt or NAME=preset:v4_mini")
    p.add_argument("--shards", type=Path, default=Path("E:/math-recogniser-training/v4-shards"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--samples", type=int, default=20, help="rows per split, evenly spaced")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=24)
    a = p.parse_args(argv)
    device = torch.device(a.device)
    tok = LatexTokenizerV3.load(a.shards / TOKENIZER_FILE_V3)
    batches = []
    for split in ("val_crohme", "val_mw"):
        ds = InkTeXV3EvalDataset(a.shards, split, tok)
        batches += [collate_v3_batch([ds[i * len(ds) // a.samples]], pad_id=tok.pad_id) for i in range(a.samples)]
    res: dict[str, Any] = {"device": str(device), "torch_threads": torch.get_num_threads(), "rows": len(batches), "tokens": a.tokens,
                           "precision": "bf16 autocast" if device.type == "cuda" else "fp32", "models": {}}
    for item in a.model:
        name, spec = item.split("=", 1)
        model = load_model(spec, len(tok), device)
        n = model.parameter_summary()["total"]
        res["models"][name] = {"params": n, "fp16_mb": round(n * 2 / 1e6, 1),
                               **{k: round(v, 2) for k, v in time_model(model, batches, device, tokens=a.tokens, repeats=a.repeats).items()}}
        print(name, res["models"][name], flush=True)
        del model
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
