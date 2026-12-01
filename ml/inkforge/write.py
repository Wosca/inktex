"""Write LaTeX by hand: turn one or more formulas into InkForge handwriting.

Example (from `ml/`):

    python -m inkforge.write "x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}" \\
        --checkpoint ../checkpoints/inkforge_v3_release.pt \\
        --style-bank ../checkpoints/inkforge_v3_writer_styles.npz \\
        --samples 3 --out quadratic.png --jsonl quadratic.jsonl

Each formula goes through the same path as the bulk generator: it is parsed into a
layout tree (fractions, roots, binomials, matrices, cases, aligned lines), every
leaf cell is written by InkForge with one shared writer style, and the cells are
placed in 2D with hand-drawn bars, radicals, and delimiters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.composer import (  # noqa: E402
    StructuredPrompt,
    assemble_structured_strokes,
    parse_unimer_prompt,
    passes_geometry_gate,
    smooth_strokes_catmull_rom,
    synthesize_realistic_times,
)
from inkforge.generate_overnight import (  # noqa: E402
    _load_generator_checkpoint,
    generate_verified_cells,
    sample_writer_latents,
    strokes_to_v1_schema,
)
from inkforge.render import render_contact_sheet  # noqa: E402


def plan_prompt(latex: str, tokenizer) -> StructuredPrompt:
    """Parse a formula into a layout plan, falling back to one cell for short input."""
    prompt = parse_unimer_prompt(latex, tokenizer)
    if prompt is not None:
        return prompt
    text = latex.strip()
    if text and not tokenizer.has_unk(text):
        return StructuredPrompt(kind="single", latex=text, cells=[text], meta={})
    raise ValueError(f"InkForge cannot plan this formula (unsupported token or environment): {latex}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("latex", nargs="+", help="One or more LaTeX formulas (without $ delimiters)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="InkForge v2/v3 checkpoint")
    parser.add_argument("--style-bank", type=Path, help="writer_styles.npz; omit to sample random styles")
    parser.add_argument("--samples", type=int, default=3, help="Handwritten versions per formula")
    parser.add_argument("--temperature", type=float, default=0.38, help="Stroke sampling temperature (0.28-0.50 is typical)")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="Text classifier-free guidance")
    parser.add_argument("--retries", type=int, default=2, help="Rewrites per cell that fails the geometry check")
    parser.add_argument(
        "--max-steps", type=int, default=512,
        help="Pen steps allowed per cell. Spelled names such as \\sin need far more steps than their token count suggests",
    )
    parser.add_argument("--judge-ckpt", type=Path, help="Optional InkTeX v2 checkpoint to verify every cell")
    parser.add_argument(
        "--timing-model", type=Path,
        help="inkforge_timing.pt for timestamps learned from human pen data (default: arc-length heuristic)",
    )
    parser.add_argument("--speed", type=float, help="With --timing-model: fixed speed factor (>1 is faster)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("inkforge_write.png"), help="Contact sheet PNG")
    parser.add_argument("--jsonl", type=Path, help="Optional stroke-latex-v1 JSONL output")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if not 1 <= args.max_steps <= 512:
        parser.error("--max-steps must be between 1 and 512")

    device = torch.device(args.device)
    model, tokenizer, checkpoint = _load_generator_checkpoint(args.checkpoint, device)
    del checkpoint
    bank = np.load(args.style_bank)["mu_bank"] if args.style_bank else None
    timing_model = None
    if args.timing_model:
        from inkforge.timing import load_timing_model, predict_times

        timing_model = load_timing_model(args.timing_model, device)

    judge_model = judge_tok = None
    if args.judge_ckpt:
        from v2.eval_v2 import load_v2_checkpoint

        judge_model, judge_tok, _ = load_v2_checkpoint(args.judge_ckpt, None, device, use_ema=True)
        judge_model.eval()

    prompts: list[StructuredPrompt] = []
    for latex in args.latex:
        try:
            prompts.append(plan_prompt(latex, tokenizer))
        except ValueError as exc:
            parser.error(str(exc))

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    jobs = [(p_idx, s_idx) for p_idx in range(len(prompts)) for s_idx in range(args.samples)]
    zs = sample_writer_latents(len(jobs), model.cfg.style_dim, rng, bank=bank)

    # One writer style per (formula, sample), shared by every cell of that formula.
    flat_cells: list[str] = []
    owners: list[int] = []
    for job_idx, (p_idx, _) in enumerate(jobs):
        for cell in prompts[p_idx].cells:
            flat_cells.append(cell)
            owners.append(job_idx)
    owner_arr = np.asarray(owners)
    cell_strokes, cell_ok = generate_verified_cells(
        model,
        tokenizer,
        flat_cells,
        zs[owner_arr],
        np.full(len(flat_cells), args.temperature, dtype=np.float32),
        device,
        cfg_scale=args.cfg_scale,
        judge_model=judge_model,
        judge_tok=judge_tok,
        max_retries=args.retries,
        rng=rng,
        step_cap=args.max_steps,
    )

    grouped: list[list] = [[] for _ in jobs]
    failed: list[list[str]] = [[] for _ in jobs]
    for cell, strokes, ok, owner in zip(flat_cells, cell_strokes, cell_ok, owners):
        grouped[owner].append(strokes)
        if not ok:
            failed[owner].append(cell)

    tiles = []
    records = []
    for job_idx, (p_idx, s_idx) in enumerate(jobs):
        prompt = prompts[p_idx]
        if failed[job_idx]:
            print(f"[skip] sample {s_idx + 1} of {prompt.latex!r}: cells {failed[job_idx]} failed after {args.retries} retries")
            continue
        assembled = assemble_structured_strokes(prompt, grouped[job_idx], rng)
        if not passes_geometry_gate(prompt.latex, assembled):
            print(f"[skip] sample {s_idx + 1} of {prompt.latex!r}: assembled layout failed the geometry check")
            continue
        smoothed = smooth_strokes_catmull_rom(assembled, subdivisions=2)
        tiles.append((f"[{prompt.meta.get('subkind', prompt.kind)}] {prompt.latex}", smoothed))
        records.append({
            "schemaVersion": "stroke-latex-v1",
            "id": f"inkforge-write:{p_idx}:{s_idx}",
            "latex": prompt.latex,
            "synthetic": True,
            "strokes": strokes_to_v1_schema(
                smoothed,
                predict_times(timing_model, smoothed, rng, speed=args.speed)
                if timing_model is not None
                else synthesize_realistic_times(smoothed, rng),
            ),
            "metadata": {"kind": prompt.kind, "cells": prompt.cells},
        })

    if not tiles:
        sys.exit("No sample passed. Try --retries 4 or a different --seed.")
    render_contact_sheet(tiles, args.out, cols=min(3, len(tiles)), tile_w=520, tile_h=200)
    print(f"[write] {len(tiles)}/{len(jobs)} samples -> {args.out}")
    if args.jsonl:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[write] strokes -> {args.jsonl}")


if __name__ == "__main__":
    main()
