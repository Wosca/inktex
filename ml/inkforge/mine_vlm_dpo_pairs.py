"""Item #2: Multi-Objective Meta Muse Ember 1.1 Rollout Generator & DPO/Adversarial-Gold Miner.

Two cleanly decoupled, resumable stages so RTX 4070 Ti GPU and Meta API never block each other:
  - `--stage generate` (GPU only): samples K=4 InkForge v3 rollouts per prompt from a prompt bank
    (e.g. `targeted_stem_prompts.jsonl`), optionally pre-scores each rollout with InkTeX v3 (`soup_top3.pt`).
  - `--stage judge` (Meta API only): blindly audits all rollouts using Meta `muse-ember-1.1`
    (IMPORTANT anti-sycophancy invariant: rollouts from the SAME prompt are NEVER placed in the
    same contact-sheet image!), emitting:
      1. `dpo_pairs.jsonl`: multi-objective `(chosen, rejected)` pairs for the same prompt
      2. `verified_bank.jsonl`: cleanly verified rollouts (`is_bank_quality`) in `stroke-latex-v1` schema (Item #4)
      3. `adversarial_gold.jsonl`: rows of (2) where InkTeX v3 erred (Item #1)

`strokes` are smoothed and rounded for rendering, the VLM and the banks. They are NOT what the policy sampled.
Each candidate also carries `raw_actions`, the exact inputs of the `star_dpo` DPO loss (little-endian, zlib, base64):
  {"format": "inkforge-raw-actions-v1", "style_z": <f4[style_dim]>,
   "cells": [{"token_ids": [int], "steps": T, "stroke_inputs": <f4[T,7]>, "target_dx": <f4[T]>, "target_dy": <f4[T]>,
              "target_pen": <u1[T]>}]}
with one entry per separately generated cell (one for single-line prompts). `load_dpo_pair_items` turns a
`dpo_pairs.jsonl` row into items for `star_dpo.collate_rollout_items`.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, BinaryIO, Sequence
import zlib

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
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
from inkforge.star_dpo import _load_style_bank, raw_trace_to_inkforge_item  # noqa: E402
from inkforge.verify_openrouter import (  # noqa: E402
    _end_last_line,
    DEFAULT_META_MODELS,
    _RateLimiter,
    _extract_verdict_dict,
    _normalize_for_vlm_compare,
    call_openrouter_audit_grid,
    record_strokes_to_arrays,
    render_blind_audit_grid,
)


RAW_ACTIONS_FORMAT = "inkforge-raw-actions-v1"
_RAW_ARRAYS = {"stroke_inputs": "<f4", "target_dx": "<f4", "target_dy": "<f4", "target_pen": "<u1"}


def _pack_array(arr: Any, dtype: str) -> str:
    return base64.b64encode(zlib.compress(np.asarray(arr, dtype=dtype).tobytes())).decode("ascii")


def _unpack_array(text: str, dtype: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype=dtype).copy()


def encode_raw_actions(cell_traces: Sequence[dict[str, Any]], style_z: np.ndarray) -> dict[str, Any]:
    """Losslessly pack per-cell `{"token_ids", **raw_trace}` dicts (layout in the module docstring)."""
    return {
        "format": RAW_ACTIONS_FORMAT,
        "style_z": _pack_array(style_z, "<f4"),
        "cells": [
            {
                "token_ids": [int(t) for t in tr["token_ids"]],
                "steps": len(tr["target_pen"]),
                **{name: _pack_array(tr[name], dtype) for name, dtype in _RAW_ARRAYS.items()},
            }
            for tr in cell_traces
        ],
    }


def decode_raw_actions(raw: dict[str, Any]) -> list[dict[str, Any] | None]:
    """Inverse of `encode_raw_actions`: one `star_dpo` training item per cell."""
    if raw.get("format") != RAW_ACTIONS_FORMAT:
        raise ValueError(f"Unsupported raw action format {raw.get('format')!r}")
    style_z = _unpack_array(raw["style_z"], "<f4")
    items = []
    for cell in raw["cells"]:
        trace = {name: _unpack_array(cell[name], dtype) for name, dtype in _RAW_ARRAYS.items()}
        trace["stroke_inputs"] = trace["stroke_inputs"].reshape(cell["steps"], -1)
        items.append(raw_trace_to_inkforge_item(trace, cell["token_ids"], style_z))
    return items


def load_dpo_pair_items(pair: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """`(chosen, rejected)` items per cell. The VLM judged whole equations, so a multi-cell pair does not say which cell lost."""
    chosen, rejected = (decode_raw_actions(pair[side]["raw_actions"]) for side in ("chosen", "rejected"))
    return [(w, l) for w, l in zip(chosen, rejected, strict=True) if w is not None and l is not None]


def is_bank_quality(cand: dict[str, Any], *, min_legibility: int = 4) -> bool:
    """Bank rows become training labels, so require a real verdict, an exact read, crisp unclipped ink and sane geometry.

    The default legibility matches the DPO winner rule in `select_best_dpo_pair`.
    """
    v = cand.get("vlm_audit") or {}
    leg = v.get("legibility")
    return (
        not v.get("missing")
        and bool(v.get("ok", False))
        and bool(v.get("exact", False))
        and leg is not None
        and leg >= min_legibility
        and not bool(v.get("overlap_or_clipping", False))
        and bool(cand.get("passes_geometry", False))
    )


def index_pending_prompts(fin: BinaryIO, done_pids: set[str], max_prompts: int = 0) -> list[int]:
    """Byte offsets of the unjudged rows. Parsed strokes cost ~150 KB of Python objects per rollout, so rows stay on disk."""
    offsets: list[int] = []
    while True:
        offset = fin.tell()
        line = fin.readline()
        if not line:
            return offsets
        if not line.strip():
            continue
        try:
            pid = str(json.loads(line).get("prompt_id", ""))
        except ValueError:  # half-written row of a killed run
            print(f"[dpo-judge] WARNING: skipping unreadable rollout row at byte {offset}", flush=True)
            continue
        if pid not in done_pids:
            offsets.append(offset)
            if max_prompts > 0 and len(offsets) >= max_prompts:
                return offsets


def read_prompts_at(fin: BinaryIO, offsets: Sequence[int]) -> list[dict[str, Any]]:
    rows = []
    for offset in offsets:
        fin.seek(offset)
        rows.append(json.loads(fin.readline()))
    return rows


def compute_multi_objective_reward(v: dict[str, Any]) -> float:
    exact = bool(v.get("exact", v.get("ok", False)))
    leg = float(v.get("legibility") if v.get("legibility") is not None else (4.0 if exact else 2.0))
    nat = float(v.get("naturalness") if v.get("naturalness") is not None else 3.5)
    ov = 1.0 if bool(v.get("overlap_or_clipping", False)) else 0.0
    dr = 1.0 if bool(v.get("baseline_drift", False)) else 0.0
    if exact:
        return 10.0 + leg + nat - 3.0 * ov - 1.5 * dr
    return 0.5 * leg + 0.5 * nat - 3.0 * ov - 1.5 * dr


def select_best_dpo_pair(candidates: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Pick highest-reward clean winner vs clearest loser for the same prompt."""
    scored = [(compute_multi_objective_reward(c["vlm_audit"]), c) for c in candidates if "vlm_audit" in c and not c["vlm_audit"].get("missing")]
    if len(scored) < 2:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    best_r, best_c = scored[0]
    bv = best_c["vlm_audit"]
    if not bool(bv.get("exact", bv.get("ok", False))):
        return None
    if bool(bv.get("overlap_or_clipping", False)):
        return None
    if bv.get("legibility") is not None and int(bv["legibility"]) < 4:
        return None

    # Prefer a loser that failed exact match (most informative DPO negative), else quality margin >= 3.0
    worst_r, worst_c = scored[-1]
    wv = worst_c["vlm_audit"]
    if (not bool(wv.get("exact", wv.get("ok", False)))) or bool(wv.get("overlap_or_clipping", False)) or (best_r - worst_r >= 3.0):
        return best_c, worst_c
    return None


@torch.inference_mode()
def run_generate_stage(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    args.rollouts_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_prompt_ids: set[str] = set()
    if args.rollouts_jsonl.is_file():
        with args.rollouts_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_prompt_ids.add(str(json.loads(line).get("prompt_id", "")))
                except Exception:
                    continue

    model, tokenizer, ckpt = _load_generator_checkpoint(args.inkforge_ckpt, device)
    cfg = model.cfg
    del ckpt

    # Pairs store their style for DPO training, so a missing bank must not silently become random styles
    style_bank = _load_style_bank(args.inkforge_ckpt, cfg.style_dim, v3=type(model).__name__ == "InkForgeV3Model", explicit=args.style_bank)

    # Load prompts and parse into StructuredPrompts
    parsed_prompts: list[tuple[dict[str, Any], StructuredPrompt]] = []
    with args.prompts_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = str(rec.get("id", ""))
            if pid in done_prompt_ids:
                continue
            tex = str(rec.get("latex") or rec.get("normalized_latex") or "").strip()
            if not tex:
                continue
            sp = parse_unimer_prompt(tex, tokenizer)
            if sp is None:
                continue
            parsed_prompts.append((rec, sp))
            if args.max_prompts > 0 and len(parsed_prompts) >= args.max_prompts:
                break

    if not parsed_prompts:
        print(f"[dpo-gen] Nothing left to generate (done={len(done_prompt_ids):,}).", flush=True)
        return

    rng = random.Random(args.seed)
    rng.shuffle(parsed_prompts)
    np_rng = np.random.default_rng(args.seed + len(done_prompt_ids))

    # Optional InkTeX v3 pre-scorer (parked or co-resident if VRAM allows; 4070 Ti 12GB fits both InkForge + Tiny v3!)
    v3_model = None
    v3_tok = None
    if args.v3_ckpt and args.v3_ckpt.is_file():
        from v3.model_v3 import load_v3_checkpoint

        v3_model, v3_tok, _ = load_v3_checkpoint(args.v3_ckpt, device=device)
        v3_model.eval()
        print(f"[dpo-gen] Loaded InkTeX v3 co-scorer from {args.v3_ckpt}", flush=True)

    k = int(args.rollouts_per_prompt)
    prompt_batch_size = int(args.prompt_batch_size)
    print(
        f"[dpo-gen] Generating K={k} rollouts/prompt for {len(parsed_prompts):,} prompts "
        f"(batch={prompt_batch_size}) -> {args.rollouts_jsonl}",
        flush=True,
    )

    t0 = time.perf_counter()
    done_prompts = 0
    total_rollouts = 0

    _end_last_line(args.rollouts_jsonl)
    with args.rollouts_jsonl.open("a", encoding="utf-8") as fout:
        for start in range(0, len(parsed_prompts), prompt_batch_size):
            chunk = parsed_prompts[start : start + prompt_batch_size]
            flat_cells: list[str] = []
            cell_owner: list[int] = []  # indexes into expanded (p_idx * k + r_idx)
            expanded_meta: list[tuple[int, int, StructuredPrompt]] = []
            for p_idx, (_, sp) in enumerate(chunk):
                for r_idx in range(k):
                    owner_id = len(expanded_meta)
                    expanded_meta.append((p_idx, r_idx, sp))
                    for c in sp.cells:
                        flat_cells.append(c)
                        cell_owner.append(owner_id)

            n_roll = len(expanded_meta)
            # One style per prompt, so a DPO pair differs in quality and not in writer
            roll_zs = np.repeat(sample_writer_latents(len(chunk), cfg.style_dim, np_rng, bank=style_bank), k, axis=0)
            roll_temps = np_rng.uniform(args.temp_min, args.temp_max, size=(n_roll,)).astype(np.float32)

            cell_zs = roll_zs[np.asarray(cell_owner)]
            cell_temps = roll_temps[np.asarray(cell_owner)]

            raw_traces: dict[int, dict[str, Any]] = {}
            cell_strokes_flat, cell_ok_flat = generate_verified_cells(
                model,
                tokenizer,
                flat_cells,
                cell_zs,
                cell_temps,
                device,
                cfg_scale=args.cfg_scale,
                max_chunk_seqs=args.max_chunk_seqs,
                judge_model=None,
                judge_tok=None,
                max_retries=0,
                cell_owner=cell_owner,
                tiered_judge=False,
                rng=np_rng,
                raw_traces_out=raw_traces,
            )

            grouped_cells: list[list[list[np.ndarray]]] = [[] for _ in range(n_roll)]
            grouped_traces: list[list[dict[str, Any]]] = [[] for _ in range(n_roll)]
            grouped_ok: list[bool] = [True] * n_roll
            for cell_idx, (cst, cok, owner) in enumerate(zip(cell_strokes_flat, cell_ok_flat, cell_owner)):
                grouped_cells[owner].append(cst)
                if cok:
                    grouped_traces[owner].append(raw_traces[cell_idx])
                if not cok:
                    grouped_ok[owner] = False

            per_prompt_cands: list[list[dict[str, Any]]] = [[] for _ in range(len(chunk))]
            flat_for_v3: list[dict[str, Any]] = []

            for owner_id, (p_idx, r_idx, sp) in enumerate(expanded_meta):
                if not grouped_ok[owner_id]:
                    continue
                assembled = assemble_structured_strokes(sp, grouped_cells[owner_id], np_rng)
                geom_ok = bool(passes_geometry_gate(sp.latex, assembled))
                if not assembled:
                    continue
                smoothed = smooth_strokes_catmull_rom(assembled, subdivisions=2)
                times = synthesize_realistic_times(smoothed, np_rng)
                v1_strokes = strokes_to_v1_schema(smoothed, times)
                cand = {
                    "rollout_idx": r_idx,
                    "temp": round(float(roll_temps[owner_id]), 4),
                    "passes_geometry": geom_ok,
                    "style_z": np.round(roll_zs[owner_id].astype(np.float64), 5).tolist(),
                    "strokes": v1_strokes,
                    "raw_actions": encode_raw_actions(grouped_traces[owner_id], roll_zs[owner_id]),
                    "latex": sp.latex,
                    "latexNormalized": sp.latex,
                }
                per_prompt_cands[p_idx].append(cand)
                if v3_model is not None:
                    flat_for_v3.append(cand)

            # Optional InkTeX v3 co-scoring on GPU
            if v3_model is not None and flat_for_v3:
                from inkforge.score_synth_with_v3 import score_chunk

                scored = score_chunk(flat_for_v3, v3_model, v3_tok, device, batch_size=32)
                for cand_ref, info in scored:
                    cand_ref["inktex_v3_score"] = info

            for p_idx, (orig_rec, sp) in enumerate(chunk):
                cands = per_prompt_cands[p_idx]
                if not cands:
                    continue
                out_row = {
                    "prompt_id": str(orig_rec.get("id", f"p_{start + p_idx}")),
                    "latex": sp.latex,
                    "source_category": orig_rec.get("category") or orig_rec.get("bucket") or "",
                    "kind": sp.kind,
                    "subkind": sp.meta.get("subkind", sp.kind),
                    "candidates": [
                        {
                            "rollout_idx": c["rollout_idx"],
                            "temp": c["temp"],
                            "passes_geometry": c["passes_geometry"],
                            "style_z": c["style_z"],
                            "strokes": c["strokes"],
                            "raw_actions": c["raw_actions"],
                            **({"inktex_v3_score": c["inktex_v3_score"]} if "inktex_v3_score" in c else {}),
                        }
                        for c in cands
                    ],
                }
                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                done_prompts += 1
                total_rollouts += len(cands)
            fout.flush()

            elapsed = max(1e-6, time.perf_counter() - t0)
            print(
                f"[dpo-gen] {done_prompts:,}/{len(parsed_prompts):,} prompts | "
                f"{total_rollouts:,} rollouts | {total_rollouts/elapsed:.1f} rollouts/s",
                flush=True,
            )


def run_judge_stage(args: argparse.Namespace) -> None:
    api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise SystemExit("Empty API key file.")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    p_dpo = out_dir / "dpo_pairs.jsonl"
    p_ver = out_dir / "verified_bank.jsonl"
    p_adv = out_dir / "adversarial_gold.jsonl"
    p_all = out_dir / "judged_prompts.jsonl"

    done_pids: set[str] = set()
    if p_all.is_file():
        with p_all.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_pids.add(str(json.loads(line).get("prompt_id", "")))
                except Exception:
                    continue

    # Load pending prompt groups in manageable windows so we NEVER place 2 rollouts of the same prompt in 1 grid!
    with args.rollouts_jsonl.open("rb") as f:
        pending = index_pending_prompts(f, done_pids, args.max_prompts)

    if not pending:
        print(f"[dpo-judge] Nothing left to judge (done={len(done_pids):,}).", flush=True)
        return

    rate_limiter = _RateLimiter(rpm=args.rpm)
    tiles = max(1, int(args.tiles_per_call))
    window_prompts = max(tiles, 24)
    stats = Counter()
    calls = 0
    t0 = time.perf_counter()

    def _judge_grid(items: list[tuple[int, int, str, list[np.ndarray]]]) -> tuple[list[tuple[int, int, dict[str, Any]]], str]:
        png = render_blind_audit_grid([st for _, _, _, st in items])
        verdicts, used_model = call_openrouter_audit_grid(
            png,
            [tex for _, _, tex, _ in items],
            api_key,
            models=DEFAULT_META_MODELS,
            provider="meta",
            mode="blind",
            reasoning_effort=args.reasoning_effort,
            rate_limiter=rate_limiter,
        )
        res = []
        for idx, (p_local, c_idx, _, _) in enumerate(items, start=1):
            v = verdicts.get(idx, {**_extract_verdict_dict({"ok": False, "latex": ""}), "missing": True})
            res.append((p_local, c_idx, {**v, "model": used_model}))
        return res, used_model

    with (
        args.rollouts_jsonl.open("rb") as frolls,
        p_dpo.open("a", encoding="utf-8") as fdpo,
        p_ver.open("a", encoding="utf-8") as fver,
        p_adv.open("a", encoding="utf-8") as fadv,
        p_all.open("a", encoding="utf-8") as fall,
        ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool,
    ):
        for w0 in range(0, len(pending), window_prompts):
            w_recs = read_prompts_at(frolls, pending[w0 : w0 + window_prompts])
            # Interleave across prompts by rollout index: guarantees EVERY grid has distinct prompts!
            max_k = max(len(r["candidates"]) for r in w_recs)
            ordered_items: list[tuple[int, int, str, list[np.ndarray]]] = []
            for r_slot in range(max_k):
                for p_local, r in enumerate(w_recs):
                    if r_slot < len(r["candidates"]):
                        cand = r["candidates"][r_slot]
                        ordered_items.append((p_local, r_slot, r["latex"], record_strokes_to_arrays(cand)))

            grids = [ordered_items[i : i + tiles] for i in range(0, len(ordered_items), tiles)]
            futs = [pool.submit(_judge_grid, g) for g in grids]
            for fut in futs:
                try:
                    res_list, _ = fut.result()
                    calls += 1
                    for p_local, c_idx, v in res_list:
                        w_recs[p_local]["candidates"][c_idx]["vlm_audit"] = v
                except Exception as e:
                    print(f"[dpo-judge] WARNING grid failed: {e}", flush=True)

            # Emit DPO pairs, verified bank, adversarial gold, and full judged prompt log
            for r in w_recs:
                pid = r["prompt_id"]
                tex = r["latex"]
                if any("vlm_audit" not in c or c["vlm_audit"].get("missing") for c in r["candidates"]):
                    stats["incomplete_prompts"] += 1
                    continue  # a grid failed: judge the whole prompt again on resume
                pair = select_best_dpo_pair(r["candidates"])
                if pair is not None:
                    win_c, lose_c = pair
                    fdpo.write(
                        json.dumps(
                            {
                                "prompt_id": pid,
                                "latex": tex,
                                "kind": r.get("kind"),
                                "subkind": r.get("subkind"),
                                "source_category": r.get("source_category"),
                                "chosen": win_c,
                                "rejected": lose_c,
                                "reward_margin": round(
                                    compute_multi_objective_reward(win_c["vlm_audit"])
                                    - compute_multi_objective_reward(lose_c["vlm_audit"]),
                                    3,
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    stats["dpo_pairs"] += 1

                for c in r["candidates"]:
                    va = c.get("vlm_audit", {})
                    stats["rollouts"] += 1
                    if is_bank_quality(c, min_legibility=args.min_legibility):
                        stats["verified"] += 1
                        v1_rec = {
                            "schemaVersion": "stroke-latex-v1",
                            "id": f"{pid}:r{c['rollout_idx']}",
                            "source": "synthetic",
                            "sourceDataset": f"inkforge_v4_dpo_bank_{r.get('kind', 'tree')}",
                            "split": "train",
                            "synthetic": True,
                            "writerId": f"inkforge_v4:{pid}:r{c['rollout_idx']}",
                            "latex": tex,
                            "latexOriginal": tex,
                            "latexNormalized": tex,
                            "strokes": c["strokes"],
                            "metadata": {
                                "prompt_id": pid,
                                "kind": r.get("kind"),
                                "subkind": r.get("subkind"),
                                "source_category": r.get("source_category"),
                                "temp": c.get("temp"),
                                "passes_geometry": c.get("passes_geometry"),
                                "vlm_audit": va,
                                **({"inktex_v3_score": c["inktex_v3_score"]} if "inktex_v3_score" in c else {}),
                            },
                        }
                        fver.write(json.dumps(v1_rec, ensure_ascii=False) + "\n")
                        v3s = c.get("inktex_v3_score")
                        if v3s is not None and (not bool(v3s.get("vlm_norm_exact", True))):
                            fadv.write(json.dumps(v1_rec, ensure_ascii=False) + "\n")
                            stats["adv_gold"] += 1

                # Compact prompt summary (without duplicating strokes) for resume tracking
                fall.write(
                    json.dumps(
                        {
                            "prompt_id": pid,
                            "latex": tex,
                            "has_dpo_pair": pair is not None,
                            "n_cands": len(r["candidates"]),
                            "n_exact": sum(1 for c in r["candidates"] if c.get("vlm_audit", {}).get("exact")),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stats["prompts"] += 1

            fdpo.flush()
            fver.flush()
            fadv.flush()
            fall.flush()
            mins = max(1e-6, (time.perf_counter() - t0) / 60.0)
            print(
                f"[dpo-judge] {stats['prompts']:,}/{len(pending):,} prompts | "
                f"rollouts={stats['rollouts']:,} verified={stats['verified']:,} ({100*stats['verified']/max(1,stats['rollouts']):.1f}%) | "
                f"dpo_pairs={stats['dpo_pairs']:,} adv_gold={stats['adv_gold']:,} | {calls/mins:.1f} RPM",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-objective Muse-judged InkForge rollout & DPO miner")
    parser.add_argument("--stage", choices=("generate", "judge"), required=True)
    parser.add_argument("--prompts-jsonl", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_prompt_bank_v4\targeted_stem_prompts_75k.jsonl"))
    parser.add_argument("--rollouts-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_muse_bank_v4\dpo_mining"))
    parser.add_argument("--inkforge-ckpt", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_v3_spelled_ft\best.pt"))
    parser.add_argument("--style-bank", type=Path, default=None)
    parser.add_argument("--v3-ckpt", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v3\stage_c\soup_top3.pt"))
    parser.add_argument("--rollouts-per-prompt", type=int, default=4)
    parser.add_argument("--prompt-batch-size", type=int, default=32)
    parser.add_argument("--max-chunk-seqs", type=int, default=256)
    parser.add_argument("--temp-min", type=float, default=0.30)
    parser.add_argument("--temp-max", type=float, default=0.52)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--tiles-per-call", type=int, default=3)
    parser.add_argument("--rpm", type=float, default=130.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--min-legibility", type=int, choices=range(1, 6), default=4, help="Lowest VLM legibility (1-5) for the verified bank")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    if args.stage == "generate":
        run_generate_stage(args)
    else:
        if args.api_key_file is None or not args.api_key_file.is_file():
            raise SystemExit("--api-key-file is required for --stage judge")
        run_judge_stage(args)


if __name__ == "__main__":
    main()
