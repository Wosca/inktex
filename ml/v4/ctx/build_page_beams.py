"""Render held-out worked derivations as handwritten pages and decode every line with InkTeX v4.

One writer style per page. Lines are NOT filtered by a recogniser judge: that would remove the very
misreads a context reranker is meant to fix. Only unfinished or geometrically broken ink is retried.

Pages come from the reserved topic split (`is_eval_topic`). Any context model must exclude those topics.

Output JSONL, one page per row: {"page_id", "topic", "lines": [{"target", "beams", "scores", "seen"}]}
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import tarfile
import time

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.composer import (  # noqa: E402
    assemble_structured_strokes, passes_geometry_gate, smooth_strokes_catmull_rom, synthesize_realistic_times,
)
from inkforge.generate_overnight import _load_generator_checkpoint, generate_verified_cells, sample_writer_latents  # noqa: E402
from inkforge.write import plan_prompt  # noqa: E402
from v3.eval_v3 import _row_vision, featurize_eval_rows  # noqa: E402
from v3.model_v3 import load_v3_checkpoint  # noqa: E402
from v3.tokenizer_v3 import safe_standardize_v3  # noqa: E402
from v3.vision_raster_v3 import select_width_bucket_v3  # noqa: E402

ROOT = Path(r"E:\math-recogniser-training")
DERIVATIONS = ROOT / "inkforge_muse_bank_v4/imac_bank_v4/data/worked_derivations/worked_derivations_150k.jsonl"
TRAIN_SPLITS = ("train_online_human", "train_offline", "train_b0_gold_v4", "train_adv_gold_v4")


def topic_key(topic: str) -> str:
    return " ".join(topic.lower().split())


def is_eval_topic(topic: str, mod: int = 10) -> bool:
    h = hashlib.blake2b(topic_key(topic).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % mod == 0


def load_seen_labels(shards: Path, cache: Path) -> set[str]:
    if cache.is_file():
        return set(json.loads(cache.read_text(encoding="utf-8")))
    seen: set[str] = set()
    for split in TRAIN_SPLITS:
        for tar in sorted((shards / split).glob("*.tar")):
            with tarfile.open(tar, "r|") as tf:
                for m in tf:
                    if m.name.endswith(".json"):
                        lab = json.loads(tf.extractfile(m).read().decode("utf-8")).get("normalized_latex")
                        if lab:
                            seen.add(safe_standardize_v3(str(lab)))
    if not seen:
        raise ValueError(f"No training labels found under {shards}")
    cache.write_text(json.dumps(sorted(seen)), encoding="utf-8")
    return seen


def render_pages(pages, model, tok, bank, device, rng, temperature, cfg_scale):
    """Returns {(page, line): (strokes, times)} for every line that rendered cleanly."""
    plans = {}
    for p, page in enumerate(pages):
        for i, tex in enumerate(page["steps"]):
            try:
                plans[(p, i)] = plan_prompt(tex, tok)
            except ValueError:
                continue
    zs = sample_writer_latents(len(pages), model.cfg.style_dim, rng, bank=bank)
    cells, owners = [], []
    for key, plan in plans.items():
        for c in plan.cells:
            cells.append(c)
            owners.append(key)
    strokes, ok = generate_verified_cells(
        model, tok, cells, zs[np.asarray([k[0] for k in owners])],
        np.full(len(cells), temperature, dtype=np.float32), device,
        cfg_scale=cfg_scale, max_retries=2, rng=rng, tiered_judge=True, max_chunk_seqs=48,
    )
    grouped = {k: [] for k in plans}
    bad = set()
    for key, st, good in zip(owners, strokes, ok):
        grouped[key].append(st)
        if not good:
            bad.add(key)
    out = {}
    for key, plan in plans.items():
        if key in bad:
            continue
        try:
            ink = assemble_structured_strokes(plan, grouped[key], rng)
        except (ValueError, IndexError):
            continue
        if passes_geometry_gate(plan.latex, ink):
            ink = smooth_strokes_catmull_rom(ink, subdivisions=2)
            out[key] = (ink, synthesize_realistic_times(ink, rng))
    return out


@torch.inference_mode()
def decode_lines(rows, model, tok, device, batch_size):
    buckets = {}
    with ThreadPoolExecutor(8) as ex:
        vision = list(ex.map(_row_vision, rows))
    for i, (r, (img, w)) in enumerate(zip(rows, vision)):
        r["_img"], r["_w"] = img, w
        buckets.setdefault(select_width_bucket_v3(r["_w"]), []).append(i)
    for b in sorted(buckets):
        idxs = buckets[b]
        for s in range(0, len(idxs), batch_size):
            sub = idxs[s:s + batch_size]
            batch = featurize_eval_rows([rows[i] for i in sub], use_vision=True, use_strokes=True, pad_id=tok.pad_id)
            inputs = {k: batch[k].to(device) for k in
                      ("images", "image_widths", "chunk_points", "chunk_point_mask", "chunk_meta", "chunk_mask")}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mem, mask, _ = model.encode(**inputs, modality_mode="auto")
                out = model.decoder.decode_beam_cached(mem, mask, beam_size=5, length_penalty=0.6, r2l_alpha=0.4)
            for i, hyps, sc in zip(sub, out["beam_tokens"], out["beam_scores"]):
                rows[i]["beams"] = [tok.decode(h) for h in hyps]
                rows[i]["scores"] = [round(float(x), 5) for x in sc]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pages", type=int, default=400)
    ap.add_argument("--chunk-pages", type=int, default=40)
    ap.add_argument("--inkforge", type=Path, default=ROOT / "inkforge_v4_star_dpo/best.pt")
    ap.add_argument("--style-bank", type=Path, default=ROOT / "inkforge_v4_clean_ft/writer_styles.npz")
    ap.add_argument("--inktex", type=Path, default=ROOT / "inktex_v4/phase4_base170m/stage_b/best.pt")
    ap.add_argument("--shards", type=Path, default=ROOT / "v4-shards")
    ap.add_argument("--temperature", type=float, default=0.45)
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--vram-gb", type=float, default=8.0, help="Hard cap: past ~10 GB Windows spills to system RAM and crawls")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    pool, first_lines = [], set()
    with DERIVATIONS.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dropped_steps"] or not is_eval_topic(r["topic"]):
                continue
            first = "".join(r["steps"][0].split())  # one page per opening line keeps near-copies out
            if first not in first_lines:
                first_lines.add(first)
                pool.append({"id": r["id"], "topic": r["topic"], "steps": r["steps"]})
    random.Random(args.seed).shuffle(pool)
    pages = pool[:args.pages]
    done = set()
    if args.out.is_file():
        done = {json.loads(x)["page_id"] for x in args.out.open(encoding="utf-8")}
    pages = [p for p in pages if p["id"] not in done]
    print(f"[beams] eval pool={len(pool):,} todo={len(pages):,} done={len(done):,}", flush=True)

    seen = load_seen_labels(args.shards, args.out.parent / "seen_labels_v4.json")
    print(f"[beams] {len(seen):,} InkTeX v4 training labels loaded", flush=True)
    device = torch.device("cuda")
    # Over the cap torch raises OOM, which generate_verified_cells handles by halving its batch.
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    gen, gen_tok, _ = _load_generator_checkpoint(args.inkforge, device)
    reader, tok, _ = load_v3_checkpoint(args.inktex, device, use_ema=True)
    reader.eval()
    bank = np.load(args.style_bank)["mu_bank"]

    t0, n_lines, n_want, hits, oracle = time.perf_counter(), 0, 0, 0, 0
    for s in range(0, len(pages), args.chunk_pages):
        t1 = time.perf_counter()
        chunk = pages[s:s + args.chunk_pages]
        seed = args.seed + len(done) + s
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        reader.to("cpu")
        gen.to(device)
        torch.cuda.empty_cache()
        ink = render_pages(chunk, gen, gen_tok, bank, device, rng, args.temperature, args.cfg_scale)
        t_render = time.perf_counter() - t1
        rows = [{"id": f"{p}:{i}", "key": (p, i), "target": safe_standardize_v3(chunk[p]["steps"][i]),
                 "strokes": st, "times": tm} for (p, i), (st, tm) in ink.items()]
        gen.to("cpu")
        reader.to(device)
        torch.cuda.empty_cache()
        decode_lines(rows, reader, tok, device, args.batch_size)
        by_page = {}
        for r in rows:
            beams = [safe_standardize_v3(b) for b in r["beams"]]
            hits += beams[0] == r["target"]
            oracle += r["target"] in beams
            by_page.setdefault(r["key"][0], []).append(
                {"line": r["key"][1], "target": r["target"], "beams": beams, "scores": r["scores"], "seen": r["target"] in seen})
        n_lines += len(rows)
        n_want += sum(len(p["steps"]) for p in chunk)
        with args.out.open("a", encoding="utf-8") as f:
            for p, page in enumerate(chunk):
                lines = sorted(by_page.get(p, []), key=lambda x: x["line"])
                f.write(json.dumps({"page_id": page["id"], "topic": page["topic"], "n_steps": len(page["steps"]), "lines": lines}) + "\n")
        print(f"[beams] pages={s + len(chunk)}/{len(pages)} lines={n_lines}/{n_want} top1={hits / max(1, n_lines):.2%} "
              f"oracle5={oracle / max(1, n_lines):.2%} render={t_render:.0f}s decode={time.perf_counter() - t1 - t_render:.0f}s "
              f"total={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
