"""InkTeX v3 leak-free unified shard packer (`inktex-shards-v3`).

Reuses v2's audited machinery unchanged:
  - ``index_holdout_entries`` + ``compose_deny_index`` -> fail-closed ``LeakageDenyIndexV2`` covering
    CROHME test (+ its 192 writers), CROHME val, MathWriting test (7,644), MathWriting valid (15,674)
    and HME100K val (7,149). Every train split (including ``--realink-jsonl`` rows) goes through the exact
    same ``train_deny``; ``val_crohme`` / ``val_mw`` use the v2 per-split deny unions.
  - Leak hashes (dHash-64 of the strip + ink geometry hash) are computed with the *v2* rasterizer on both
    sides, so candidate hashes are bit-comparable with the indexed holdout hashes. The strip that is
    stored in the shard is rendered separately with ``vision_raster_v3`` (W <= 1536).

Splits:
  - ``train_online_human``:     MathWriting train + CROHME train + HWRT train (+ optional IAMonDo math rows)
  - ``train_online_mw_synth``:  ALL MathWriting synthetic (``--mw-synth-limit 0`` = all ~396k)
                                (+ optional ``--crohme-synth``)
  - ``train_offline``:          HME100K train + UniMER printed (rasterized up to W=1536)
  - ``train_realink``:          optional ``--realink-jsonl`` stroke-latex-v1 shards (ml/inkstitch output)
  - ``val_crohme`` / ``val_mw``: locked dev splits

The v3 tokenizer is built *after* packing from labels that passed ``train_deny`` in the three core train
splits (single pass: no separate vocab scan). Out-of-vocabulary rows stay in the shards and are dropped at
load time (``drop_unk``); exact OOV counts per split are written to the manifest and audit report.

Run:
  $env:PYTHONPATH='C:\\Users\\oscar\\Home\\Github\\inktex\\ml'
  python -m v3.pack_v3 --output E:/math-recogniser-training/v3-shards --workers 12
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

from data.bimodal_raster import compute_dhash64, encode_png
from data.bimodal_shards import ShardWriter, sha256_file
from tokenizer.latex_tokenizer import tokenize_latex
from v2.pack_v2 import (
    DEFAULT_CROHME,
    DEFAULT_HME,
    DEFAULT_HWRT,
    DEFAULT_MATHWRITING,
    DEFAULT_UNIMER,
    SUBMIT_BATCH,
    LeakageDenyIndexV2,
    compose_deny_index,
    expression_strokes_and_times,
    index_holdout_entries,
    ink_geometry_hash,
    load_candidate_expression,
    namespace_writer,
    scan_canonical,
    scan_image_jsonl,
    scan_mw_dir,
)
from v2.tokenizer_v2 import standardize_latex_v2
from v2.vision_raster import normalize_offline_image_to_strip_v2, render_strokes_to_strip_v2

from .shards_v3 import (
    FORMAT_VERSION_V3,
    MANIFEST_V3,
    SYNTHETIC_SOURCES_V3,
    TOKENIZER_FILE_V3,
    pack_raw_strokes_npz,
)
from .tokenizer_v3 import (
    CORE_V3_ALLOWLIST,
    MAX_BODY_TOKENS_V3,
    LatexTokenizerV3,
    is_plausible_stroke_ratio,
    standardize_latex_v3,
)
from .vision_raster_v3 import STRIP_HEIGHT_V3, WIDTH_BUCKETS_V3, normalize_offline_image_to_strip_v3, render_strokes_to_strip_v3

DATASETS_ROOT = Path(r"E:\math-recogniser-datasets")
DEFAULT_IAMONDO = DATASETS_ROOT / "canonical" / "iamondo-v1" / "train.jsonl"
DEFAULT_OUTPUT_V3 = Path(r"E:\math-recogniser-training\v3-shards")
SHARD_SIZE = 4096
VAL_MW_QUOTA = 1024
UNIMER_MAX_BODY_TOKENS_V3 = 160
TAIL_MIN_FREQ = 200
MAX_VOCAB_V3 = 448
VOCAB_SPLITS = ("train_online_human", "train_online_mw_synth", "train_offline")
TAIL_VOCAB_SOURCES = frozenset({"unimer_printed"})  # printed long tail: admitted only into leftover room
TRAIN_DENY_SOURCES = ("crohme_test", "crohme_val", "mathwriting_test", "mathwriting_val", "hme100k_val")
VAL_CROHME_DENY_SOURCES = ("crohme_test", "mathwriting_test", "mathwriting_val", "hme100k_val")
VAL_MW_DENY_SOURCES = ("crohme_test", "crohme_val", "mathwriting_test", "hme100k_val")
_TEXT_ROW = re.compile(r"\\(?:text|mbox|textrm|textbf|textit|textsf|texttt|hbox)\b")
_DONOR_KEYS = ("donorWriterIds", "donor_writer_ids", "donorWriters", "donor_writers", "sourceWriterIds")


@dataclass(frozen=True, slots=True)
class CandidateV3:
    """Duck-type compatible with ``v2.pack_v2.CandidateV2`` (``load_candidate_expression`` works)."""

    source: str
    dataset_ns: str
    kind: str  # canonical | inkml | image
    path: str
    offset: int = -1
    id: str = ""
    latex: str = ""
    split: str = "train"
    writer_id: str | None = None
    donor_writers: tuple[str, ...] = ()
    synthetic: bool = False


def to_v3(cands: Iterable[Any], *, synthetic: bool | None = None) -> list[CandidateV3]:
    out = []
    for c in cands:
        syn = (c.source in SYNTHETIC_SOURCES_V3) if synthetic is None else synthetic
        out.append(CandidateV3(c.source, c.dataset_ns, c.kind, c.path, c.offset, c.id, c.latex, c.split,
                               c.writer_id, (), syn))
    return out


def scan_stroke_latex_jsonl(
    path: Path,
    *,
    source: str = "realink",
    dataset_ns: str = "realink",
    allowed_splits: frozenset[str] = frozenset({"", "train"}),
) -> list[CandidateV3]:
    """Scan a ``stroke-latex-v1`` JSONL (e.g. ml/inkstitch output) keeping only train-eligible rows.

    Rows routed to verification (``split: pending_verification``) or any non-train split are skipped.
    Donor writer ids recorded in metadata are carried along and checked against reserved holdout writers.
    """
    if not path.is_file():
        raise FileNotFoundError(f"stroke-latex-v1 JSONL not found: {path}")
    out: list[CandidateV3] = []
    with path.open("rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("schemaVersion") != "stroke-latex-v1":
                raise ValueError(f"{path}@{off}: schemaVersion {rec.get('schemaVersion')!r} != 'stroke-latex-v1'")
            split = str(rec.get("split") or "").lower()
            if split not in allowed_splits:
                continue
            meta = rec.get("metadata") or {}
            donors: list[str] = []
            for key in _DONOR_KEYS:
                vals = meta.get(key)
                if isinstance(vals, (list, tuple)):
                    donors.extend(str(v) for v in vals if v not in (None, ""))
            out.append(CandidateV3(
                source=source,
                dataset_ns=dataset_ns,
                kind="canonical",
                path=str(path),
                offset=off,
                id=str(rec["id"]),
                latex=str(rec.get("latexNormalized") or rec.get("latex") or ""),
                split="train",
                writer_id=namespace_writer(dataset_ns, rec.get("writerId")),
                donor_writers=tuple(donors),
                synthetic=bool(rec.get("synthetic", True)),
            ))
    return out


# --------------------------------------------------------------------------- Worker pipeline


@dataclass
class WorkerCtxV3:
    deny: LeakageDenyIndexV2
    max_body_tokens: int = MAX_BODY_TOKENS_V3
    unimer_max_body_tokens: int = UNIMER_MAX_BODY_TOKENS_V3
    apply_stroke_ratio: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


_WCTX: WorkerCtxV3 | None = None


def _init_worker(ctx: WorkerCtxV3) -> None:
    global _WCTX
    _WCTX = ctx


def _deny_label(raw: str) -> str:
    """Label used for deny-index comparisons: identical function to the holdout side (v2 standard)."""
    return standardize_latex_v2(raw) or raw


def _pack_one_candidate_v3(cand: CandidateV3) -> tuple[str, Any]:
    assert _WCTX is not None
    ctx = _WCTX
    try:
        if cand.kind == "image":
            max_tok = min(ctx.max_body_tokens, ctx.unimer_max_body_tokens) if cand.source == "unimer_printed" else ctx.max_body_tokens
            std = standardize_latex_v3(cand.latex, max_body_tokens=max_tok)
            if std is None:
                return "drop", ("label_invalid", cand.source)
            leak_strip = normalize_offline_image_to_strip_v2(Path(cand.path))
            if leak_strip.image.getchannel("L").getbbox() is None:
                return "drop", ("blank_image", cand.source)
            dh = compute_dhash64(leak_strip.image)
            leak = ctx.deny.check(sample_id=cand.id, normalized_latex=_deny_label(cand.latex), dhash=dh,
                                  writer_id=cand.writer_id)
            if leak:
                return "drop", (f"leak:{leak[0]}", cand.source)
            strip = normalize_offline_image_to_strip_v3(Path(cand.path))
            bbox = strip.image.getchannel("L").getbbox()
            if bbox is None:
                return "drop", ("blank_image", cand.source)
            # Squish filter on TRUE horizontal compression only (never short single-line formulas)
            if cand.source == "unimer_printed" and strip.width_constrained and (bbox[3] - bbox[1]) < 24:
                return "drop", ("squished_unimer", cand.source)
            meta = {
                "id": cand.id, "source": cand.source, "split": cand.split, "latex": cand.latex,
                "normalized_latex": std, "has_strokes": False, "has_timing": False,
                "image_width": int(strip.image_width), "bucket_width": int(strip.bucket_width),
                "width_constrained": bool(strip.width_constrained), "stroke_count": 0,
                "writer_id": cand.writer_id, "synthetic": bool(cand.synthetic), "dhash": dh,
            }
            return "ok", (meta, encode_png(strip.image), None)

        expr = load_candidate_expression(cand)  # type: ignore[arg-type]
        if cand.source == "mathwriting_train" and expr.synthetic:
            return "drop", ("not_human", cand.source)
        raw = expr.latex or cand.latex
        if cand.source == "iamondo_train" and _TEXT_ROW.search(raw):
            return "drop", ("text_row", cand.source)
        std = standardize_latex_v3(raw, max_body_tokens=ctx.max_body_tokens)
        if std is None:
            return "drop", ("label_invalid", cand.source)
        strokes, times = expression_strokes_and_times(expr)
        if not strokes:
            return "drop", ("empty_ink", cand.source)
        if ctx.apply_stroke_ratio and not is_plausible_stroke_ratio(std, len(strokes)):
            return "drop", ("implausible_stroke_ratio", cand.source)

        writer = namespace_writer(cand.dataset_ns, expr.writer_id) or cand.writer_id
        for donor in cand.donor_writers:
            if donor in ctx.deny.reserved_writers:
                return "drop", ("leak:donor_writer", cand.source)
        dh = compute_dhash64(render_strokes_to_strip_v2(strokes).image)
        ih = ink_geometry_hash(strokes)
        leak = ctx.deny.check(sample_id=cand.id, normalized_latex=_deny_label(raw), dhash=dh, writer_id=writer,
                              ink_hash=ih)
        if leak:
            return "drop", (f"leak:{leak[0]}", cand.source)

        strip = render_strokes_to_strip_v3(strokes)
        meta = {
            "id": cand.id, "source": cand.source, "split": cand.split, "latex": raw,
            "normalized_latex": std, "has_strokes": True, "has_timing": times is not None,
            "image_width": int(strip.image_width), "bucket_width": int(strip.bucket_width),
            "width_constrained": bool(strip.width_constrained), "stroke_count": len(strokes),
            "writer_id": writer, "synthetic": bool(cand.synthetic or expr.synthetic), "dhash": dh,
            "ink_hash": ih,
        }
        return "ok", (meta, encode_png(strip.image), pack_raw_strokes_npz(strokes, times))
    except Exception as exc:  # noqa: BLE001 - per-row failure is a drop reason, never a silent accept
        return "drop", (f"parse_error:{type(exc).__name__}", cand.source)


def _parallel_map(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    ctx: WorkerCtxV3,
    *,
    workers: int,
    chunksize: int = 32,
) -> Iterator[Any]:
    """Bounded-submission ordered map; ``workers <= 1`` runs in-process (tests, debugging)."""
    if workers <= 1:
        _init_worker(ctx)
        for item in items:
            yield fn(item)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(ctx,)) as pool:
        for i in range(0, len(items), SUBMIT_BATCH):
            yield from pool.map(fn, items[i:i + SUBMIT_BATCH], chunksize=chunksize)


def write_split_shards_v3(
    output_dir: Path,
    split_name: str,
    candidates: Sequence[CandidateV3],
    ctx: WorkerCtxV3,
    *,
    shard_size: int,
    workers: int,
    seed: int,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Pack one split; returns ``(manifest_stage_info, [(source, standardized_label), ...])``."""
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    for old in split_dir.glob("shard-*.tar*"):
        old.unlink()
    ordered = list(candidates)
    if split_name.startswith("train"):
        random.Random(seed).shuffle(ordered)

    print(f"[{split_name}] Packing {len(ordered):,} candidates (shard_size={shard_size}) ...", flush=True)
    t0 = time.perf_counter()
    accepted: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    shards_meta: list[dict[str, Any]] = []
    labels: list[tuple[str, str]] = []
    writer: ShardWriter | None = None
    shard_idx = in_shard = total = 0
    try:
        for n_done, (status, payload) in enumerate(
            _parallel_map(_pack_one_candidate_v3, ordered, ctx, workers=workers), start=1,
        ):
            if status != "ok":
                reason, src = payload
                dropped[f"{src}:{reason}"] += 1
            else:
                meta, png, npz = payload
                if writer is None:
                    writer = ShardWriter(split_dir / f"shard-{shard_idx:05d}.tar")
                    shard_idx += 1
                    in_shard = 0
                writer.write(f"{total:08d}", meta, png, npz)
                labels.append((meta["source"], meta["normalized_latex"]))
                accepted[meta["source"]] += 1
                total += 1
                in_shard += 1
                if in_shard >= shard_size:
                    shards_meta.append(writer.close())
                    writer = None
            if n_done % (SUBMIT_BATCH * 4) == 0 or n_done == len(ordered):
                rate = total / max(time.perf_counter() - t0, 1e-3)
                print(f"[{split_name}] {n_done:,}/{len(ordered):,} scanned | {total:,} packed ({rate:.0f}/s)", flush=True)
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    if writer is not None:
        shards_meta.append(writer.close())
    if total == 0:
        raise RuntimeError(f"Split {split_name!r} packed 0 samples! dropped={dict(dropped)}")
    print(f"[{split_name}] {total:,} samples in {len(shards_meta)} shards ({time.perf_counter() - t0:.1f}s) "
          f"| dropped={sum(dropped.values()):,}", flush=True)
    return {
        "directory": split_name,
        "samples": total,
        "accepted_by_source": dict(accepted),
        "dropped_by_reason": dict(dropped),
        "shards": shards_meta,
    }, labels


def oov_report(tokenizer: LatexTokenizerV3, labels: Sequence[tuple[str, str]]) -> dict[str, Any]:
    bad: Counter[str] = Counter()
    toks: Counter[str] = Counter()
    for src, lab in labels:
        oov = tokenizer.oov_tokens(lab)
        if oov:
            bad[src] += 1
            toks.update(set(oov))
    total = sum(bad.values())
    return {"oov_samples": total, "oov_rate": total / max(len(labels), 1), "oov_by_source": dict(bad),
            "oov_top_tokens": toks.most_common(25)}


# --------------------------------------------------------------------------- Main


def _limit(items: list[Any], n: int, rng: random.Random) -> list[Any]:
    if n <= 0 or len(items) <= n:
        return items
    items = list(items)
    rng.shuffle(items)
    return items[:n]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pack leak-free InkTeX v3 shards.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_V3)
    p.add_argument("--crohme", type=Path, default=DEFAULT_CROHME)
    p.add_argument("--mathwriting", type=Path, default=DEFAULT_MATHWRITING)
    p.add_argument("--hwrt", type=Path, default=DEFAULT_HWRT)
    p.add_argument("--hme100k", type=Path, default=DEFAULT_HME)
    p.add_argument("--unimer", type=Path, default=DEFAULT_UNIMER)
    p.add_argument("--iamondo", type=Path, default=DEFAULT_IAMONDO)
    p.add_argument("--include-iamondo", action="store_true", help="Add IAMonDo train math rows (text rows dropped)")
    p.add_argument("--mw-synth-limit", type=int, default=0, help="0 = ALL MathWriting synthetic (~396k)")
    p.add_argument("--crohme-synth", action="store_true", help="Add CROHME artificial rows to train_online_mw_synth")
    p.add_argument("--crohme-synth-limit", type=int, default=0)
    p.add_argument("--hwrt-limit", type=int, default=0)
    p.add_argument("--unimer-limit", type=int, default=0)
    p.add_argument("--unimer-max-body-tokens", type=int, default=UNIMER_MAX_BODY_TOKENS_V3)
    p.add_argument("--realink-jsonl", type=Path, nargs="*", default=[],
                   help="stroke-latex-v1 JSONL files (ml/inkstitch) packed into train_realink via train_deny")
    p.add_argument("--min-freq", type=int, default=3, help="core (handwritten) token admission threshold")
    p.add_argument("--tail-min-freq", type=int, default=TAIL_MIN_FREQ, help="printed-tail (UniMER) admission threshold")
    p.add_argument("--max-vocab", type=int, default=MAX_VOCAB_V3,
                   help="cap applied to the printed tail only (core handwritten tokens are never capped); 0 = uncapped")
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 1)))
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    p.add_argument("--smoke", action="store_true", help="Tiny per-source limits; skips the 192-writer assertion")
    return p


def run_pack(args: argparse.Namespace) -> dict[str, Any]:
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)
    # A crashed partial pack can never be mistaken for a complete one.
    (out / MANIFEST_V3).unlink(missing_ok=True)
    rng = random.Random(args.seed)
    smoke_n = 64 if args.smoke else 0

    # 1. Fail-closed holdout indexing (v2 machinery, v2 raster hashes)
    holdouts = index_holdout_entries(args.crohme, args.mathwriting, args.hme100k, workers=args.workers, smoke=args.smoke)
    train_deny = compose_deny_index(holdouts, TRAIN_DENY_SOURCES)
    val_crohme_deny = compose_deny_index(holdouts, VAL_CROHME_DENY_SOURCES)
    val_mw_deny = compose_deny_index(holdouts, VAL_MW_DENY_SOURCES)

    # 2. Candidate pools (explicit split enforcement everywhere)
    human = to_v3(scan_canonical(args.crohme / "train.jsonl", "crohme_train", "crohme", "train"), synthetic=False)
    human += to_v3(scan_mw_dir(args.mathwriting / "train", "mathwriting_train", "train"), synthetic=False)
    human += to_v3(_limit(scan_canonical(args.hwrt / "train.jsonl", "hwrt_train", "hwrt", "train"), args.hwrt_limit, rng),
                   synthetic=False)
    if args.include_iamondo:
        human += to_v3(scan_canonical(args.iamondo, "iamondo_train", "iamondo", "train"), synthetic=False)
    synth = to_v3(_limit(scan_mw_dir(args.mathwriting / "synthetic", "mathwriting_synthetic", "train"),
                         args.mw_synth_limit, rng), synthetic=True)
    if args.crohme_synth:
        synth += to_v3(_limit(scan_canonical(args.crohme / "synthetic.jsonl", "crohme_artificial", "crohme", "train"),
                              args.crohme_synth_limit, rng), synthetic=True)
    offline = to_v3(scan_image_jsonl(args.hme100k, "examples.jsonl", "hme100k_train", "hme100k", {"train"}), synthetic=False)
    offline += to_v3(_limit(scan_image_jsonl(args.unimer, "examples.jsonl", "unimer_printed", "unimer", {"train"}),
                            args.unimer_limit, rng), synthetic=True)
    realink: list[CandidateV3] = []
    for raw_path in args.realink_jsonl:
        p = Path(raw_path)
        files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            realink += scan_stroke_latex_jsonl(f)
    val_crohme = to_v3(scan_canonical(args.crohme / "validation.jsonl", "crohme_val", "crohme", "val"), synthetic=False)
    val_mw_all = scan_mw_dir(args.mathwriting / "valid", "mathwriting_val", "val")
    # Dedicated RNG matches pack_v2's first-use shuffle so val_mw stays bit-identical across train-limit flags.
    random.Random(args.seed).shuffle(val_mw_all)
    val_mw = to_v3(val_mw_all[: (smoke_n or VAL_MW_QUOTA)], synthetic=False)
    if args.smoke:
        human, synth, offline, realink, val_crohme = (x[:smoke_n] for x in (human, synth, offline, realink, val_crohme))

    train_ctx = WorkerCtxV3(deny=train_deny, unimer_max_body_tokens=args.unimer_max_body_tokens, apply_stroke_ratio=True)
    val_crohme_ctx = WorkerCtxV3(deny=val_crohme_deny, apply_stroke_ratio=False)
    val_mw_ctx = WorkerCtxV3(deny=val_mw_deny, apply_stroke_ratio=False)
    shard_size = min(args.shard_size, 64) if args.smoke else args.shard_size

    plan: list[tuple[str, list[CandidateV3], WorkerCtxV3, int]] = [
        ("train_online_human", human, train_ctx, shard_size),
        ("train_online_mw_synth", synth, train_ctx, shard_size),
        ("train_offline", offline, train_ctx, shard_size),
    ]
    if realink:
        plan.append(("train_realink", realink, train_ctx, shard_size))
    elif args.realink_jsonl:
        raise RuntimeError(f"--realink-jsonl given but 0 train-eligible rows found in {args.realink_jsonl}")
    plan += [("val_crohme", val_crohme, val_crohme_ctx, 512), ("val_mw", val_mw, val_mw_ctx, 512)]

    stages: dict[str, Any] = {}
    split_labels: dict[str, list[tuple[str, str]]] = {}
    for i, (name, cands, ctx, size) in enumerate(plan):
        if not cands:
            if name in ("train_online_mw_synth",) or args.smoke:
                print(f"[{name}] no candidates; skipping", flush=True)
                continue
            raise RuntimeError(f"Split {name!r} has 0 candidates")
        stages[name], split_labels[name] = write_split_shards_v3(
            out, name, cands, ctx, shard_size=size, workers=args.workers, seed=args.seed + i,
        )

    # 3. v3 tokenizer from deny-clean accepted labels of the core train splits only (tiered: handwritten
    #    sources are never capped, the printed UniMER tail only fills the remaining room up to --max-vocab)
    vocab_rows = [row for name in VOCAB_SPLITS for row in split_labels.get(name, [])]
    core_labels = [lab for src, lab in vocab_rows if src not in TAIL_VOCAB_SOURCES]
    tail_labels = [lab for src, lab in vocab_rows if src in TAIL_VOCAB_SOURCES]
    tokenizer = LatexTokenizerV3.build(
        core_labels,
        min_frequency=1 if args.smoke else args.min_freq,
        allowlist=CORE_V3_ALLOWLIST,
        max_size=(args.max_vocab or None),
        tail_labels=tail_labels,
        tail_min_frequency=1 if args.smoke else args.tail_min_freq,
    )
    vocab_labels = core_labels + tail_labels
    tok_path = out / TOKENIZER_FILE_V3
    tokenizer.save(tok_path)
    for name, labels in split_labels.items():
        stages[name].update(oov_report(tokenizer, labels))
    print(f"[tokenizer] {len(tokenizer)} tokens from {len(vocab_labels):,} deny-clean train labels", flush=True)

    created = datetime.now(timezone.utc).isoformat()
    manifest = {
        "format": FORMAT_VERSION_V3,
        "created_at": created,
        "strip_height": STRIP_HEIGHT_V3,
        "width_buckets": list(WIDTH_BUCKETS_V3),
        "tokenizer_file": tok_path.name,
        "tokenizer_sha256": sha256_file(tok_path),
        "vocab_size": len(tokenizer),
        "leak_hash_raster": "v2 (render_strokes_to_strip_v2 / normalize_offline_image_to_strip_v2)",
        "stages": stages,
    }
    audit = {
        "format": FORMAT_VERSION_V3,
        "created_at": created,
        "smoke": bool(args.smoke),
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items()},
        "deny_indices": {
            "train": train_deny.to_summary(),
            "val_crohme": val_crohme_deny.to_summary(),
            "val_mw": val_mw_deny.to_summary(),
        },
        "vocab_size": len(tokenizer),
        "stages": {n: {k: v for k, v in st.items() if k != "shards"} for n, st in stages.items()},
    }
    (out / "audit_report_v3.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (out / MANIFEST_V3).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pack_v3] COMPLETE -> {out} (vocab={len(tokenizer)})", flush=True)
    return manifest


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    return run_pack(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
