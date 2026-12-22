"""InkTeX v3 shard format (`inktex-shards-v3`): manifest-verified streaming datasets, coupled stroke + raster
augmentation (AugmentV3Config), and static-bucket collate up to W=1536.

Record layout is identical to v2 (``{key}.json`` + ``{key}.png`` [+ ``{key}.npz`` raw strokes]) so v2 tar
helpers (``ShardWriter``, ``iter_shard``, ``pack_raw_strokes_npz``) are reused unchanged; only the strip
geometry (``vision_raster_v3``) and tokenizer (``tokenizer_v3``) differ.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, Iterator, Sequence
import zlib

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from data.bimodal_raster import decode_png
from data.bimodal_shards import iter_shard
from v2.ink_preprocess import (
    CHUNK_BUCKETS,
    CHUNK_META_DIM,
    CHUNK_SIZE,
    POINT_FEATURE_DIM,
    InkPreprocessV2Config,
    chunk_ink_v2,
    clean_raw_strokes,
    estimate_expression_origin,
    estimate_glyph_scale,
    select_bucket,
    warp_raw_strokes,
)
from v2.shards_v2 import (  # re-exported: shared raw-stroke codec + photometric kernel
    AugmentV2Config,
    _apply_stroke_order_aug,
    _augment_raster_photometric,
    pack_raw_strokes_npz,
    unpack_raw_strokes_npz,
)

from .tokenizer_v3 import MAX_SEQ_TOKENS_V3, LatexTokenizerV3
from .vision_raster_v3 import (
    STRIP_HEIGHT_V3,
    WIDTH_BUCKETS_V3,
    WIDTH_MULTIPLE_V3,
    render_strokes_to_strip_v3,
    select_width_bucket_v3,
    strip_to_array,
)

FORMAT_VERSION_V3 = "inktex-shards-v3"
MANIFEST_V3 = "manifest_v3.json"
TOKENIZER_FILE_V3 = "tokenizer_v3.json"
SYNTHETIC_SOURCES_V3 = frozenset({
    "mathwriting_synthetic",
    "crohme_artificial",
    "composed_synthetic",
    "unimer_printed",
    "realink",
})
HUMAN_SOURCES_V3 = frozenset({
    "crohme_train",
    "mathwriting_train",
    "hwrt_train",
    "iamondo_train",
    "hme100k_train",
})


# --------------------------------------------------------------------------- Augmentation


@dataclass(slots=True)
class AugmentV3Config:
    enabled: bool = True
    # Online geometry (applied ONCE to raw ink, shared by stroke features AND re-rendered strip)
    rotation_degrees: float = 4.0
    slant_degrees: float = 6.0                      # shear = tan(U(-slant, slant))
    aspect_jitter: tuple[float, float] = (0.88, 1.12)  # independent x / y scale
    stroke_shift: float = 0.02                      # per-stroke translation (x glyph height)
    elastic_prob: float = 0.50
    elastic_alpha: float = 0.035                    # displacement amplitude (x glyph height)
    elastic_waves: int = 3
    elastic_wavelength: tuple[float, float] = (1.5, 5.0)  # in glyph heights
    post_resample_jitter: float = 0.004
    timing_dropout: float = 0.50
    stroke_order_swap_prob: float = 0.10
    stroke_reverse_prob: float = 0.03
    # Vision
    scale_jitter: tuple[float, float] = (0.80, 1.20)
    stroke_width_range: tuple[float, float] = (1.6, 3.8)
    blur_prob: float = 0.20
    blur_radius: tuple[float, float] = (0.3, 1.0)
    morphology_prob: float = 0.30
    intensity_jitter: float = 0.12
    vision_band_mask_prob: float = 0.35
    vision_band_mask_count: tuple[int, int] = (1, 2)
    vision_band_mask_width: tuple[int, int] = (16, 48)
    vision_band_mask_max_fraction: float = 0.25

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "AugmentV3Config":
        known = {f.name: f.default for f in fields(cls)}
        unknown = set(value or {}) - set(known)
        if unknown:
            raise ValueError(f"Unknown AugmentV3Config keys: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(known[k], tuple) else v for k, v in (value or {}).items()})

    def photometric_v2(self) -> AugmentV2Config:
        """Map onto the v2 photometric kernel's config (morphology / intensity / band masks)."""
        return AugmentV2Config(
            morphology_prob=self.morphology_prob,
            intensity_jitter=self.intensity_jitter,
            vision_band_mask_prob=self.vision_band_mask_prob,
            vision_band_mask_count=self.vision_band_mask_count,
            vision_band_mask_width=self.vision_band_mask_width,
            vision_band_mask_max_fraction=self.vision_band_mask_max_fraction,
        )


def elastic_warp_strokes(
    strokes: Sequence[np.ndarray],
    rng: np.random.Generator,
    *,
    alpha: float = 0.035,
    waves: int = 3,
    wavelength: tuple[float, float] = (1.5, 5.0),
) -> list[np.ndarray]:
    """Smooth elastic warp: a sum of ``waves`` random low-frequency plane waves per axis.

    Displacement is a C-infinity field in *expression* space, so nearby points move coherently (glyphs
    bend, they don't shatter), amplitude ``alpha * glyph_height``. Stroke count and point count are kept.
    """
    clean, _ = clean_raw_strokes(strokes)
    if not clean or waves <= 0 or alpha <= 0:
        return [s.copy() for s in clean]
    h = estimate_glyph_scale(clean)
    origin = estimate_expression_origin(clean)
    amp = alpha * h / math.sqrt(waves)
    params = []
    for _ in range(2 * waves):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        lam = rng.uniform(*wavelength) * h
        k = 2.0 * math.pi / max(lam, 1e-9)
        params.append((k * math.cos(theta), k * math.sin(theta), rng.uniform(0.0, 2.0 * math.pi)))
    out: list[np.ndarray] = []
    for st in clean:
        rel = st - origin
        disp = np.zeros_like(rel)
        for axis in range(2):
            for kx, ky, phase in params[axis * waves:(axis + 1) * waves]:
                disp[:, axis] += amp * np.sin(kx * rel[:, 0] + ky * rel[:, 1] + phase)
        out.append(st + disp)
    return out


def augment_raw_strokes_v3(
    strokes: list[np.ndarray],
    times: list[np.ndarray | None] | None,
    rng: np.random.Generator,
    cfg: AugmentV3Config,
) -> tuple[list[np.ndarray], list[np.ndarray | None] | None]:
    """Stroke-order jitter -> affine (rotation, slant, aspect, per-stroke shift) -> elastic warp."""
    order_cfg = AugmentV2Config(stroke_order_swap_prob=cfg.stroke_order_swap_prob,
                                stroke_reverse_prob=cfg.stroke_reverse_prob)
    strokes, times = _apply_stroke_order_aug(strokes, times, rng, order_cfg)
    strokes = warp_raw_strokes(
        strokes,
        rng,
        rotation_degrees=cfg.rotation_degrees,
        shear=math.tan(math.radians(cfg.slant_degrees)),
        anisotropic_scale=cfg.aspect_jitter,
        stroke_shift=cfg.stroke_shift,
    )
    if cfg.elastic_prob > 0 and rng.random() < cfg.elastic_prob:
        strokes = elastic_warp_strokes(
            strokes, rng, alpha=cfg.elastic_alpha, waves=cfg.elastic_waves, wavelength=cfg.elastic_wavelength,
        )
    if times is not None and len(times) != len(strokes):
        times = None  # cleaning dropped a degenerate stroke; never misalign timestamps
    return strokes, times


def augment_raster_v3(
    image: np.ndarray,
    image_width: int,
    rng: np.random.Generator,
    cfg: AugmentV3Config,
    *,
    allow_band_mask: bool,
) -> np.ndarray:
    """v2 photometric kernel (morphology / intensity / band masks) + Gaussian blur on the ink channel."""
    out = _augment_raster_photometric(image, image_width, rng, cfg.photometric_v2(), allow_band_mask=allow_band_mask)
    if cfg.blur_prob > 0 and rng.random() < cfg.blur_prob:
        radius = float(rng.uniform(*cfg.blur_radius))
        blurred = np.asarray(Image.fromarray(out[0], "L").filter(ImageFilter.GaussianBlur(radius)), dtype=np.uint8)
        order = out[1]
        if order.any():
            order = np.where((blurred > 0) & (order == 0),
                             np.asarray(Image.fromarray(order, "L").filter(ImageFilter.MaxFilter(3)), dtype=np.uint8),
                             order)
            order = np.where(blurred > 0, np.maximum(order, 1), 0).astype(np.uint8)
        out = np.stack([blurred, order.astype(np.uint8)], axis=0)
    return out


# --------------------------------------------------------------------------- Shard resolution & decoding


def resolve_v3_shards(root: str | Path, split: str) -> list[Path]:
    """Exactly the manifest-listed shards when ``manifest_v3.json`` exists (never stale repacks)."""
    p = Path(root)
    if p.is_file():
        return [p]
    manifest_path = p / MANIFEST_V3
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT_VERSION_V3:
            raise ValueError(f"{manifest_path}: format {manifest.get('format')!r} != {FORMAT_VERSION_V3!r}")
        stage = manifest.get("stages", {}).get(split)
        if stage is None:
            raise KeyError(f"Split {split!r} not found in {manifest_path}")
        files = [p / stage["directory"] / s["file"] for s in stage.get("shards", [])]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"Manifest-listed shards missing: {missing[:3]}")
        if not files:
            raise FileNotFoundError(f"Manifest split {split!r} has 0 shards")
        return files
    if (p / f"{MANIFEST_V3}.stale").is_file():  # an interrupted v4 rebuild: globbing would train on half-written splits
        raise FileNotFoundError(f"{p}: shard rebuild did not finish ({MANIFEST_V3}.stale present, no {MANIFEST_V3})")
    target = p / split if (p / split).is_dir() else p
    files = sorted(target.glob("shard-*.tar"))
    if not files:
        raise FileNotFoundError(f"No shard-*.tar files found under {target}")
    return files


def _decode_v3_record(
    record: dict[str, Any],
    tokenizer: LatexTokenizerV3,
    ink_cfg: InkPreprocessV2Config,
    *,
    need_vision: bool,
    need_strokes: bool,
    rng: np.random.Generator | None,
    augment: AugmentV3Config | None,
    max_seq_tokens: int | None,
    drop_unk: bool = True,
    drop_overflow: bool = True,
) -> dict[str, Any] | None:
    meta = json.loads(record["json"])
    label = meta["normalized_latex"]
    body = tokenizer.encode_body(label)
    if max_seq_tokens is not None and len(body) + 2 > max_seq_tokens:
        return None
    if drop_unk and tokenizer.unk_id in body:
        return None

    do_aug = rng is not None and augment is not None and augment.enabled
    has_strokes = bool(meta.get("has_strokes")) and record.get("npz") is not None
    raw_strokes: list[np.ndarray] | None = None
    raw_times: list[np.ndarray | None] | None = None
    if has_strokes and (need_strokes or (need_vision and do_aug)):
        raw_strokes, raw_times = unpack_raw_strokes_npz(record["npz"])
        if do_aug:
            raw_strokes, raw_times = augment_raw_strokes_v3(raw_strokes, raw_times, rng, augment)  # type: ignore[arg-type]

    chunk_points = chunk_point_mask = chunk_meta = chunk_mask = None
    coarsened = False
    if need_strokes and raw_strokes is not None:
        chunked = chunk_ink_v2(
            raw_strokes,
            raw_times,
            ink_cfg,
            drop_timing=bool(do_aug and rng.random() < augment.timing_dropout),  # type: ignore[union-attr]
            post_resample_jitter=augment.post_resample_jitter if do_aug else 0.0,  # type: ignore[union-attr]
            rng=rng if do_aug else None,
        )
        if drop_overflow and chunked.overflowed:
            return None
        coarsened = chunked.coarsened
        v = max(chunked.valid_chunks, 1)
        chunk_points = torch.from_numpy(chunked.chunk_points[:v].copy())
        chunk_point_mask = torch.from_numpy(chunked.chunk_point_mask[:v].copy())
        chunk_meta = torch.from_numpy(chunked.chunk_meta[:v].copy())
        chunk_mask = torch.from_numpy(chunked.chunk_mask[:v].copy())

    image_tensor = None
    image_width = None
    if need_vision:
        if raw_strokes is not None and do_aug:
            rendered = render_strokes_to_strip_v3(
                raw_strokes,
                scale_jitter=float(rng.uniform(*augment.scale_jitter)),  # type: ignore[union-attr]
                stroke_width=float(rng.uniform(*augment.stroke_width_range)),  # type: ignore[union-attr]
            )
            image_width = int(rendered.image_width)
            arr = augment_raster_v3(strip_to_array(rendered), image_width, rng, augment, allow_band_mask=need_strokes)  # type: ignore[arg-type]
            image_tensor = torch.from_numpy(np.ascontiguousarray(arr))
        elif record.get("png") is not None:
            arr = decode_png(record["png"])
            image_width = int(min(arr.shape[-1], max(WIDTH_MULTIPLE_V3, int(meta["image_width"]))))
            if do_aug:
                arr = augment_raster_v3(arr, image_width, rng, augment, allow_band_mask=has_strokes and need_strokes)  # type: ignore[arg-type]
            image_tensor = torch.from_numpy(np.ascontiguousarray(arr))

    if chunk_points is None and image_tensor is None:
        return None
    l2r = torch.tensor([tokenizer.bos_l2r_id, *body, tokenizer.eos_id], dtype=torch.long)
    r2l = torch.tensor([tokenizer.bos_r2l_id, *reversed(body), tokenizer.eos_id], dtype=torch.long)
    return {
        "id": meta["id"],
        "source": meta["source"],
        "writer_id": meta.get("writer_id"),
        "latex": meta["latex"],
        "normalized_latex": label,
        "synthetic": bool(meta.get("synthetic", meta["source"] in SYNTHETIC_SOURCES_V3)),
        "coarsened": coarsened,
        "chunk_points": chunk_points,
        "chunk_point_mask": chunk_point_mask,
        "chunk_meta": chunk_meta,
        "chunk_mask": chunk_mask,
        "image": image_tensor,
        "image_width": image_width,
        "l2r_tokens": l2r,
        "r2l_tokens": r2l,
    }


def _load_tokenizer(tokenizer: LatexTokenizerV3 | str | Path) -> LatexTokenizerV3:
    return tokenizer if isinstance(tokenizer, LatexTokenizerV3) else LatexTokenizerV3.load(tokenizer)


def _aug_seed(seed: int, epoch: int, meta: dict[str, Any], rep_idx: int) -> list[int]:
    """Per-sample augmentation seed. The extra word exists only for the second copy of a 2x hard-clean row, which
    carries the same id as the first in already packed shards; every other row keeps its historical seed."""
    key = [seed, epoch, zlib.crc32(meta["id"].encode("utf-8")) & 0xFFFFFFFF, rep_idx]
    return [*key, 1] if meta.get("hard_clean_dup") else key


class InkTeXV3ShardDataset(IterableDataset):
    """Streaming v3 tar-shard dataset (stroke-only, vision-only or bimodal) with per-sample deterministic
    augmentation seeds keyed by ``(seed, epoch, crc32(sample_id), rep_idx)``."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        tokenizer: LatexTokenizerV3 | str | Path,
        *,
        need_vision: bool = True,
        need_strokes: bool = True,
        train: bool = True,
        seed: int = 1337,
        shuffle_buffer: int = 2048,
        max_seq_tokens: int | None = MAX_SEQ_TOKENS_V3,
        clean_human_only: bool = False,
        allowed_sources: Sequence[str] | None = None,
        source_upsample: dict[str, float] | None = None,
        augment: AugmentV3Config | None = None,
        ink_cfg: InkPreprocessV2Config | None = None,
    ):
        self.shards = resolve_v3_shards(root, split)
        self.split = split
        self.tokenizer = _load_tokenizer(tokenizer)
        self.need_vision = need_vision
        self.need_strokes = need_strokes
        self.train = train
        self.seed = seed
        self.shuffle_buffer = max(1, shuffle_buffer)
        self.max_seq_tokens = max_seq_tokens
        self.clean_human_only = clean_human_only
        self.allowed_sources = frozenset(allowed_sources) if allowed_sources else None
        self.source_upsample = {str(k): float(v) for k, v in source_upsample.items()} if source_upsample else None
        self.augment = (augment or AugmentV3Config()) if train else None
        self.ink_cfg = ink_cfg or InkPreprocessV2Config()
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _assignment(self) -> tuple[list[tuple[Path, int, int]], int]:
        info = get_worker_info()
        workers, worker = (info.num_workers, info.id) if info is not None else (1, 0)
        order = list(self.shards)
        if self.train:
            np.random.default_rng([self.seed, self.epoch]).shuffle(order)
        if workers <= len(order):
            return [(p, 0, 1) for p in order[worker::workers]], worker
        shard = worker % len(order)
        sharing = len(range(shard, workers, len(order)))
        return [(order[shard], worker // len(order), sharing)], worker

    def _keep(self, meta: dict[str, Any]) -> bool:
        synthetic = meta.get("synthetic", meta.get("source") in SYNTHETIC_SOURCES_V3)
        if self.clean_human_only and synthetic:
            return False
        if self.allowed_sources is not None and meta.get("source") not in self.allowed_sources:
            return False
        if self.need_strokes and not self.need_vision and not meta.get("has_strokes"):
            return False
        return True

    def __iter__(self) -> Iterator[dict[str, Any]]:
        plan, reader = self._assignment()
        order_rng = np.random.default_rng([self.seed, self.epoch, reader])
        load_npz = self.need_strokes or self.train

        def raw_iter() -> Iterator[tuple[dict[str, Any], int]]:
            for path, offset, stride in plan:
                for pos, rec in enumerate(iter_shard(path, load_npz=load_npz)):
                    if pos % stride != offset or rec["json"] is None:
                        continue
                    meta = json.loads(rec["json"])
                    if not self._keep(meta):
                        continue
                    factor = self.source_upsample.get(meta.get("source"), 1.0) if (self.train and self.source_upsample) else 1.0
                    reps = int(math.floor(factor)) + int(order_rng.random() < factor - math.floor(factor))
                    for rep_idx in range(reps):
                        yield rec, rep_idx

        records: Iterator[tuple[dict[str, Any], int]] = raw_iter()
        if self.train and self.shuffle_buffer > 1:
            def shuffled(src: Iterator[tuple[dict[str, Any], int]]) -> Iterator[tuple[dict[str, Any], int]]:
                buf: list[tuple[dict[str, Any], int]] = []
                for item in src:
                    if len(buf) < self.shuffle_buffer:
                        buf.append(item)
                        continue
                    idx = int(order_rng.integers(len(buf)))
                    yield buf[idx]
                    buf[idx] = item
                order_rng.shuffle(buf)
                yield from buf
            records = shuffled(records)

        yielded = 0
        for rec, rep_idx in records:
            aug_rng = None
            if self.train:
                aug_rng = np.random.default_rng(_aug_seed(self.seed, self.epoch, json.loads(rec["json"]), rep_idx))
            sample = _decode_v3_record(
                rec, self.tokenizer, self.ink_cfg,
                need_vision=self.need_vision, need_strokes=self.need_strokes,
                rng=aug_rng, augment=self.augment, max_seq_tokens=self.max_seq_tokens,
                drop_unk=True, drop_overflow=True,
            )
            if sample is not None:
                yielded += 1
                yield sample
        if yielded == 0:
            raise RuntimeError(f"InkTeXV3ShardDataset({self.split}) yielded 0 samples — check split/filters/shards!")


class InkTeXV3EvalDataset(Dataset):
    """Deterministic in-memory map-style dataset for locked val_crohme / val_mw splits (no aug, no drops)."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        tokenizer: LatexTokenizerV3 | str | Path,
        *,
        need_vision: bool = True,
        need_strokes: bool = True,
        ink_cfg: InkPreprocessV2Config | None = None,
    ):
        self.shards = resolve_v3_shards(root, split)
        self.tokenizer = _load_tokenizer(tokenizer)
        self.need_vision = need_vision
        self.need_strokes = need_strokes
        self.ink_cfg = ink_cfg or InkPreprocessV2Config()
        self.records = [rec for p in self.shards for rec in iter_shard(p, load_npz=need_strokes)]
        self.metas = [json.loads(rec["json"]) for rec in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = _decode_v3_record(
            self.records[idx], self.tokenizer, self.ink_cfg,
            need_vision=self.need_vision, need_strokes=self.need_strokes,
            rng=None, augment=None, max_seq_tokens=None, drop_unk=False, drop_overflow=False,
        )
        if sample is None:
            raise ValueError(f"Eval sample {idx} could not be decoded")
        return sample

    def width_bucket_batches(self, batch_size: int) -> list[list[int]]:
        """Batches grouped by each strip's own width bucket (batch-composition-invariant GRN padding)."""
        groups: dict[int, list[int]] = {}
        for idx, meta in enumerate(self.metas):
            w = int(meta.get("image_width", WIDTH_BUCKETS_V3[0]))
            groups.setdefault(select_width_bucket_v3(w), []).append(idx)
        return [idxs[s:s + batch_size] for b in sorted(groups) for idxs in (groups[b],)
                for s in range(0, len(idxs), batch_size)]


# --------------------------------------------------------------------------- Collate


def _pad_tokens(seqs: list[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    mask = torch.ones((len(seqs), max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
        mask[i, : len(s)] = False
    return out, mask


def collate_v3_batch(
    batch: Sequence[dict[str, Any]],
    *,
    pad_id: int = 0,
    static_buckets: bool = True,
    width_buckets: Sequence[int] = WIDTH_BUCKETS_V3,
) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate empty v3 batch")
    bsz = len(batch)

    chunk_points = chunk_point_mask = chunk_meta = chunk_mask = None
    if any(s.get("chunk_points") is not None for s in batch):
        max_n = max(len(s["chunk_points"]) for s in batch if s.get("chunk_points") is not None)
        pad_n = select_bucket(max_n, CHUNK_BUCKETS) if static_buckets else max_n
        chunk_points = torch.zeros((bsz, pad_n, CHUNK_SIZE, POINT_FEATURE_DIM), dtype=torch.float32)
        chunk_point_mask = torch.ones((bsz, pad_n, CHUNK_SIZE), dtype=torch.bool)
        chunk_meta = torch.zeros((bsz, pad_n, CHUNK_META_DIM), dtype=torch.float32)
        chunk_mask = torch.ones((bsz, pad_n), dtype=torch.bool)  # rows without ink stay fully masked
        for i, s in enumerate(batch):
            if s.get("chunk_points") is None:
                continue
            n = min(len(s["chunk_points"]), pad_n)
            chunk_points[i, :n] = s["chunk_points"][:n]
            chunk_point_mask[i, :n] = s["chunk_point_mask"][:n] if s.get("chunk_point_mask") is not None else False
            chunk_meta[i, :n] = s["chunk_meta"][:n]
            chunk_mask[i, :n] = s["chunk_mask"][:n]

    images = image_widths = None
    if any(s.get("image") is not None for s in batch):
        max_w = max(int(s["image"].shape[2]) for s in batch if s.get("image") is not None)
        pad_w = select_width_bucket_v3(max_w, width_buckets) if static_buckets else int(
            math.ceil(max_w / WIDTH_MULTIPLE_V3) * WIDTH_MULTIPLE_V3)
        images = torch.zeros((bsz, 2, STRIP_HEIGHT_V3, pad_w), dtype=torch.float32)
        image_widths = torch.zeros((bsz,), dtype=torch.long)  # 0 -> vision tokens fully masked
        for i, s in enumerate(batch):
            if s.get("image") is None:
                continue
            img = s["image"]
            w = min(int(img.shape[2]), pad_w)
            images[i, :, :, :w] = img[:, :, :w].float().div_(255.0)
            image_widths[i] = min(int(s["image_width"]), pad_w)

    l2r_tokens, l2r_mask = _pad_tokens([s["l2r_tokens"] for s in batch], pad_id)
    r2l_tokens, r2l_mask = _pad_tokens([s["r2l_tokens"] for s in batch], pad_id)
    return {
        "chunk_points": chunk_points,
        "chunk_point_mask": chunk_point_mask,
        "chunk_meta": chunk_meta,
        "chunk_mask": chunk_mask,
        "images": images,
        "image_widths": image_widths,
        "l2r_tokens": l2r_tokens,
        "l2r_mask": l2r_mask,
        "r2l_tokens": r2l_tokens,
        "r2l_mask": r2l_mask,
        "ids": [s["id"] for s in batch],
        "sources": [s["source"] for s in batch],
        "writer_ids": [s.get("writer_id") for s in batch],
        "latex": [s.get("latex", s["normalized_latex"]) for s in batch],
        "normalized_latex": [s["normalized_latex"] for s in batch],
        "synthetic": torch.tensor([bool(s.get("synthetic", False)) for s in batch], dtype=torch.bool),
        "coarsened": torch.tensor([bool(s.get("coarsened", False)) for s in batch], dtype=torch.bool),
    }


__all__ = [
    "FORMAT_VERSION_V3",
    "HUMAN_SOURCES_V3",
    "MANIFEST_V3",
    "SYNTHETIC_SOURCES_V3",
    "TOKENIZER_FILE_V3",
    "AugmentV3Config",
    "InkTeXV3EvalDataset",
    "InkTeXV3ShardDataset",
    "augment_raster_v3",
    "augment_raw_strokes_v3",
    "collate_v3_batch",
    "elastic_warp_strokes",
    "pack_raw_strokes_npz",
    "resolve_v3_shards",
    "unpack_raw_strokes_npz",
]
