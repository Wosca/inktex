"""InkTeX v3 high-resolution strip rasterizer: H=192, static width buckets up to W=1536.

v3 reuses the proven v2 rendering kernels (glyph-referenced scaling capped by both canvas dimensions,
supersampled ink + stroke-order channel, offline background removal + connected-component glyph
height) and only changes the geometry:

  - ``WIDTH_BUCKETS_V3 = (256, 512, 768, 1024, 1536)``: >=40-token equations no longer get squeezed
    into 1024px, so scripts and primes stay crisp (~40px glyphs).
  - ``TARGET_GLYPH_PX_V3 = 40``.
  - ``width_constrained`` is exposed exactly as in v2 (true horizontal compression, used by the
    UniMER squish filter).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from v2.vision_raster import (
    SUPERSAMPLE_V2,
    RasterizedStripV2,
    normalize_offline_image_to_strip_v2,
    render_strokes_to_strip_v2,
    select_width_bucket,
)

STRIP_HEIGHT_V3 = 192
WIDTH_BUCKETS_V3 = (256, 512, 768, 1024, 1536)
TARGET_GLYPH_PX_V3 = 40.0
PADDING_V3 = 12
WIDTH_MULTIPLE_V3 = 16
SUPERSAMPLE_V3 = SUPERSAMPLE_V2
MAX_WIDTH_V3 = WIDTH_BUCKETS_V3[-1]

RasterizedStripV3 = RasterizedStripV2


def select_width_bucket_v3(used_width: float, buckets: Sequence[int] = WIDTH_BUCKETS_V3) -> int:
    return select_width_bucket(used_width, buckets)


def render_strokes_to_strip_v3(
    strokes: Sequence[np.ndarray],
    *,
    height: int = STRIP_HEIGHT_V3,
    width_buckets: Sequence[int] = WIDTH_BUCKETS_V3,
    padding: int = PADDING_V3,
    target_glyph_px: float = TARGET_GLYPH_PX_V3,
    scale_jitter: float = 1.0,
    stroke_width: float | None = None,
    bucket_override: int | None = None,
) -> RasterizedStripV3:
    """Render online ink to an LA strip (ch0 ink, ch1 stroke-order progress) of width <= 1536."""
    return render_strokes_to_strip_v2(
        strokes,
        height=height,
        width_buckets=width_buckets,
        padding=padding,
        target_glyph_px=target_glyph_px,
        scale_jitter=scale_jitter,
        stroke_width=stroke_width,
        bucket_override=bucket_override,
    )


def normalize_offline_image_to_strip_v3(
    img: Image.Image | bytes | Path | str,
    *,
    height: int = STRIP_HEIGHT_V3,
    width_buckets: Sequence[int] = WIDTH_BUCKETS_V3,
    padding: int = PADDING_V3,
    target_glyph_px: float = TARGET_GLYPH_PX_V3,
    scale_jitter: float = 1.0,
) -> RasterizedStripV3:
    """Normalize an offline photo/scan/print to an LA strip (order channel = 0) of width <= 1536."""
    if isinstance(img, str):
        img = Path(img)
    return normalize_offline_image_to_strip_v2(
        img,
        height=height,
        width_buckets=width_buckets,
        padding=padding,
        target_glyph_px=target_glyph_px,
        scale_jitter=scale_jitter,
    )


def strip_to_array(strip: RasterizedStripV3) -> np.ndarray:
    """Return the strip as a contiguous ``[2, H, W_bucket]`` uint8 array."""
    return np.ascontiguousarray(np.asarray(strip.image, dtype=np.uint8).transpose(2, 0, 1))


__all__ = [
    "MAX_WIDTH_V3",
    "PADDING_V3",
    "STRIP_HEIGHT_V3",
    "TARGET_GLYPH_PX_V3",
    "WIDTH_BUCKETS_V3",
    "WIDTH_MULTIPLE_V3",
    "RasterizedStripV3",
    "normalize_offline_image_to_strip_v3",
    "render_strokes_to_strip_v3",
    "select_width_bucket_v3",
    "strip_to_array",
]
