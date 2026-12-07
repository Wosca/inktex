"""InkTeX v3: ~125M high-res bimodal math recognizer.

Modules:
  - tokenizer_v3:      Standardizer v3 + ~420-token bidirectional tokenizer (keeps real STEM tokens)
  - vision_raster_v3:  H=192 strips with width buckets up to W=1536
  - model_v3:          ConvNeXt-V2 FPN + global 2D-RoPE vision, 14L stroke encoder, symmetric
                       bidirectional cross fusion, 6L shared L2R/R2L decoder (KV-cached greedy + beam)
  - shards_v3:         `inktex-shards-v3` datasets, collate, AugmentV3Config
  - pack_v3:           leak-free unified shard packer (reuses LeakageDenyIndexV2 fail-closed)
  - train_v3:          Stage A / B0 / B / C trainer + checkpoint souping
  - eval_v3:           official evaluator with Standardizer v2 AND v3 metrics
"""
from __future__ import annotations

__all__ = [
    "tokenizer_v3",
    "vision_raster_v3",
    "model_v3",
    "shards_v3",
    "pack_v3",
    "train_v3",
    "eval_v3",
]
