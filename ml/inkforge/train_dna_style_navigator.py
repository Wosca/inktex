"""Phase 3A: 10-Axis Disentangled Handwriting DNA Style Navigator (`dna_navigator.npz`).

Maps the 59,954 human equations in `inkforge_data_v4_clean_v3` (from `handwriting_dna_60k.jsonl`)
through InkForge's frozen `style_encoder` to obtain 64-D continuous writer latents `Z`, then fits
a ridge-regularized linear model separating:
  - Identity subspace `X_id`   (6 dims: slant, angularity, aspect_ratio, flourish_style one-hot)
  - Quality subspace  `X_qual` (6 dims: baseline_straightness, spacing, script_clarity,
                                        fraction_neatness, aesthetic_neatness, distinctive_glyphs)

Computes orthogonalized steering vectors `W_qual_orth` (projected orthogonal to the identity
subspace) so dialing up `aesthetic_neatness / script_clarity / baseline_straightness` preserves
each writer's personal `slant / angularity / flourish` with ZERO changes to InkForge's CoreML graph!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import os

ML_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.dataset import InkForgeDataset, extract_style_strokes  # noqa: E402
from inkforge.generate_overnight import _load_generator_checkpoint  # noqa: E402


@torch.inference_mode()
def extract_style_latents(
    model: torch.nn.Module,
    cache_dir: Path,
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode each row's own ink (dataset items hold a DIFFERENT row by the same writer, or nothing)."""
    ds = InkForgeDataset(cache_dir, split="train", augment=False, cfg=model.cfg)
    latents, kept = [], []
    use_amp = device.type == "cuda"
    for start in range(0, len(indices), batch_size):
        rows = []
        for idx in indices[start : start + batch_size]:
            item = extract_style_strokes(
                ds._get_raw_strokes(int(idx)), max_strokes=model.cfg.style_max_strokes, points_per_stroke=model.cfg.style_points,
            )
            if not item[2].all():
                rows.append(item)
                kept.append(int(idx))
        if not rows:
            continue
        style_pts, style_asp, style_mask = (
            torch.from_numpy(np.stack(part)).to(device) for part in zip(*rows)
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            mu, _ = model.style_encoder(style_pts, style_asp, style_mask.bool())
        latents.append(mu.float().cpu().numpy())
    return np.concatenate(latents, axis=0), np.asarray(kept, dtype=np.int64)


def fit_disentangled_navigator(Z: np.ndarray, dna: np.ndarray, *, ridge: float = 10.0) -> dict[str, np.ndarray]:
    """Fit `Z ~ [X_id, X_qual] @ W + b` and orthogonalize neatness directions against identity."""
    Z64 = Z.astype(np.float64)
    X = dna.astype(np.float64)
    X_id = X[:, :6]
    X_qual = X[:, 6:]

    z_mean = Z64.mean(axis=0, keepdims=True)
    x_mean = X.mean(axis=0, keepdims=True)
    Zc = Z64 - z_mean
    Xc = X - x_mean

    # Ridge fit over all 12 axes jointly
    A = Xc.T @ Xc + ridge * np.eye(Xc.shape[1])
    W_all = np.linalg.solve(A, Xc.T @ Zc)  # (12, D)
    W_id = W_all[:6]     # (6, D)
    W_qual = W_all[6:]   # (6, D)

    # Orthonormal basis for identity directions in style space -> project neatness directions orthogonal to identity
    Q_id, _ = np.linalg.qr(W_id.T)  # (D, 6)
    W_qual_orth = W_qual - (W_qual @ Q_id) @ Q_id.T

    # Primary composite "clean & crisp" direction: baseline_straightness + script_clarity + fraction_neatness + aesthetic_neatness
    neat_weights = np.array([0.25, 0.0, 0.30, 0.20, 0.25, 0.0], dtype=np.float64)
    delta_neat_orth = (neat_weights @ W_qual_orth)
    delta_neat_unit = delta_neat_orth / max(1e-8, float(np.linalg.norm(delta_neat_orth)))

    # R^2 diagnostic on full joint fit
    Z_hat = Xc @ W_all + z_mean
    r2 = 1.0 - float(((Z64 - Z_hat) ** 2).sum() / max(1e-8, ((Z64 - z_mean) ** 2).sum()))

    # Also fit reverse predictor: linear probe Z -> aesthetic_neatness (col 10) to measure separability
    Az = Zc.T @ Zc + 100.0 * np.eye(Zc.shape[1])
    probe_w = np.linalg.solve(Az, Zc.T @ Xc[:, 10])
    neat_hat = Zc @ probe_w + x_mean[0, 10]
    corr = float(np.corrcoef(X[:, 10], neat_hat)[0, 1])

    return {
        "z_mean": z_mean.squeeze(0).astype(np.float32),
        "x_mean": x_mean.squeeze(0).astype(np.float32),
        "W_id": W_id.astype(np.float32),
        "W_qual": W_qual.astype(np.float32),
        "W_qual_orth": W_qual_orth.astype(np.float32),
        "Q_id": Q_id.astype(np.float32),
        "delta_neat_orth": delta_neat_orth.astype(np.float32),
        "delta_neat_unit": delta_neat_unit.astype(np.float32),
        "neatness_probe_w": probe_w.astype(np.float32),
        "r2_joint": np.array([r2], dtype=np.float32),
        "neatness_corr": np.array([corr], dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit 10-axis disentangled DNA style navigator on InkForge")
    parser.add_argument("--ckpt", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_v3_spelled_ft\best.pt"))
    parser.add_argument("--cache-dir", type=Path, default=Path(r"E:\math-recogniser-training\inkforge_data_v4_clean_v3"))
    parser.add_argument("--out-npz", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v4\phase3_inkforge\dna_navigator.npz"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = _load_generator_checkpoint(args.ckpt, device)
    model.eval()

    tr = args.cache_dir / "train"
    dna_full_mask = np.load(tr / "dna_full_mask.npy")
    dna_feats = np.load(tr / "dna_features.npy")
    idxs = np.flatnonzero(dna_full_mask > 0)
    print(f"[dna-nav] Extracting 64-D style latents for {len(idxs):,} DNA-labeled human rows...", flush=True)

    Z, idxs = extract_style_latents(model, args.cache_dir, idxs, device, batch_size=args.batch_size)
    nav = fit_disentangled_navigator(Z, dna_feats[idxs])

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **nav)
    summary = {
        "ckpt": str(args.ckpt),
        "n_samples": int(len(idxs)),
        "style_dim": int(Z.shape[1]),
        "r2_joint": round(float(nav["r2_joint"][0]), 4),
        "neatness_corr": round(float(nav["neatness_corr"][0]), 4),
        "delta_neat_norm": round(float(np.linalg.norm(nav["delta_neat_orth"])), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.out_npz.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[dna-nav] DONE -> {args.out_npz} | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
