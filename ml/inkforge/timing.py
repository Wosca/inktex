"""Learned pen timing for InkForge ink.

InkForge generates stroke geometry only. This module learns how long a real pen
takes to travel each part of that geometry, from human MathWriting ink that was
recorded with millisecond timestamps.

Ink is normalized exactly like InkForge training data (glyph-height units, origin
at the first point) and resampled every `SPACING` units along each stroke. Because
the points are evenly spaced, the time between two points is the inverse of pen
speed there. A small bidirectional transformer reads the whole drawing and predicts
a log-normal distribution for:

- each pen-down step (how long the pen took to cover the last `SPACING` of ink)
- each pen-up gap (the pause and travel time before a new stroke starts)

Sampling adds one speed factor per drawing (writers differ in overall speed) and
smooth correlated noise, so two renders of the same ink are not timed identically.

    python -m inkforge.timing build  --out E:/math-recogniser-training/inkforge_timing
    python -m inkforge.timing train  --data E:/math-recogniser-training/inkforge_timing
    python -m inkforge.timing retime in.jsonl out.jsonl --model .../inkforge_timing.pt
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v2.ink_preprocess import _dedupe_stroke, _resample_stroke, estimate_glyph_scale  # noqa: E402

SPACING = 0.12
MAX_POINTS = 512
N_FEATURES = 22
DRAW_RANGE_MS = (0.5, 400.0)
LIFT_RANGE_MS = (8.0, 3000.0)
KIND_FIRST, KIND_DRAW, KIND_LIFT = 0, 1, 2

_TRACE_RE = re.compile(r"<trace(?:\s[^>]*)?>(.*?)</trace>", re.DOTALL)


# ---------------------------------------------------------------------------
# Geometry -> features
# ---------------------------------------------------------------------------

def normalize_strokes(
    strokes: Sequence[np.ndarray], times: Sequence[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, float, np.ndarray]:
    """Scale by glyph height and move the first point to the origin, like InkForge data."""
    xy = [np.asarray(s, dtype=np.float64)[:, :2] for s in strokes if len(s)]
    h = estimate_glyph_scale(xy)
    if not math.isfinite(h) or h <= 1e-9:
        h = 1.0
    origin = xy[0][0].copy()
    out_xy, out_t = [], [] if times is not None else None
    for i, s in enumerate(xy):
        t = None if times is None else np.asarray(times[i], dtype=np.float64)
        s2, t2 = _dedupe_stroke((s - origin) / h, t, 1e-3)
        out_xy.append(s2)
        if out_t is not None:
            out_t.append(t2)
    return out_xy, out_t, h, origin


def resample(
    strokes: Sequence[np.ndarray], times: Sequence[np.ndarray] | None = None, spacing: float = SPACING,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    rs, rt = [], [] if times is not None else None
    for i, s in enumerate(strokes):
        r_xy, r_t, _ = _resample_stroke(s, None if times is None else times[i], spacing)
        rs.append(r_xy)
        if rt is not None:
            rt.append(r_t)
    return rs, rt


def point_features(strokes: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-point features `[N, N_FEATURES]` and point kinds `[N]` for resampled strokes."""
    n_total = sum(len(s) for s in strokes)
    feats = np.zeros((n_total, N_FEATURES), dtype=np.float32)
    kinds = np.full(n_total, KIND_DRAW, dtype=np.int64)
    n_strokes = len(strokes)
    pos = 0
    prev_end: np.ndarray | None = None
    for k, s in enumerate(strokes):
        n = len(s)
        d_prev = np.zeros((n, 2))
        d_next = np.zeros((n, 2))
        if n > 1:
            d = np.diff(s, axis=0)
            d_prev[1:] = d
            d_next[:-1] = d
        def unit(v: np.ndarray) -> np.ndarray:
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        up, un = unit(d_prev), unit(d_next)
        cos_turn = (up * un).sum(axis=1)
        sin_turn = up[:, 0] * un[:, 1] - up[:, 1] * un[:, 0]
        seg = np.linalg.norm(d_prev, axis=1)
        arc = np.cumsum(seg)
        length = float(arc[-1]) if n else 0.0
        w, h = (np.ptp(s[:, 0]), np.ptp(s[:, 1])) if n else (0.0, 0.0)
        f = feats[pos : pos + n]
        f[:, 0:2] = d_prev / SPACING
        f[:, 2:4] = d_next / SPACING
        f[:, 4] = cos_turn
        f[:, 5] = sin_turn
        f[0, 6] = 1.0
        f[-1, 7] = 1.0
        f[:, 8] = np.log1p(length)
        f[:, 9] = arc / max(length, 1e-6)
        f[:, 10] = math.log1p(n)
        f[:, 11] = math.log1p(w)
        f[:, 12] = math.log1p(h)
        f[:, 13] = s[:, 0] / 10.0
        f[:, 14] = s[:, 1] / 5.0
        f[:, 15] = k / max(n_strokes - 1, 1)
        f[:, 16] = (pos + np.arange(n)) / max(n_total - 1, 1)
        f[:, 17] = 1.0 if n == 1 else 0.0
        if prev_end is not None:
            jump = s[0] - prev_end
            f[0, 18:20] = jump
            f[0, 20] = math.log1p(float(np.linalg.norm(jump)))
            kinds[pos] = KIND_LIFT
        else:
            kinds[pos] = KIND_FIRST
        f[:, 21] = math.log1p(n_strokes)
        prev_end = s[-1]
        pos += n
    return feats, kinds


def stroke_windows(lengths: Sequence[int], max_points: int = MAX_POINTS) -> list[tuple[int, int]]:
    """Group consecutive strokes into windows of at most `max_points` points."""
    windows, start, count = [], 0, 0
    for i, n in enumerate(lengths):
        if count and count + n > max_points:
            windows.append((start, i))
            start, count = i, 0
        count += n
    windows.append((start, len(lengths)))
    return windows


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class InkTimingModel(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, d_ff: int = 768, dropout: float = 0.1):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.inp = nn.Sequential(nn.Linear(N_FEATURES, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.kind_embed = nn.Embedding(3, d_model)
        self.pos_embed = nn.Embedding(MAX_POINTS, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4)  # draw mu, draw log-sigma, lift mu, lift log-sigma
        # Start near typical human values (log ms) so early training is stable.
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([2.3, -0.5, 5.3, -0.2]))

    def forward(self, feats: Tensor, kinds: Tensor, pad_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(mu, log_sigma)` of log-milliseconds for each point's incoming step."""
        positions = torch.arange(feats.shape[1], device=feats.device)
        x = self.inp(feats) + self.kind_embed(kinds) + self.pos_embed(positions)[None]
        x = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
        out = self.head(x)
        lift = kinds.eq(KIND_LIFT)
        mu = torch.where(lift, out[..., 2], out[..., 0])
        log_sigma = torch.where(lift, out[..., 3], out[..., 1]).clamp(-4.0, 1.5)
        return mu, log_sigma


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _parse_timed_inkml(path: str) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if 'name="T"' not in text:
        return None
    strokes, times = [], []
    for body in _TRACE_RE.findall(text):
        rows = [r.split() for r in body.strip().split(",") if r.strip()]
        try:
            arr = np.asarray([[float(v) for v in r[:3]] for r in rows if len(r) >= 3], dtype=np.float64)
        except ValueError:
            return None
        if len(arr):
            strokes.append(arr[:, :2])
            times.append(arr[:, 2])
    if not strokes:
        return None
    starts = [t[0] for t in times]
    if any(b < a for a, b in zip(starts, starts[1:])):
        return None
    if any(np.any(np.diff(t) < 0) for t in times):
        return None
    for a, b in zip(times, times[1:]):
        if b[0] < a[-1]:
            return None
    return strokes, times


def _prepare_batch(paths: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for p in paths:
        parsed = _parse_timed_inkml(p)
        if parsed is None:
            continue
        xy, t, _, _ = normalize_strokes(*parsed)
        rs, rt = resample(xy, t)
        lens = np.asarray([len(s) for s in rs], dtype=np.int32)
        if lens.sum() < 4 or (lens.sum() > 4 * MAX_POINTS):
            continue
        pts = np.concatenate(rs).astype(np.float32)
        tt = np.concatenate(rt).astype(np.float64)
        tt -= tt[0]
        if not np.all(np.isfinite(tt)) or tt[-1] <= 0 or tt[-1] > 120_000:
            continue
        out.append((pts, lens, tt.astype(np.float32)))
    return out


def build_cache(src: Path, out_path: Path, limit: int, workers: int = 12) -> None:
    paths = sorted(str(p) for p in src.glob("*.inkml"))
    if limit:
        rng = np.random.default_rng(0)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), size=min(limit, len(paths)), replace=False))]
    chunks = [paths[i : i + 500] for i in range(0, len(paths), 500)]
    pts, lens, times, offsets, stroke_counts = [], [], [], [0], [0]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(_prepare_batch, chunks)):
            for p, l, t in batch:
                pts.append(p)
                lens.append(l)
                times.append(t)
                offsets.append(offsets[-1] + len(p))
                stroke_counts.append(stroke_counts[-1] + len(l))
            if i % 20 == 0:
                print(f"[build] {src.name}: {len(lens):,} samples from {(i + 1) * 500:,} files ({time.perf_counter() - t0:.0f}s)", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        xy=np.concatenate(pts), times=np.concatenate(times), stroke_lens=np.concatenate(lens),
        point_offsets=np.asarray(offsets, dtype=np.int64), stroke_offsets=np.asarray(stroke_counts, dtype=np.int64),
    )
    print(f"[build] wrote {len(lens):,} samples -> {out_path}")


class TimedInk:
    def __init__(self, path: Path):
        z = np.load(path)
        self.xy, self.times, self.lens = z["xy"], z["times"], z["stroke_lens"]
        self.p_off, self.s_off = z["point_offsets"], z["stroke_offsets"]

    def __len__(self) -> int:
        return len(self.p_off) - 1

    def sample(self, i: int) -> tuple[list[np.ndarray], np.ndarray]:
        lens = self.lens[self.s_off[i] : self.s_off[i + 1]]
        pts = self.xy[self.p_off[i] : self.p_off[i + 1]]
        strokes = np.split(pts, np.cumsum(lens)[:-1])
        return strokes, self.times[self.p_off[i] : self.p_off[i + 1]].astype(np.float64)

    def window(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A random run of whole strokes (at most MAX_POINTS points) with targets in log-ms."""
        strokes, t = self.sample(i)
        lens = [len(s) for s in strokes]
        windows = stroke_windows(lens)
        a, b = windows[int(rng.integers(len(windows)))]
        first = sum(lens[:a])
        n = sum(lens[a:b])
        strokes = [s.astype(np.float64) for s in strokes[a:b]]
        if n > MAX_POINTS:  # one enormous stroke
            strokes, n = [strokes[0][:MAX_POINTS]], MAX_POINTS
        origin = strokes[0][0].copy()
        feats, kinds = point_features([s - origin for s in strokes])
        tw = t[first : first + n]
        dt = np.zeros(n, dtype=np.float32)
        dt[1:] = np.diff(tw)
        target = np.zeros(n, dtype=np.float32)
        draw = kinds == KIND_DRAW
        lift = kinds == KIND_LIFT
        target[draw] = np.log(np.clip(dt[draw], *DRAW_RANGE_MS))
        target[lift] = np.log(np.clip(dt[lift], *LIFT_RANGE_MS))
        return feats, kinds, target


def collate(items: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], device: torch.device):
    n = max(len(f) for f, _, _ in items)
    b = len(items)
    feats = torch.zeros(b, n, N_FEATURES)
    kinds = torch.zeros(b, n, dtype=torch.long)
    target = torch.zeros(b, n)
    pad = torch.ones(b, n, dtype=torch.bool)
    for j, (f, k, t) in enumerate(items):
        m = len(f)
        feats[j, :m] = torch.from_numpy(f)
        kinds[j, :m] = torch.from_numpy(k)
        target[j, :m] = torch.from_numpy(t)
        pad[j, :m] = False
    return feats.to(device), kinds.to(device), target.to(device), pad.to(device)


def gaussian_nll(mu: Tensor, log_sigma: Tensor, target: Tensor) -> Tensor:
    return log_sigma + 0.5 * ((target - mu) / log_sigma.exp()).square() + 0.5 * math.log(2 * math.pi)


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def heuristic_log_dt(kinds: np.ndarray, feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The previous timer (`composer.synthesize_realistic_times`) in this module's units."""
    ms_per_unit = float(rng.uniform(170.0, 320.0))
    out = np.zeros(len(kinds))
    draw = kinds == KIND_DRAW
    lift = kinds == KIND_LIFT
    out[draw] = np.log(SPACING * ms_per_unit)
    jump = np.expm1(feats[lift, 20])
    out[lift] = np.log(np.clip(80.0 + jump * ms_per_unit * 0.55 + 50.0, *LIFT_RANGE_MS))
    return out


@torch.no_grad()
def evaluate(model: InkTimingModel, data: TimedInk, n: int, device: torch.device) -> dict[str, float]:
    """Compare against the heuristic timer on held-out writers.

    `shape` errors remove each drawing's mean log-time first, so they measure the speed
    *profile* (where the pen slows, how pauses compare) independent of overall speed.
    """
    model.eval()
    rng = np.random.default_rng(123)
    idx = rng.choice(len(data), size=min(n, len(data)), replace=False)
    stats: dict[str, list[float]] = {k: [] for k in (
        "nll", "draw_shape_model", "draw_shape_heur", "lift_shape_model", "lift_shape_heur",
        "lift_abs_model", "lift_abs_heur", "dur_model", "dur_heur",
    )}
    for start in range(0, len(idx), 64):
        items = [data.window(int(i), rng) for i in idx[start : start + 64]]
        feats, kinds, target, pad = collate(items, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mu, ls = model(feats, kinds, pad)
        mu, ls = mu.float(), ls.float()
        valid = (~pad) & kinds.ne(KIND_FIRST)
        stats["nll"].append(float(gaussian_nll(mu, ls, target)[valid].mean()))
        for j, (f, k, t) in enumerate(items):
            m = len(k)
            pm = mu[j, :m].cpu().numpy()
            ph = heuristic_log_dt(k, f, rng)
            for kind, name in ((KIND_DRAW, "draw"), (KIND_LIFT, "lift")):
                sel = k == kind
                if sel.sum() < 2:
                    continue
                for pred, tag in ((pm, "model"), (ph, "heur")):
                    err = (pred[sel] - pred[sel].mean()) - (t[sel] - t[sel].mean())
                    stats[f"{name}_shape_{tag}"].append(float(np.abs(err).mean()))
                if kind == KIND_LIFT:
                    stats["lift_abs_model"].append(float(np.abs(pm[sel] - t[sel]).mean()))
                    stats["lift_abs_heur"].append(float(np.abs(ph[sel] - t[sel]).mean()))
            sel = k != KIND_FIRST
            real = np.exp(t[sel]).sum()
            stats["dur_model"].append(abs(math.log(np.exp(pm[sel] + 0.5 * np.exp(2 * ls[j, :m].cpu().numpy()[sel])).sum() / real)))
            stats["dur_heur"].append(abs(math.log(np.exp(ph[sel]).sum() / real)))
    model.train()
    return {k: float(np.mean(v)) for k, v in stats.items() if v}


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_data = TimedInk(args.data / "train.npz")
    val_data = TimedInk(args.data / "valid.npz")
    print(f"[train] {len(train_data):,} train / {len(val_data):,} held-out writers' samples on {device}")
    model = InkTimingModel().to(device)
    print(f"[train] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        items = [train_data.window(int(i), rng) for i in rng.integers(0, len(train_data), size=args.batch_size)]
        feats, kinds, target, pad = collate(items, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mu, ls = model(feats, kinds, pad)
        valid = (~pad) & kinds.ne(KIND_FIRST)
        loss = gaussian_nll(mu.float(), ls.float(), target)[valid].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"[train] step {step} nll={loss.item():.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, val_data, args.eval_samples, device)
            print("[eval] " + json.dumps({"step": step, **{k: round(v, 4) for k, v in metrics.items()}}), flush=True)
            if metrics["nll"] < best:
                best = metrics["nll"]
                torch.save({"format": "inkforge-timing-v1", "config": model.cfg, "state_dict": model.state_dict(),
                            "spacing": SPACING, "step": step, "metrics": metrics}, out / "inkforge_timing.pt")
    print(f"[train] best held-out nll={best:.4f} -> {out / 'inkforge_timing.pt'}")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def load_timing_model(path: str | Path, device: str | torch.device = "cpu") -> InkTimingModel:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = InkTimingModel(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def _smooth_noise(n: int, rng: np.random.Generator, rho: float = 0.5) -> np.ndarray:
    z = rng.normal(size=n)
    out = np.empty(n)
    acc = 0.0
    scale = math.sqrt(1 - rho * rho)
    for i in range(n):
        acc = rho * acc + scale * z[i]
        out[i] = acc
    return out


@torch.no_grad()
def predict_times(
    model: InkTimingModel,
    strokes: Sequence[np.ndarray],
    rng: np.random.Generator,
    *,
    speed: float | None = None,
    noise: float = 0.85,
    writer_spread: float = 0.22,
) -> list[np.ndarray]:
    """Timestamps (ms, starting at 0) for each point of each stroke in any coordinate units.

    `speed` > 1 writes faster. When omitted, one log-normal speed factor is drawn per call
    (`writer_spread` is its standard deviation in log space). `noise` scales smooth
    per-point variation relative to the model's own uncertainty. The defaults match
    held-out MathWriting writers: overall speed spread 0.225, per-point residuals 0.85x
    the predicted sigma with lag-1 autocorrelation 0.5. Lower `noise` gives smoother playback.
    """
    device = next(model.parameters()).device
    norm, _, _, _ = normalize_strokes(strokes)
    rs, _ = resample(norm)
    feats_all: list[np.ndarray] = []
    kinds_all: list[np.ndarray] = []
    mus, sigmas = [], []
    for a, b in stroke_windows([len(s) for s in rs]):
        window = rs[a:b]
        if sum(len(s) for s in window) > MAX_POINTS:
            window = [window[0][:MAX_POINTS]]
        origin = window[0][0]
        f, k = point_features([s - origin for s in window])
        if a > 0:  # the first stroke of a later window still follows a pen lift
            k[0] = KIND_LIFT
            jump = window[0][0] - rs[a - 1][-1]
            f[0, 18:20] = jump
            f[0, 20] = math.log1p(float(np.linalg.norm(jump)))
        ft = torch.from_numpy(f)[None].to(device)
        kt = torch.from_numpy(k)[None].to(device)
        mu, ls = model(ft, kt, torch.zeros_like(kt, dtype=torch.bool))
        feats_all.append(f)
        kinds_all.append(k)
        mus.append(mu[0].float().cpu().numpy())
        sigmas.append(ls[0].float().exp().cpu().numpy())
    kinds = np.concatenate(kinds_all)
    mu = np.concatenate(mus)
    sigma = np.concatenate(sigmas)
    n = len(kinds)
    offset = -math.log(speed) if speed else float(rng.normal(0.0, writer_spread))
    log_dt = mu + offset + noise * sigma * _smooth_noise(n, rng)
    dt = np.exp(log_dt)
    draw, lift = kinds == KIND_DRAW, kinds == KIND_LIFT
    dt[draw] = np.clip(dt[draw], *DRAW_RANGE_MS)
    dt[lift] = np.clip(dt[lift], *LIFT_RANGE_MS)
    dt[kinds == KIND_FIRST] = 0.0
    t_resampled = np.cumsum(dt)

    # Map times on the resampled points back onto the caller's original points by arc length.
    out: list[np.ndarray] = []
    pos = 0
    for s_norm, s_rs in zip(norm, rs):
        m = len(s_rs)
        tr = t_resampled[pos : pos + m]
        pos += m
        if m == 1 or len(s_norm) == 1:
            out.append(np.full(len(s_norm), tr[0]))
            continue
        cum = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(s_norm, axis=0), axis=1))))
        targets = np.concatenate((np.arange(m - 1) * SPACING, [cum[-1]]))
        out.append(np.interp(cum, targets, tr))
    # Restore any empty input strokes so the output lines up with the input.
    result, j = [], 0
    for s in strokes:
        if len(s):
            result.append(out[j])
            j += 1
        else:
            result.append(np.empty(0))
    return result


def retime_jsonl(src: Path, dst: Path, model: InkTimingModel, seed: int, **kwargs) -> int:
    rng = np.random.default_rng(seed)
    count = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            strokes = [np.asarray([[p["x"], p["y"]] for p in s["points"]], dtype=np.float64) for s in rec["strokes"]]
            times = predict_times(model, strokes, rng, **kwargs)
            for s, t in zip(rec["strokes"], times):
                for p, ms in zip(s["points"], t):
                    p["time"] = round(float(ms), 2)
            rec.setdefault("metadata", {})["timing"] = "inkforge-timing-v1"
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Extract timed, normalized ink from MathWriting")
    b.add_argument("--mathwriting", type=Path, default=Path(r"E:\mathwriting-2024"))
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--train-limit", type=int, default=120_000)
    b.add_argument("--workers", type=int, default=5, help="Each worker loads torch; too many exhaust the Windows page file")
    t = sub.add_parser("train", help="Train the timing model")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch-size", type=int, default=48)
    t.add_argument("--lr", type=float, default=6e-4)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--eval-samples", type=int, default=1500)
    t.add_argument("--seed", type=int, default=2026)
    r = sub.add_parser("retime", help="Replace the timestamps in a stroke-latex-v1 JSONL file")
    r.add_argument("src", type=Path)
    r.add_argument("dst", type=Path)
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--speed", type=float, help="Fixed speed factor (>1 is faster); random per sample when omitted")
    r.add_argument("--noise", type=float, default=0.85)
    r.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        build_cache(args.mathwriting / "valid", args.out / "valid.npz", 0, args.workers)
        build_cache(args.mathwriting / "train", args.out / "train.npz", args.train_limit, args.workers)
    elif args.cmd == "train":
        args.out = args.out or args.data
        train(args)
    else:
        model = load_timing_model(args.model, "cuda" if torch.cuda.is_available() else "cpu")
        n = retime_jsonl(args.src, args.dst, model, args.seed, speed=args.speed, noise=args.noise)
        print(f"[retime] {n} samples -> {args.dst}")


if __name__ == "__main__":
    main()
