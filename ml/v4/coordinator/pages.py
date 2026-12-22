"""Page loading, scale normalisation, candidate stroke links, augmentation and batching."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from v4.coordinator.schema import UNLABELLED

N_POINTS = 24
N_GEOM = 8
N_INK = 64  # denser copy used to draw the page image


def resample(p: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """Equal arc-length points: removes pen sampling rate, which would otherwise reveal the data source."""
    p = p[:, :2]
    if len(p) == 1:
        return np.repeat(p, n, 0)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] <= 0:
        return np.repeat(p[:1], n, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def load_pages(path: Path, n: int = N_POINTS) -> list[dict]:
    """Each page: pts (S, n, 2) in raw units and meta (S, 4), strokes in writing order."""
    d = np.load(path)
    points, lens, page_strokes, meta = d["points"], d["stroke_lens"], d["page_strokes"], d["meta"]
    docs, writers = d["docs"].tolist(), d["writers"].tolist()  # npz re-reads the file on every access
    so, po = np.r_[0, np.cumsum(lens)], np.r_[0, np.cumsum(page_strokes)]
    pages = [{"doc": docs[i], "writer": writers[i], "meta": meta[po[i]:po[i + 1]],
              "pts": np.stack([resample(points[so[s]:so[s + 1]], n) for s in range(po[i], po[i + 1])]).astype(np.float32)}
             for i in range(len(page_strokes))]
    if "relations" in d.files:  # sources with annotated relations also store what each group is
        rel, info, ro = d["relations"], d["info"].tolist(), np.r_[0, np.cumsum(d["page_relations"])]
        for i, p in enumerate(pages):
            p.update(relations=rel[ro[i]:ro[i + 1]], info=json.loads(info[i]))
    return pages


def page_scale(pts: np.ndarray) -> float:
    """Typical handwriting size: median of the larger stroke side, ignoring dots."""
    side = np.ptp(pts, axis=1).max(1)
    big = side[side > 0.15 * np.median(side)] if len(side) else side
    return float(max(np.median(big), 1e-3)) if len(big) else 1.0


def candidate_links(box: np.ndarray, k_space: int = 12, k_time: int = 3) -> np.ndarray:
    """Undirected (E, 2) i<j pairs: nearest boxes by edge gap, plus neighbours in writing order."""
    n = len(box)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    gap = [np.maximum(0, np.maximum(box[:, None, a] - box[None, :, a + 2], box[None, :, a] - box[:, None, a + 2])) for a in (0, 1)]
    ctr = (box[:, :2] + box[:, 2:]) / 2
    dist = np.hypot(*gap) + 0.05 * np.hypot(*(ctr[:, None] - ctr[None]).transpose(2, 0, 1))  # centre breaks overlap ties
    np.fill_diagonal(dist, np.inf)
    k = min(k_space, n - 1)
    nn = np.argpartition(dist, k - 1, axis=1)[:, :k]
    pairs = [np.stack([np.repeat(np.arange(n), k), nn.ravel()], 1)]
    for d in range(1, min(k_time, n - 1) + 1):
        pairs.append(np.stack([np.arange(n - d), np.arange(d, n)], 1))
    return np.unique(np.sort(np.concatenate(pairs), 1), axis=0)


def augment(page: dict, rng: np.random.Generator) -> dict:
    pts, meta = page["pts"], page["meta"]
    n = len(pts)
    if n > 60 and rng.random() < 0.5:  # partial page, as during live writing
        m = int(rng.integers(40, n))
        a = int(rng.integers(0, n - m + 1))
        pts, meta = pts[a:a + m], meta[a:a + m]
    if rng.random() < 0.5:
        keep = rng.random(len(pts)) > rng.uniform(0, 0.06)
        if keep.sum() > 8:
            pts, meta = pts[keep], meta[keep]
    th, sh = rng.normal(0, 0.05), rng.normal(0, 0.08)
    sx, sy = np.exp(rng.normal(0, 0.10, 2))
    c, s = np.cos(th), np.sin(th)
    A = np.array([[c, -s], [s, c]]) @ np.array([[sx, sh], [0, sy]])
    pts = pts @ A.T.astype(np.float32)
    sc = page_scale(pts)
    pts = pts + rng.normal(0, 0.06 * sc, (len(pts), 1, 2)) + rng.normal(0, 0.012 * sc, pts.shape)
    return {**page, "pts": pts.astype(np.float32), "meta": meta}


def featurize(page: dict) -> dict:
    pts = page["pts"] / page_scale(page["pts"])
    ink = None
    if pts.shape[1] != N_POINTS:  # already evenly spaced, so thinning by index keeps equal spacing
        ink, at = pts - pts.reshape(-1, 2).min(0), np.linspace(0, pts.shape[1] - 1, N_POINTS)
        lo_i = np.minimum(at.astype(int), pts.shape[1] - 2)
        f = (at - lo_i)[None, :, None].astype(pts.dtype)
        pts = pts[:, lo_i] * (1 - f) + pts[:, lo_i + 1] * f
    lo, hi = pts.min(1), pts.max(1)
    ctr, size = (lo + hi) / 2, hi - lo
    origin = np.r_[lo.min(0)]
    box = np.concatenate([lo, hi], 1)
    local = (pts - ctr[:, None]) / np.maximum(size.max(1), 0.05)[:, None, None]
    step = np.diff(local, axis=1, prepend=local[:, :1])
    length = np.hypot(*np.diff(pts, axis=1).transpose(2, 0, 1)).sum(1)
    pos = (ctr - origin) / 20.0
    geom = np.concatenate([pos, np.log1p(size), np.log1p(length)[:, None], np.log1p(size.max(1) / 0.05)[:, None],
                           (pts[:, -1] - pts[:, 0]) / np.maximum(size.max(1), 0.05)[:, None]], 1)
    links = candidate_links(box)
    g = page["meta"][:, 1]
    extra = {} if ink is None else {"ink": ink.astype(np.float32), "relations": page.get("relations")}
    return {**extra, "shape": np.concatenate([local, step], 2).astype(np.float32), "geom": geom.astype(np.float32),
            "box": box.astype(np.float32), "cls": page["meta"][:, 0].astype(np.int64), "group": g.astype(np.int64),
            "links": links, "same": (g[links[:, 0]] == g[links[:, 1]]).astype(np.float32)}


def collate(items: list[dict]) -> dict[str, torch.Tensor]:
    n = max(len(x["cls"]) for x in items)
    b = len(items)
    out = {"shape": torch.zeros(b, n, N_POINTS, 4), "geom": torch.zeros(b, n, N_GEOM), "box": torch.zeros(b, n, 4),
           "cls": torch.full((b, n), UNLABELLED), "mask": torch.zeros(b, n, dtype=torch.bool)}
    if "ink" in items[0]:
        out["ink"] = torch.zeros(b, n, items[0]["ink"].shape[1], 2)
    links, same = [], []
    for i, x in enumerate(items):
        if "ink" in x:
            out["ink"][i, :len(x["cls"])] = torch.from_numpy(x["ink"])
        m = len(x["cls"])
        for k in ("shape", "geom", "box", "cls"):
            out[k][i, :m] = torch.from_numpy(x[k])
        out["mask"][i, :m] = True
        links.append(torch.from_numpy(np.c_[np.full(len(x["links"]), i), x["links"]]))
        same.append(torch.from_numpy(x["same"]))
    out["links"], out["same"] = torch.cat(links).long(), torch.cat(same)
    return out
