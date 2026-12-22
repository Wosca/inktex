"""Compose student-like pages from HUMAN strokes with exact group labels.

Aimed at what real pages lack or the model gets wrong: multi-line working (one group per line), prose directly beside
equations, and maths labels on diagrams. Prose, tables and drawings come from IAMonDo train pages; equations come from
CROHME train and IAMonDo train. All lengths are in handwriting units (1 = typical stroke size).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from v4.coordinator.pages import N_POINTS, page_scale, resample
from v4.coordinator.schema import CLASS_ID

PROSE, MATH, LABEL, DRAW, LINK, BOX, MARK, SCRATCH = (CLASS_ID[c] for c in (
    "prose", "math", "math_label", "drawing", "connector", "container", "mark", "scratch"))


def _norm(pts: np.ndarray) -> np.ndarray:
    pts = pts / page_scale(pts)
    return (pts - pts.reshape(-1, 2).min(0)).astype(np.float32)


class Library:
    """Reusable pieces cut from training pages. Never build this from val or test pages."""

    def __init__(self, real_pages: list[dict], equations: list[dict]) -> None:
        self.prose, self.figures, self.eq_real = [], [], []
        for p in real_pages:
            pts, m = p["pts"], p["meta"]
            scale = page_scale(pts)
            for b in np.unique(m[m[:, 2] >= 0, 2]):
                s = m[:, 2] == b
                if s.sum() >= 6 and (m[s, 0] == PROSE).any() and not (m[s, 0] == MATH).any():
                    self.prose.append(self._piece(pts[s], m[s], scale))
            for d in np.unique(m[m[:, 3] >= 0, 3]):
                s = m[:, 3] == d
                if s.sum() >= 4 and (m[s, 0] == DRAW).any():
                    self.figures.append(self._piece(pts[s], m[s], scale))
            for g in np.unique(m[m[:, 0] == MATH, 1]):
                s = m[:, 1] == g
                self.eq_real.append(_norm(pts[s]))
        by_writer = defaultdict(list)
        self.short, self.eq = [], []
        for e in equations:
            q = _norm(e["pts"])
            self.eq.append(q)
            if len(q) <= 7:
                self.short.append(q)
            if e["writer"]:
                by_writer[e["writer"]].append(q)
        self.sets = [v for v in by_writer.values() if len(v) >= 4]

    @staticmethod
    def _piece(pts, m, scale):
        q = pts / scale
        return (q - q.reshape(-1, 2).min(0)).astype(np.float32), m[:, :2].copy()


class Page:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng, self.pts, self.meta, self.gid, self.boxes = rng, [], [], 0, []

    def add(self, pts, xy, cls, group=None, block=-1, parent=-1) -> np.ndarray:
        if group is None:
            group = np.full(len(pts), self.new())
        q = (pts + np.asarray(xy, dtype=np.float32)).astype(np.float32)
        self.pts.append(q)
        self.meta.append(np.stack([np.broadcast_to(cls, len(q)), group, np.full(len(q), block), np.full(len(q), parent)], 1))
        f = q.reshape(-1, 2)
        box = np.r_[f.min(0), f.max(0)]
        self.boxes.append(box)
        return box

    def new(self) -> int:
        self.gid += 1
        return self.gid

    def remap(self, groups: np.ndarray) -> np.ndarray:
        ids = {g: self.new() for g in np.unique(groups).tolist()}
        return np.array([ids[g] for g in groups.tolist()])


def _wobble(rng, path: np.ndarray, amp: float) -> np.ndarray:
    q = resample(path).astype(np.float32)
    k = np.linspace(0, np.pi * rng.uniform(1, 3), N_POINTS)
    return q + amp * np.stack([np.sin(k + rng.uniform(0, 6)), np.cos(k + rng.uniform(0, 6))], 1).astype(np.float32)


def _box_ink(rng, b) -> np.ndarray:
    x0, y0, x1, y1 = b + np.array([-1, -1, 1, 1]) * rng.uniform(0.3, 1.0, 4)
    if rng.random() < 0.35:
        t = np.linspace(0, 2 * np.pi * rng.uniform(0.95, 1.08), 40)
        e = np.stack([(x0 + x1) / 2 + 0.6 * (x1 - x0) * np.cos(t), (y0 + y1) / 2 + 0.7 * (y1 - y0) * np.sin(t)], 1)
        return _wobble(rng, e, 0.12)[None]
    c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
    if rng.random() < 0.6:
        return _wobble(rng, c, 0.12)[None]
    return np.stack([_wobble(rng, c[i:i + 2], 0.12) for i in range(4)])


def _arrow_ink(rng, a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = np.hypot(*d) + 1e-6
    mid = (a + b) / 2 + np.array([-d[1], d[0]]) * rng.normal(0, 0.18)
    t = np.linspace(0, 1, 30)[:, None]
    shaft = _wobble(rng, (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b, 0.05)
    u = (b - mid) / (np.hypot(*(b - mid)) + 1e-6) * min(1.0, 0.3 * n)
    rot = lambda v, th: np.array([np.cos(th) * v[0] - np.sin(th) * v[1], np.sin(th) * v[0] + np.cos(th) * v[1]])  # noqa: E731
    w1, w2 = b - rot(u, 0.5), b - rot(u, -0.5)
    if rng.random() < 0.5:
        return np.stack([shaft, _wobble(rng, np.stack([w1, b, w2]), 0.03)])
    return np.stack([shaft, _wobble(rng, np.stack([b, w1]), 0.03), _wobble(rng, np.stack([b, w2]), 0.03)])


def _pick(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def _working(pg: Page, lib: Library, x: float, y: float) -> float:
    """2-6 stacked equations. Every line is its own group, however tight the spacing."""
    rng = pg.rng
    pool = _pick(rng, lib.sets) if rng.random() < 0.6 else (lib.eq if rng.random() < 0.8 else lib.eq_real)
    scale, gap, indent = rng.uniform(0.75, 1.3), rng.uniform(0.15, 1.6), rng.uniform(0, 2.5)
    last = None
    for i in range(int(rng.integers(2, 7))):
        q = _pick(rng, pool) * scale * rng.uniform(0.93, 1.07)
        last = pg.add(q, (x + (indent if i else 0) + rng.normal(0, 0.4), y), MATH)
        if rng.random() < 0.12:  # short worded reason beside the step
            words, m = _pick(rng, lib.prose)
            line = m[:, 1] == _pick(rng, np.unique(m[m[:, 0] == PROSE, 1]))
            w = words[line] - words[line].reshape(-1, 2).min(0)
            pg.add(w, (last[2] + rng.uniform(0.6, 3.0), y + rng.normal(0, 0.4)), PROSE)
        if rng.random() < 0.05:
            x0, y0, x1, y1 = last
            zz = np.stack([np.linspace(x0, x1, 9), np.where(np.arange(9) % 2, y0 + 0.2 * (y1 - y0), y1 - 0.2 * (y1 - y0))], 1)
            pg.add(_wobble(rng, zz if rng.random() < 0.5 else np.array([[x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]]), 0.1)[None], (0, 0), SCRATCH)
        y = last[3] + gap * rng.uniform(0.7, 1.3)
    if rng.random() < 0.3:
        pg.add(_box_ink(rng, last), (0, 0), BOX)
    if rng.random() < 0.25:  # side scratch
        q = _pick(rng, pool) * scale * rng.uniform(0.6, 0.9)
        side = pg.add(q, (last[2] + rng.uniform(1.5, 6), last[1] - rng.uniform(0, 5)), MATH)
        if rng.random() < 0.5:
            pg.add(_arrow_ink(rng, (last[2] + 0.4, (last[1] + last[3]) / 2), (side[0] - 0.3, (side[1] + side[3]) / 2)), (0, 0), LINK)
        y = max(y, side[3] + 0.5)
    return y


def _prose(pg: Page, lib: Library, x: float, y: float) -> float:
    """A real text block, often with an equation right after a line or tight underneath."""
    rng = pg.rng
    pts, m = _pick(rng, lib.prose)
    if len(np.unique(m[:, 1])) > 4 and rng.random() < 0.7:  # cut to a few lines
        keep = np.isin(m[:, 1], np.unique(m[:, 1])[:int(rng.integers(1, 5))])
        pts, m = pts[keep], m[keep]
    b = pg.add(pts, (x, y), m[:, 0], pg.remap(m[:, 1]), pg.new())
    end = b[3]
    if rng.random() < 0.6:
        q = _pick(rng, lib.eq if rng.random() < 0.75 else lib.eq_real) * rng.uniform(0.75, 1.2)
        if rng.random() < 0.5:
            tail = (pts + np.array([x, y], np.float32))[pts[:, :, 1].mean(1) > np.ptp(pts[:, :, 1]) - 2.0]
            right = tail[:, :, 0].max() if len(tail) else b[2]
            h = np.ptp(q[:, :, 1])
            e = pg.add(q, (right + rng.uniform(0.5, 2.5), b[3] - h * rng.uniform(0.6, 1.0)), MATH)
        else:
            e = pg.add(q, (x + rng.uniform(0, 5), b[3] + rng.uniform(0.15, 1.2)), MATH)
        end = max(end, e[3])
    return end


def _figure(pg: Page, lib: Library, x: float, y: float) -> float:
    """A real drawing with short maths labels around and inside it."""
    rng = pg.rng
    pts, m = _pick(rng, lib.figures)
    parent = pg.new()
    pts = pts * rng.uniform(0.8, 1.4)
    b = pg.add(pts, (x + 2, y + 1.5), m[:, 0], pg.remap(m[:, 1]), -1, parent)
    placed = [pg.pts[-1].reshape(-1, 2)]
    end = b[3]
    for _ in range(int(rng.integers(1, 6))):
        q = _pick(rng, lib.short) * rng.uniform(0.6, 1.1)
        size = q.reshape(-1, 2).max(0)
        for _ in range(12):
            anchor = _pick(rng, placed[0])
            xy = anchor + rng.normal(0, 1.6, 2) - size / 2
            lo, hi = xy - 0.15, xy + size + 0.15
            if not any(((c > lo) & (c < hi)).all(1).any() for c in placed):
                pos = q + xy.astype(np.float32)
                pg.add(q, xy, LABEL, None, -1, parent)
                placed.append(pos.reshape(-1, 2))
                end = max(end, hi[1])
                break
    return end


def make_page(lib: Library, rng: np.random.Generator, max_strokes: int = 700) -> dict:
    pg = Page(rng)
    target = int(rng.integers(60, max_strokes - 100))
    x = 0.0
    for _ in range(int(rng.choice([1, 1, 2, 3]))):
        y, top = rng.uniform(0, 4), len(pg.boxes)
        while y < 75 and sum(map(len, pg.pts)) < target:
            fn = (_working, _prose, _figure)[int(rng.choice(3, p=(0.45, 0.35, 0.20)))]
            y = fn(pg, lib, x + rng.uniform(0, 2), y) + rng.uniform(0.4, 4.0)
        if len(pg.boxes) == top:
            break
        x = max(b[2] for b in pg.boxes[top:]) + rng.uniform(0.8, 5)
    pts, meta = np.concatenate(pg.pts), np.concatenate(pg.meta).astype(np.int32)
    order = np.arange(len(pts), dtype=float)
    if rng.random() < 0.35:  # delayed back-edits: a few strokes are written later
        late = rng.random(len(pts)) < 0.02
        order[late] += rng.uniform(5, 200, late.sum())
    order = np.argsort(order, kind="stable")[:max_strokes]
    return {"doc": "synth", "writer": "", "pts": pts[order], "meta": meta[order]}
