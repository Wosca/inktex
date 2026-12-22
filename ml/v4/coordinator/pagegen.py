"""Generate student notebook pages from real pen strokes, with exact stroke classes, groups and relations.

Pages are made on the fly from (seed, index), so a training run never repeats a page and only the ink bank is shipped.
All lengths are in handwriting units (1.0 = typical stroke size), y grows downwards.

Shortcut control: the same writer's letters are used for prose AND maths on many pages, and most classes draw from
more than one source, so "which dataset is this stroke from" does not give away the class.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from v4.coordinator.ink_bank import Q
from v4.coordinator.pages import N_POINTS, resample
from v4.coordinator.schema import CLASS_ID, CLASSES

RELATIONS = ("next_step", "labels", "points_from", "points_to", "encloses", "underlines", "strikes", "side_scratch_of")
REL_ID = {r: i for i, r in enumerate(RELATIONS)}

NOTES = ("find the value of x", "since the force is constant", "so we get", "using the chain rule", "Question {n}", "Example {n}",
         "let u be the speed", "now substitute back in", "this gives", "therefore", "where a is the acceleration", "check the units",
         "Given that", "we know that", "hence show that", "by symmetry", "differentiate both sides", "integrate by parts",
         "remember to add C", "take the positive root", "from the diagram", "resolve vertically", "resolve horizontally",
         "conservation of energy", "at the lowest point", "the area under the graph", "solve for t", "not sure about this",
         "ask about this in class", "homework due Friday", "Chapter {n}", "Definition", "Theorem {n}", "Proof", "Note", "Answer",
         "the function is increasing", "as x tends to zero", "for all real values", "if and only if", "Case {n}", "similarly",
         "which is a contradiction", "the gradient at this point", "momentum before and after", "work done by friction")
REASONS = ("by parts", "sub in", "cancel", "expand", "factor", "chain rule", "(1)", "(2)", "(3)", "from (1)", "div by 2", "why?", "ok")
AXES = (("x", "y"), ("t", "v"), ("t", "x"), ("x", "f"), ("t", "s"), ("V", "I"), ("r", "F"))
WORDS = ("lens", "axis", "gate", "wire", "valve", "piston", "nucleus", "cell wall", "battery", "lamp", "mirror", "ray", "input", "output", "motor",
         "pump", "spring", "mass", "rope", "pulley", "wall", "ground", "surface", "height", "base", "tank", "water", "heat", "coil", "magnet",
         "north", "south", "core", "sensor", "fuse", "switch", "beam", "load", "hinge", "gear", "inlet", "filter", "copper", "Time", "Note")
CLOSED = ("circle", "square", "triangle", "hexagon", "octagon", "diamond")
OBJECTS = ("light_bulb", "ladder", "wheel", "house", "bridge", "hourglass", "envelope", "car", "cup", "bucket", "table", "star", "zigzag", "power_outlet")


class InkBank:
    def __init__(self, path: Path, held_out: bool = False) -> None:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        self.points, self.so = d["points"], np.r_[0, np.cumsum(d["stroke_lens"])]
        self.io = np.r_[0, np.cumsum(d["item_strokes"])]
        keep = np.flatnonzero(d["hold"] == held_out)
        kind, writer = d["kind"], d["writer"]
        self.by_kind = {k: keep[kind[keep] == k] for k in np.unique(kind)}
        f = self.by_kind["formula"]
        self.by_kind["formula"] = f[d["item_strokes"][f] >= 4]  # one- and two-stroke "equations" are label noise
        text = d["text"]

        def dec(i):
            try:
                return json.loads(text[i])
            except ValueError:  # long labels are truncated in the bank; they are never looked up by text
                return ""

        self.symbol = defaultdict(list)
        for i in self.by_kind["symbol"]:
            self.symbol[dec(i)].append(i)
        self.char: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i in self.by_kind["char"]:
            self.char[str(writer[i])][dec(i)].append(i)
        self.writers = sorted(self.char)
        self.prose = defaultdict(list)
        for i in self.by_kind["prose"]:
            self.prose[str(writer[i])].append(i)
        self.prose_writers = sorted(w for w in self.prose if len(self.prose[w]) >= 8)
        size = {}
        for i in np.concatenate([self.by_kind[k] for k in ("formula", "prose", "connector", "container", "mark", "strike", "drawing")]):
            size[i] = np.ptp(self.points[self.so[self.io[i]]:self.so[self.io[i + 1]]].astype(np.float32), axis=0) / Q
        self.size = size
        self.formula_w = np.array([size[i][0] for i in self.by_kind["formula"]])
        self.straight = [i for i in self.by_kind["shape:line"] if self._straight(i)]
        # Arrows whose own strokes we reuse must be one simple mark, not a whole flowchart edge set.
        self.boxes = [i for i in self.by_kind["container"] if self.io[i + 1] - self.io[i] == 1 and size[i].min() > 1.2]
        self.lines = [i for i in self.by_kind["mark"] if self.io[i + 1] - self.io[i] == 1 and size[i][0] > 4 * size[i][1]]

        self.arrows = [i for i in self.by_kind["connector"] if self._simple_arrow(i)]

    def _simple_arrow(self, i) -> bool:
        """One long shaft whose other strokes, if any, all sit at one end: safe to stretch between two points."""
        st = self.get(i)
        if len(st) > 4 or max(self.size[i]) < 1.0:
            return False
        shaft = max(st, key=lambda s: np.hypot(*np.diff(s, axis=0).T).sum() if len(s) > 1 else 0.0)
        chord = np.hypot(*(shaft[-1] - shaft[0]))
        if chord < 0.8 * np.hypot(*np.diff(shaft, axis=0).T).sum():
            return False
        rest = [s for s in st if s is not shaft]
        if not rest:
            return True
        near = [min(np.hypot(*(np.concatenate(rest).mean(0) - e)) for e in (shaft[0], shaft[-1]))]
        return near[0] < 0.4 * chord

    def _straight(self, i) -> bool:
        if self.io[i + 1] - self.io[i] != 1:
            return False
        p = self.get(i)[0]
        chord = np.hypot(*(p[-1] - p[0]))
        return chord > 0.93 * np.hypot(*np.diff(p, axis=0).T).sum() and chord > 0.5

    def get(self, i: int) -> list[np.ndarray]:
        a, b = self.io[i], self.io[i + 1]
        return [self.points[self.so[s]:self.so[s + 1]].astype(np.float64) / Q for s in range(a, b)]


def bounds(strokes) -> np.ndarray:
    a = np.concatenate(strokes)
    return np.r_[a.min(0), a.max(0)]


def shift(strokes, dx=0.0, dy=0.0):
    return [s + [dx, dy] for s in strokes]


def scaled(strokes, k):
    return [s * k for s in strokes]


def fit(strokes, box):
    """Stretch strokes so their bounding box becomes `box`."""
    b = bounds(strokes)
    k = (np.asarray(box[2:]) - box[:2]) / np.maximum(b[2:] - b[:2], 1e-3)
    return [(s - b[:2]) * k + box[:2] for s in strokes]


class PageGen:
    def __init__(self, bank: InkBank, rng: np.random.Generator, diagrams: list[dict] | None = None) -> None:
        """`diagrams`: pages with annotated relations (DiDi), used as figures."""
        self.b, self.r, self.diagrams = bank, rng, diagrams
        self.strokes, self.meta, self.key, self.rel = [], [], [], []
        self.box: dict[int, np.ndarray] = {}
        self.next_id, self.clock = 0, 0.0
        r = rng
        self.uji = str(r.choice(bank.writers))
        self.prose_writer = str(r.choice(bank.prose_writers)) if r.random() < 0.5 else None
        self.p_own_math = r.choice([0.0, 0.15, 0.5, 1.0], p=[0.35, 0.3, 0.2, 0.15])  # share of equations in the prose writer's hand
        self.math_k = float(np.exp(r.normal(0.0, 0.12)))
        self.text_k = float(np.exp(r.normal(-0.05, 0.15)))
        self.slope = r.normal(0, 0.012)
        self.gap = float(np.exp(r.normal(-0.3, 0.55)))  # vertical space between lines
        self.cursive = r.random() < 0.45
        self.shear = r.normal(0, 0.1)
        self.letter_gap = r.uniform(0.08, 0.28)
        self.picked: int | None = None  # bank item behind the formula about to be placed
        self.item: dict[int, int] = {}

    # ---- bookkeeping
    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    def put(self, strokes, cls, *, block=-1, parent=-1, group=None, late=False) -> int:
        g = self.new_id() if group is None else group
        if cls in ("math", "math_label"):
            if self.picked is not None:
                self.item[g] = self.picked
            self.picked = None
        for s in strokes:
            self.clock += 1
            self.strokes.append(s)
            self.meta.append((CLASS_ID[cls], g, block, parent))
            self.key.append(self.clock + (self.r.uniform(5, 150) if late else 0.0))
        if late:  # one offset for the whole group keeps its strokes together
            n = len(strokes)
            self.key[-n:] = [self.key[-n] + i * 1e-3 for i in range(n)]
        b = bounds(strokes)
        old = self.box.get(g)
        self.box[g] = b if old is None else np.r_[np.minimum(old[:2], b[:2]), np.maximum(old[2:], b[2:])]
        return g

    def meta_class(self, g) -> int:
        return next(m[0] for m in self.meta if m[1] == g)

    def relate(self, kind, a, b) -> None:
        self.rel.append((a, b, REL_ID[kind]))

    def pick(self, items):
        return self.b.get(int(items[self.r.integers(len(items))]))

    # ---- strokes
    def line(self, a, b, bow=0.0) -> np.ndarray:
        """A human straight stroke moved onto the segment a-b."""
        p = self.pick(self.b.straight)[0]
        if self.r.random() < 0.5:
            p = p * [1, -1]
        z = p[:, 0] + 1j * p[:, 1]
        z = (z - z[0]) / (z[-1] - z[0])
        z = z.real + 1j * (z.imag + bow * 4 * z.real * (1 - z.real))
        a, b = np.asarray(a, float), np.asarray(b, float)
        z = z * complex(*(b - a)) + complex(*a)
        return np.stack([z.real, z.imag], 1)

    def wobble(self, p, amount=0.02) -> np.ndarray:
        """Slow hand drift for curves drawn from a formula."""
        n = len(p)
        size = np.ptp(p, axis=0).max()
        knots = max(4, n // 10)
        t = np.linspace(0, 1, n)
        d = np.stack([np.interp(t, np.linspace(0, 1, knots), self.r.normal(0, amount * size, knots)) for _ in range(2)], 1)
        k = np.ones(5) / 5
        d = np.stack([np.convolve(np.pad(d[:, i], 2, mode="edge"), k, "valid") for i in range(2)], 1)
        return p + d

    def shape(self, name, box):
        return fit(self.pick(self.b.by_kind[f"shape:{name}"]), box)

    def outline(self, name, box):
        """Box of a diagram. QuickDraw's "diamond" is a gemstone and some of its circles are doodles, so those are checked or drawn from lines."""
        r = self.r
        if name == "circle":
            for _ in range(6):
                st = self.pick(self.b.by_kind["shape:circle"])
                p = st[0]
                size = np.ptp(p, axis=0)
                if len(st) == 1 and size.min() > 0.6 * size.max() and np.hypot(*(p[0] - p[-1])) < 0.35 * size.max():
                    return fit(st, box)
            t = r.uniform(0, 6.28) + np.linspace(0, 6.28 + r.uniform(-0.2, 0.4), 50)
            return fit([self.wobble(np.stack([np.cos(t), np.sin(t)], 1), 0.02)], box)
        if name != "diamond":
            return self.shape(name, box)
        x0, y0, x1, y1 = box
        slip = (np.array([x1 - x0, y1 - y0]) * 0.03 + 0.05)
        c = np.array([((x0 + x1) / 2, y0), (x1, (y0 + y1) / 2), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2)])
        c = np.roll(c, -int(r.integers(4)), 0)[::int(r.choice([-1, 1]))]
        legs = [self.line(c[i] + r.normal(0, slip), c[(i + 1) % 4] + r.normal(0, slip)) for i in range(4)]
        k = int(r.choice([1, 2, 4], p=[0.55, 0.25, 0.2]))  # pen lifts
        return [np.concatenate(legs[i:i + 4 // k]) for i in range(0, 4, 4 // k)]

    def arrow(self, a, b, bow=0.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.r.random() < 0.3 and self.b.arrows:
            return self.real_arrow(a, b)
        return self.tipped([self.line(a, b, bow)])

    def tipped(self, shafts):
        """Adds an arrowhead at the end of the last stroke."""
        shaft = shafts[-1]
        b = shaft[-1]
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(shaft, axis=0).T))]
        d = b - shaft[min(np.searchsorted(run, run[-1] - max(0.2 * run[-1], 0.3)), len(shaft) - 2)]
        d = d / max(np.hypot(*d), 1e-6)
        h = np.clip(0.18 * run[-1], 0.45, 1.3) * self.r.uniform(0.8, 1.3)
        tips = []
        for s in (1, -1):
            t = s * self.r.uniform(0.4, 0.75)
            tips.append(b - h * np.array([d[0] * np.cos(t) - d[1] * np.sin(t), d[0] * np.sin(t) + d[1] * np.cos(t)]))
        u = self.r.random()
        if u < 0.12:  # closed head, sometimes filled in
            tri = np.concatenate([self.line(tips[0], b), self.line(b, tips[1]), self.line(tips[1], tips[0])])
            fill = [self.line(tips[0] + (b - tips[0]) * t, tips[1] + (b - tips[1]) * t) for t in (0.25, 0.5, 0.75)] if self.r.random() < 0.5 else []
            return [*shafts, np.concatenate([tri, *fill])]
        if u < 0.45:
            return [*shafts, np.concatenate([self.line(tips[0], b), self.line(b, tips[1])])]
        if u < 0.75:
            return [*shafts, self.line(b, tips[0]), self.line(b, tips[1])]
        return [*shafts[:-1], np.concatenate([shaft, self.line(b, tips[0]), self.line(tips[0], b), self.line(b, tips[1])])]

    def elbow(self, *points):
        """Right-angle arrow through the given corners, usually one stroke."""
        legs = [self.line(p, q) for p, q in zip(points, points[1:]) if np.hypot(*(np.asarray(q, float) - p)) > 0.3]
        if self.r.random() < 0.8:
            legs = [np.concatenate(legs)]
        if self.r.random() < 0.05:  # some people draw it from the head backwards
            legs = [s[::-1] for s in legs[::-1]]
            head = self.tipped([legs[0][::-1]])
            return legs + head[1:] if len(head) > 1 else self.tipped([s[::-1] for s in legs[::-1]])
        return self.tipped(legs)

    def loop(self, c, rad, angle):
        """Arrow leaving a circle and coming back to it, centred on `angle`. Returns strokes and the loop's outermost point."""
        r = self.r
        half, reach = r.uniform(0.25, 0.6), rad * r.uniform(0.9, 1.9)
        a, b = angle + half * np.array([-1, 1]) * r.choice([-1, 1])
        u = np.array([np.cos(angle), np.sin(angle)])
        p, q = c + rad * r.uniform(0.95, 1.15) * np.array([np.cos(a), np.sin(a)]), c + rad * r.uniform(0.98, 1.2) * np.array([np.cos(b), np.sin(b)])
        side = (q - p) * r.uniform(0.3, 1.1)
        t = np.linspace(0, 1, 40)[:, None]
        k1, k2 = p + u * reach * 1.33 - side, q + u * reach * 1.33 + side
        path = (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * k1 + 3 * t * t * (1 - t) * k2 + t ** 3 * q
        return self.tipped([self.wobble(path, 0.012)]), c + u * (rad + reach)

    def real_arrow(self, a, b):
        """An arrow by an IAMonDo training writer, moved onto a-b with its head at b. A plain line gets a head, or its direction would be made up."""
        st = self.pick(self.b.arrows)
        k = int(np.argmax([np.ptp(s, axis=0).max() for s in st]))
        z = [s[:, 0] + 1j * s[:, 1] for s in st]
        p, q = z[k][0], z[k][-1]
        rest = [s for i, s in enumerate(z) if i != k]
        if rest and abs(np.concatenate(rest).mean() - p) < abs(np.concatenate(rest).mean() - q):
            p, q = q, p
        turn = complex(*(b - a)) / (q - p)
        # Keep the head near its own size when the shaft is stretched a lot.
        head = turn / abs(turn) * np.clip(abs(turn), 0.6, 1.4)
        out = [(s - p) * turn + complex(*a) if i == k else (s - q) * head + complex(*b) for i, s in enumerate(z)]
        out = [np.stack([s.real, s.imag], 1) for s in out]
        return out if rest else self.tipped(out)

    # ---- writing
    def word(self, text, x=0.0):
        """Letters by this page's writer, baseline at y=0. Returns strokes and the pen x after the last letter."""
        out = []
        table = self.b.char[self.uji]
        for c in text:
            if c == " ":
                x += self.r.uniform(0.55, 1.0)
                self.last_lower = False
                continue
            if c in "+=":
                w = self.r.uniform(0.7, 1.0)
                y = -0.5 + self.r.normal(0, 0.05)
                if c == "=":
                    st = [self.line((x, y - 0.17), (x + w, y - 0.17)), self.line((x, y + 0.17), (x + w, y + 0.17))]
                else:
                    st = [self.line((x, y), (x + w, y)), self.line((x + w / 2, y - w / 2), (x + w / 2, y + w / 2))]
                out += st
                x += w + self.r.uniform(0.15, 0.4)
                continue
            if c not in table:
                continue
            st = shift(self.pick(table[c]), x + self.r.normal(0, 0.02), self.r.normal(0, 0.04))
            # Cursive: join one-stroke letters whose ends are already close, so no line is dragged through the word.
            simple = c.islower() and len(st) == 1
            if self.cursive and simple and self.last_lower and np.hypot(*(st[0][0] - out[-1][-1])) < 0.9 and self.r.random() < 0.85:
                out[-1] = np.concatenate([out[-1], st[0]])
            else:
                out += st
            self.last_lower = simple
            x = bounds(st)[2] + self.letter_gap * self.r.uniform(0.6, 1.4)
        return out, x

    last_lower = False

    def text(self, s):
        self.last_lower = False
        st, _ = self.word(s)
        return scaled([p @ np.array([[1, 0], [-self.shear, 1]]) for p in st], self.text_k)

    def own_math(self):
        """A simple expression in the page writer's own letters: same pen, same shapes as their prose."""
        r = self.r
        v = str(r.choice(list("xytvabnFmk")))

        def term():
            c = str(r.integers(2, 99)) if r.random() < 0.6 else ""
            return c + (str(r.choice(list("xytvabnFmk"))) if r.random() < 0.5 else v)

        self.last_lower, keep, self.cursive = False, self.cursive, False
        out, x = [], 0.0
        for side in range(int(r.integers(1, 3)) + (r.random() < 0.8)):
            if side:
                st, x = self.word("=", x + 0.2)
                out += st
            for k in range(int(r.integers(1, 4))):
                if k:
                    st, x = self.word(str(r.choice(["+", "-"])), x + 0.15)
                    out += st
                if r.random() < 0.28:  # stacked fraction
                    top, tw = self.word(term())
                    bot, bw = self.word(term() if r.random() < 0.6 else str(r.integers(2, 20)))
                    if not top or not bot:
                        continue
                    w = max(tw, bw) + 0.3
                    tb, bb = bounds(top), bounds(bot)
                    out += shift(top, x + (w - tw) / 2, -0.75 - tb[3])
                    out.append(self.line((x, -0.5), (x + w, -0.5 + r.normal(0, 0.06))))
                    out += shift(bot, x + (w - bw) / 2, -0.25 - bb[1])
                    x += w + 0.2
                else:
                    st, x = self.word(term(), x)
                    out += st
                    if r.random() < 0.3:
                        st, w = self.word(str(r.integers(2, 5)))
                        if st:
                            out += shift(scaled(st, 0.6), x, -0.85)
                            x += 0.6 * w + 0.1
        self.cursive = keep
        return out

    def formula(self, max_w, min_w=0.0):
        """Vertically centred on y=0, left edge at x=0."""
        r = self.r
        self.picked = None
        if r.random() < self.p_own_math:
            st = self.own_math()
            if st and np.ptp(np.concatenate(st)[:, 0]) < 1.1 * max_w:
                b = bounds(st)
                return shift(scaled(st, self.math_k), -b[0] * self.math_k, -(b[1] + b[3]) / 2 * self.math_k)
        w = self.b.formula_w * self.math_k
        ok = np.flatnonzero((w < max_w) & (w >= min_w))
        items = self.b.by_kind["formula"]
        self.picked = int(items[r.choice(ok)] if len(ok) else items[np.argmin(w)])
        st = scaled(self.b.get(self.picked), self.math_k)
        return shift(st, -bounds(st)[0])

    def symbol(self, *names):
        """A short maths label, centred on 0."""
        r = self.r
        self.picked = None
        names = [n for n in names if n]
        name = str(r.choice(names)) if names else ""
        own = self.p_own_math > 0 and name.isascii() and name.isalnum() and r.random() < 0.6
        if own:
            st = self.text(name)
        elif name and self.b.symbol.get(name):
            st = self.pick(self.b.symbol[name])
        else:
            st = self.pick(self.b.by_kind["symbol"])
        st = st or self.pick(self.b.by_kind["symbol"])
        b = bounds(st)
        return shift(scaled(st, r.uniform(0.7, 1.05)), -(b[0] + b[2]) / 2 * 0.85, -(b[1] + b[3]) / 2 * 0.85)

    def prose_line(self, max_w):
        """Left edge at x=0, roughly centred on y=0."""
        r = self.r
        if self.prose_writer and r.random() < 0.8:
            pool = [i for i in self.b.prose[self.prose_writer] if self.b.size[i][0] * self.text_k < max_w]
            if pool:
                st = scaled(self.pick(pool), self.text_k)
                return shift(st, -bounds(st)[0])
        s = str(r.choice(NOTES)).replace("{n}", str(r.integers(1, 20)))
        while r.random() < 0.45 and len(s) < 60:
            s += " " + str(r.choice(NOTES)).replace("{n}", str(r.integers(1, 20))).lower()
        st = self.text(s)
        while np.ptp(np.concatenate(st)[:, 0]) > max_w and " " in s:
            s = s.rsplit(" ", 1)[0]
            st = self.text(s)
        b = bounds(st)
        return shift(st, -b[0], 0.45)

    # ---- blocks: each takes a top-left corner and a width, returns the bottom edge
    def tilt(self, strokes, x):
        a = self.slope + self.r.normal(0, 0.008)
        return [np.stack([s[:, 0], s[:, 1] + a * (s[:, 0] - x)], 1) for s in strokes]

    def drop(self, strokes, x, y):
        """Move a line so its top sits at y."""
        st = self.tilt(shift(strokes, x), x)
        return shift(st, 0, y - bounds(st)[1])

    def line_gap(self) -> float:
        g = self.gap * float(np.exp(self.r.normal(0, 0.35)))
        return g if self.r.random() > 0.06 else -min(0.25, g * 0.3)  # now and then two lines just touch

    def paragraph(self, x, y, w, n=None):
        block = self.new_id()
        for _ in range(n or int(self.r.integers(1, 4))):
            if self.r.random() < 0.25 and w > 16:  # text, inline equation, more text on one baseline
                a = self.prose_line(w * 0.45)
                xa = bounds(a)[2] + self.r.uniform(0.6, 1.4)
                f = shift(self.formula(min(9.0, w * 0.35)), xa)
                parts = a + f
                xb = bounds(f)[2] + self.r.uniform(0.6, 1.4)
                tail = shift(self.prose_line(w - xb), xb) if w - xb > 6 and self.r.random() < 0.6 else []
                st = self.drop(parts + tail, x, y)
                self.put(st[:len(a)], "prose", block=block)
                self.put(st[len(a):len(parts)], "math", block=block)
                if tail:
                    self.put(st[len(parts):], "prose", block=block)  # own segment: ink either side of an equation has no direct link
            else:
                st = self.drop(self.prose_line(w), x, y)
                g = self.put(st, "prose", block=block)
                if self.r.random() < 0.08:
                    self.underline(g)
                if self.r.random() < 0.10:
                    self.strike_word(st, g)
            y = bounds(st)[3] + self.line_gap()
        return y

    def derivation(self, x, y, w, n=None, small=1.0):
        r = self.r
        block, prev, ids = self.new_id(), None, []
        keep, self.math_k = self.math_k, self.math_k * small
        indent = r.uniform(0, 0.25) * w if r.random() < 0.6 else 0.0
        numbered = r.random() < 0.15
        typical = r.uniform(0.3, 1.0) * w
        for k in range(n or int(r.integers(2, 8))):
            x0 = x + (indent * r.uniform(0.8, 1.2) if k else 0.0) + abs(r.normal(0, 0.3))
            if numbered:
                st = self.drop(self.text(f"{'abcdefgh'[k]})"), x0, y + 0.3)
                if st:
                    self.put(st, "prose", block=block)
                    x0 = bounds(st)[2] + r.uniform(0.8, 1.8)
            room = max(4.0, min(typical * r.uniform(0.7, 1.3), x + w - x0))
            st = self.drop(self.formula(room, 0.0 if r.random() < 0.25 else 0.55 * room), x0, y)
            g = self.put(st, "math", block=block, late=r.random() < 0.05)
            ids.append(g)
            bottom, right = bounds(st)[3], bounds(st)[2]
            if prev is not None:
                self.relate("next_step", prev, g)
            prev = g
            if r.random() < 0.10 and x + w - right > 7:  # a second equation or a reason on the same row
                dx = right + r.uniform(1.8, 5)
                if r.random() < 0.5:
                    s2 = self.drop(self.formula(x + w - dx), dx, y)
                    g2 = self.put(s2, "math", block=block)
                    self.relate("next_step", g, g2)
                    prev = g2
                else:
                    s2 = self.drop(self.text(str(r.choice(REASONS))), dx, (y + bottom) / 2 - 0.5)
                    self.put(s2, "prose", block=block)
                bottom = max(bottom, bounds(s2)[3])
            if r.random() < 0.04:
                self.strike(g)
            y = bottom + self.line_gap()
        self.math_k = keep
        u = r.random()
        if u < 0.22:
            y = max(y, self.enclose(prev) + 0.2)
        elif u < 0.34:
            self.underline(prev, double=r.random() < 0.4)
            y += 0.6
        return y, ids

    # ---- annotations
    def enclose(self, g) -> float:
        b = self.box[g] + np.array([-1, -1, 1, 1]) * self.r.uniform(0.15, 0.9)
        if self.r.random() < 0.5 and self.b.boxes:
            st = fit(self.pick(self.b.boxes), b)
        else:
            st = self.shape("square" if self.r.random() < 0.7 else "circle", b)
        c = self.put(st, "container", late=self.r.random() < 0.4)
        self.relate("encloses", c, g)
        return b[3]

    def underline(self, g, double=False) -> None:
        b = self.box[g]
        y = b[3] + self.r.uniform(0.0, 0.4)
        for k in range(1 + double):
            a, c = (b[0] - self.r.uniform(-0.3, 0.6), y + 0.35 * k), (b[2] + self.r.uniform(-0.3, 0.6), y + 0.35 * k + self.r.normal(0, 0.15))
            st = fit(self.pick(self.b.lines), (*a, c[0], a[1] + self.r.uniform(0.05, 0.4))) if self.b.lines and self.r.random() < 0.5 else [self.line(a, c)]
            m = self.put(st, "mark", group=None)
            self.relate("underlines", m, g)

    def strike(self, g) -> None:
        b = self.box[g]
        u = self.r.random()
        if u < 0.4:
            y = (b[1] + b[3]) / 2
            st = [self.line((b[0] - 0.3, y + self.r.normal(0, 0.3)), (b[2] + 0.3, y + self.r.normal(0, 0.3)))]
        elif u < 0.65:
            st = [self.line(b[:2], b[2:]), self.line((b[0], b[3]), (b[2], b[1]))]
        else:
            st = self.shape("zigzag" if u < 0.85 else "squiggle", b)
        s = self.put(st, "scratch")
        self.relate("strikes", s, g)

    def strike_word(self, strokes, g) -> None:
        """Cross out one word of a line, or scribble over a letter."""
        r = self.r
        ends = [np.r_[s[:, 0].min(), s[:, 0].max()] for s in strokes]
        words = [[0]]
        for i in range(1, len(strokes)):  # split at gaps wider than a letter space
            (words.append([i]) if ends[i][0] - max(ends[j][1] for j in words[-1]) > 0.45 * self.text_k else words[-1].append(i))
        b = bounds([strokes[i] for i in words[r.integers(len(words))]])
        w, h = b[2] - b[0], max(b[3] - b[1], 0.6)
        if w < 0.3 or w > 12:
            return
        y = (b[1] + b[3]) / 2 + r.normal(0, 0.12) * h
        u = r.random()
        if u < 0.42:
            st = [self.line((b[0] - r.uniform(0, 0.4), y), (b[2] + r.uniform(0, 0.4), y + r.normal(0, 0.12)))]
            if r.random() < 0.3:
                st.append(self.line((b[0], y + 0.3), (b[2], y + 0.3 + r.normal(0, 0.1))))
        elif u < 0.68:
            st = self.shape("zigzag" if r.random() < 0.6 else "squiggle", (b[0], y - 0.35 * h, b[2], y + 0.35 * h))
        else:  # blob over one letter
            x, s = r.uniform(b[0], b[2]), r.uniform(0.3, 0.65)
            st = [np.concatenate(self.shape("squiggle" if r.random() < 0.6 else "zigzag", (x - s, y - s, x + s, y + s)) +
                                 self.shape("zigzag", (x - s, y - s, x + s, y + s)))]
        self.relate("strikes", self.put(st, "scratch", late=r.random() < 0.2), g)

    def link(self, a, b, bow=0.0, parent=-1, round_nodes=False) -> int | None:
        """Arrow from the edge of one group to the edge of another. Real ones stop short, touch, or run a little inside."""
        A, B = self.box[a], self.box[b]
        ca, cb = (A[:2] + A[2:]) / 2, (B[:2] + B[2:]) / 2
        gap = self.r.uniform(-0.1, 0.5)

        def edge(box, c, to):
            d = to - c
            half = (box[2:] - box[:2]) / 2 + gap + self.r.normal(0, 0.08)
            return c + d / max(np.hypot(*(d / half)) if round_nodes else np.abs(d / half).max(), 1e-6)

        side = np.array([-(cb - ca)[1], (cb - ca)[0]]) * bow * 1.2  # a curved arrow leaves and arrives off the centre line
        p, q = edge(A, ca, cb + side), edge(B, cb, ca + side)
        if np.hypot(*(q - p)) < 1.0:
            return None
        c = self.put(self.arrow(p, q, bow + self.r.normal(0, 0.05 if round_nodes else 0.15)), "connector", parent=parent)
        self.relate("points_from", c, a)
        self.relate("points_to", c, b)
        return c

    # ---- figures
    def label(self, at, parent, target, *names, clear=True):
        st = shift(self.symbol(*names), *(np.asarray(at) + self.r.normal(0, 0.12, 2)))
        g = self.put(st, "math_label", parent=parent, late=self.r.random() < 0.3)
        self.relate("labels", g, target)
        return g

    def figure(self, x, y, w, h):
        kinds = {"axes": 0.16, "polygon": 0.11, "circle": 0.06, "forces": 0.10, "numberline": 0.03, "graph": 0.11, "object": 0.03, "real": 0.14,
                 "flow": 0.11, "schematic": 0.10, "traced": 0.12 if self.diagrams else 0.0}
        p = np.array(list(kinds.values()))
        kind = self.r.choice(list(kinds), p=p / p.sum())
        d = self.new_id()
        n0 = self.next_id
        getattr(self, f"fig_{kind}")(np.array([x, y, x + w, y + h], float), d)
        drawn = [g for g in range(n0 + 1, self.next_id + 1) if g in self.box and self.meta_class(g) == CLASS_ID["drawing"]]
        if drawn and self.r.random() < 0.05:
            self.strike(drawn[0])
        if drawn and self.r.random() < 0.15:  # a second, separate drawing close by
            right = max(self.box[g][2] for g in range(n0 + 1, self.next_id + 1) if g in self.box) + self.r.uniform(0.8, 4)
            s = self.r.uniform(4, 9)
            self.fig_object(np.array([right, y + h / 2 - s / 2, right + s, y + h / 2 + s / 2]), self.new_id())
        return d

    def fig_axes(self, b, d):
        r = self.r
        w, h = b[2:] - b[:2]
        ox = b[0] + w * (r.uniform(0.02, 0.12) if r.random() < 0.55 else r.uniform(0.35, 0.6))
        oy = b[3] - h * (r.uniform(0.05, 0.15) if r.random() < 0.55 else r.uniform(0.35, 0.55))
        mk = (lambda p, q: self.arrow(p, q)) if r.random() < 0.6 else (lambda p, q: [self.line(p, q)])
        g = self.put(mk((ox, b[3]), (ox, b[1])) + mk((b[0], oy), (b[2], oy)), "drawing", parent=d)
        t = np.linspace(0, 1, 60)
        for _ in range(int(r.choice([1, 1, 2]))):
            X = b[0] + w * np.linspace(r.uniform(0.02, 0.2), r.uniform(0.75, 0.95), 60)
            f = r.integers(6)
            if f == 0:
                Y = (2 * t - 1) ** 2
            elif f == 1:
                Y = np.sin(2 * np.pi * t * r.uniform(0.6, 2.5) + r.uniform(0, 6)) / 2 + 0.5
            elif f == 2:
                Y = np.exp(-r.uniform(2, 4) * t)
            elif f == 3:
                Y = t * r.uniform(0.6, 1)
            elif f == 4:
                Y = np.clip((2 * t - 1) ** 3 * 0.9 - 0.5 * (2 * t - 1), -0.5, 0.5) + 0.5
            else:
                Y = np.sqrt(t)
            if r.random() < 0.5:
                Y = 1 - Y
            c = np.stack([X, b[3] - h * (0.08 + 0.8 * Y)], 1)
            self.put([self.line(c[0], c[-1])] if f == 3 else [self.wobble(c, 0.008)], "drawing", parent=d, group=g)
            if r.random() < 0.55:  # equation written beside the curve
                st = self.formula(min(14, w * 0.7))
                if len(st) <= 16:
                    e = c[-1] if r.random() < 0.6 else c[30]
                    st = shift(st, e[0] + 0.6, e[1] - r.uniform(0.3, 1.6))
                    self.relate("labels", self.put(st, "math_label", parent=d), g)
        ax = AXES[r.integers(len(AXES))]
        if r.random() < 0.9:
            self.label((b[2] + 0.9, oy + r.uniform(-0.2, 1.0)), d, g, ax[0])
            self.label((ox + r.choice([-1, 1]) * r.uniform(0.8, 1.2), b[1] - 0.2), d, g, ax[1])
        if r.random() < 0.4:
            ticks = []
            for k in range(1, int(r.integers(2, 6))):
                tx = ox + (b[2] - ox) * k / 6
                ticks.append(self.line((tx, oy - 0.3), (tx, oy + 0.3)))
                if r.random() < 0.7:
                    self.label((tx, oy + 1.1), d, g, str(k), str(k * 5))
            if ticks:
                self.put(ticks, "drawing", parent=d, group=g)
        if r.random() < 0.3:
            self.label((ox - 0.7, oy + 0.8), d, g, "0")

    def fig_polygon(self, b, d):
        r = self.r
        n = int(r.choice([3, 3, 3, 4]))
        c, half = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) / 2 * 0.85
        a = np.sort(r.uniform(0, 2 * np.pi) + np.arange(n) * 2 * np.pi / n + r.uniform(-0.35, 0.35, n))
        V = c + np.stack([np.cos(a), np.sin(a)], 1) * half
        if n == 3 and r.random() < 0.4:
            V = np.array([[b[0], b[3]], [b[2], b[3]], [b[2] if r.random() < 0.5 else b[0], b[1]]]) * 1.0
        sides = [self.line(V[i], V[(i + 1) % n]) for i in range(n)]
        g = self.put(sides if r.random() < 0.6 else [np.concatenate(sides)], "drawing", parent=d)
        extra = []
        mid = V.mean(0)
        if n == 3 and r.random() < 0.35:
            extra.append(self.line(V[0], (V[1] + V[2]) / 2))
        for i in range(n):
            u, v = V[i - 1] - V[i], V[(i + 1) % n] - V[i]
            size = min(np.hypot(*u), np.hypot(*v))
            u, v = u / np.hypot(*u), v / np.hypot(*v)
            if r.random() < 0.45 and size > 4:
                rad = min(1.8, size * 0.25)
                if abs(u @ v) < 0.12:
                    extra.append(np.array([V[i] + u * rad * 0.6, V[i] + (u + v) * rad * 0.6, V[i] + v * rad * 0.6]))
                else:
                    t = np.linspace(0, 1, 14)[:, None]
                    q = u * (1 - t) + v * t
                    extra.append(self.wobble(V[i] + rad * q / np.hypot(*q.T)[:, None], 0.03))
                if r.random() < 0.8:
                    self.label(V[i] + (u + v) / max(np.hypot(*(u + v)), 0.3) * (rad + 1.1), d, g, "\\theta", "\\alpha", "\\beta", "30", "60", "x", "\\phi")
            if r.random() < 0.6:
                self.label(V[i] + (V[i] - mid) / np.hypot(*(V[i] - mid)) * 1.1, d, g, "ABCDPQ"[i])
            if r.random() < 0.6:
                m = (V[i] + V[(i + 1) % n]) / 2
                self.label(m + (m - mid) / max(np.hypot(*(m - mid)), 0.3) * 1.2, d, g, "a", "b", "c", "5", "12", "h", "x", "4", "3", "2x")
        if extra:
            self.put(extra, "drawing", parent=d, group=g)

    def fig_circle(self, b, d):
        r = self.r
        c, rad = (b[:2] + b[2:]) / 2, min(b[2:] - b[:2]) / 2
        g = self.put(self.shape("circle", np.r_[c - rad, c + rad]), "drawing", parent=d)
        for _ in range(int(r.integers(1, 4))):
            a = r.uniform(0, 2 * np.pi)
            e = c + rad * np.array([np.cos(a), np.sin(a)])
            s = c if r.random() < 0.7 else c - rad * np.array([np.cos(a + r.normal(0, 0.8)), np.sin(a)])
            self.put([self.line(s, e)], "drawing", parent=d, group=g)
            if r.random() < 0.8:
                n = np.array([-np.sin(a), np.cos(a)])
                self.label((s + e) / 2 + n * 0.9, d, g, "r", "R", "d", "5", "a")
            if r.random() < 0.4:
                self.label(e + (e - c) / rad * 1.0, d, g, "A", "B", "P", "Q")
        if r.random() < 0.6:
            self.label(c + [-0.7, 0.8], d, g, "O", "C")

    def fig_forces(self, b, d):
        r = self.r
        w, h = b[2:] - b[:2]
        c = (b[:2] + b[2:]) / 2
        strokes, dirs = [], [(0, 1), (0, -1), (1, 0), (-1, 0)]
        s = min(w, h) * r.uniform(0.12, 0.2)
        if r.random() < 0.4:  # block on a slope
            th = r.uniform(0.3, 0.7)
            L = np.array([b[0], b[3]])
            top = np.array([b[2], b[3] - min(h * 0.8, w * np.tan(th))])
            strokes = [self.line(L, (b[2], b[3])), self.line(L, top), self.line(top, (b[2], b[3]))]
            u = (top - L) / np.hypot(*(top - L))
            n = np.array([u[1], -u[0]])
            q = L + (top - L) * 0.55
            k = [q - u * s, q + u * s, q + u * s + n * 2 * s, q - u * s + n * 2 * s]
            strokes += [self.line(k[1], k[2]), self.line(k[2], k[3]), self.line(k[3], k[0])]
            c, dirs = q + n * s, [(0, 1), tuple(n), tuple(u), tuple(-u)]
        else:
            strokes = self.shape(str(r.choice(["square", "circle"])), np.r_[c - s, c + s])
            if r.random() < 0.6:
                strokes.append(self.line((b[0], c[1] + s), (b[2], c[1] + s)))
        g = self.put(strokes, "drawing", parent=d)
        for k in r.permutation(len(dirs))[:int(r.integers(2, 5))]:
            v = np.array(dirs[k], float)
            p, e = c + v * s * r.uniform(0, 1.1), c + v * min(w, h) * r.uniform(0.4, 0.6)
            a = self.put(self.arrow(p, e), "connector", parent=d)
            self.relate("points_from", a, g)
            if r.random() < 0.9:
                self.label(e + v * 0.9 + np.array([-v[1], v[0]]) * r.choice([-1, 0, 1]) * 0.7, d, a,
                           *(("mg", "W") if v[1] > 0.9 else ("N", "R", "T") if v[1] < -0.5 else ("F", "f", "T", "P")))

    def fig_numberline(self, b, d):
        y = (b[1] + b[3]) / 2
        n = int(self.r.integers(3, 10))
        st = self.arrow((b[0], y), (b[2], y))
        xs = np.linspace(b[0] + 1, b[2] - 1.5, n)
        g = self.put(st + [self.line((x, y - 0.4), (x, y + 0.4)) for x in xs], "drawing", parent=d)
        for k, x in enumerate(xs):
            if self.r.random() < 0.8:
                self.label((x, y + 1.3), d, g, str(k), "a", "b")

    def nodes(self, b, n):
        c, half = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) / 2 * 0.8
        a = self.r.uniform(0, 6.28) + np.arange(n) * 2 * np.pi / n + self.r.normal(0, 0.15, n)
        return c + np.stack([np.cos(a), np.sin(a)], 1) * half

    def fig_graph(self, b, d):
        """Graph or automaton: loops, double circles for final states, arrows both ways, an entry arrow."""
        r = self.r
        V = self.nodes(b, int(r.integers(2, 7)))
        auto = r.random() < 0.6  # automaton style: q0, q1, ... and letters on every arrow
        size = r.uniform(1.0, 1.9)
        room = min(np.hypot(*(V[i] - V[j])) for i in range(len(V)) for j in range(i)) / 2 - 0.9
        size = max(0.8, min(size, room))
        ids, rads = [], []

        def tag(at, target, *names):
            if auto and r.random() < 0.5:
                st = self.text(str(r.choice(["0", "1", "a", "b", "c", "01", "ab", "abc"])))
                if st:
                    q = bounds(st)
                    g = self.put(shift(st, *(np.asarray(at) - (q[:2] + q[2:]) / 2)), "math_label", parent=d, late=r.random() < 0.3)
                    self.relate("labels", g, target)
                    return
            self.label(at, d, target, *names)

        for i, v in enumerate(V):
            rad = size * r.uniform(0.85, 1.15)
            ring = self.outline("circle", np.r_[v - rad, v + rad])
            if r.random() < (0.35 if auto else 0.05):
                ring += self.outline("circle", np.r_[v - rad * r.uniform(0.7, 0.88), v + rad * r.uniform(0.7, 0.88)])
            g = self.put(ring, "container", parent=d)
            inside = self.label(v, d, g, *(("q", "S", str(i)) if auto else ("ABCDEFG"[i], str(i + 1), "q", "s")))
            self.relate("encloses", g, inside)
            ids.append(g)
            rads.append(rad)
        letters = ("0", "1", "a", "b", "c") if auto else ("2", "5", "a", "b", "7")
        centre = V.mean(0)
        for i in range(len(V)):
            for j in range(i + 1, len(V)):
                if r.random() < (0.85 if j == i + 1 else 0.3):
                    both = r.random() < 0.25
                    bow = r.uniform(0.08, 0.25) * r.choice([-1, 1]) if both or r.random() < 0.35 else 0.0
                    ways = [(i, j), (j, i)] if both else [(i, j) if r.random() < 0.6 else (j, i)]
                    for p, q in ways:  # the same bow seen from the other end curves to the other side
                        c = self.link(ids[p], ids[q], bow, d, round_nodes=True)
                        if c is not None and r.random() < (0.9 if auto else 0.4):
                            t = V[q] - V[p]
                            n = np.array([-t[1], t[0]]) / max(np.hypot(*t), 1e-6)
                            away = np.sign(bow) or r.choice([-1, 1])
                            tag((V[p] + V[q]) / 2 + n * (bow * np.hypot(*t) + away * r.uniform(0.7, 1.1)), c, *letters)
        for i, v in enumerate(V):
            out = np.arctan2(*(v - centre)[::-1]) if len(V) > 1 else r.uniform(0, 6.28)
            if r.random() < (0.35 if auto else 0.08):
                st, far = self.loop(v, rads[i], out + r.normal(0, 0.3))
                c = self.put(st, "connector", parent=d)
                self.relate("points_from", c, ids[i])
                self.relate("points_to", c, ids[i])
                u = (far - v) / max(np.hypot(*(far - v)), 1e-6)
                tag(far + u * r.uniform(0.6, 1.0), c, *letters)
        if auto and r.random() < 0.8:  # entry arrow: comes from nowhere
            i = int(r.integers(len(V)))
            tip = V[i] - [rads[i] * r.uniform(1.0, 1.2), 0]
            start = tip - [r.uniform(1.8, 4), r.normal(0, 0.6)]
            c = self.put(self.arrow(start, tip), "connector", parent=d)
            self.relate("points_to", c, ids[i])
            if r.random() < 0.25:
                st = self.text("start")
                w = self.put(shift(st, *(start - [bounds(st)[2] * 0.5, 0.9])), "prose", parent=d)
                self.relate("labels", w, c)

    def content(self, width) -> list[tuple[list[np.ndarray], str, int | None]]:
        """What people write inside a box, centred on 0: words, a formula, two formulas, or a word followed by a formula."""
        r, u = self.r, self.r.random()
        words = self.text(str(r.choice(["start", "stop", "add 1", "check", "print", "output", "loop", "find root", "read file", "done", "sort", "return"])))

        def maths(w):
            st = self.formula(w) if r.random() < 0.8 else self.symbol()
            q = bounds(st)
            k = min(1.0, w / max(q[2] - q[0], 1e-3), 3.2 / max(q[3] - q[1], 1e-3))
            return shift(scaled(st, k), *(-(q[:2] + q[2:]) / 2 * k)), "math_label", self.picked

        q = bounds(words)
        words = shift(words, *(-(q[:2] + q[2:]) / 2))
        if u < 0.35:
            return [(words, "prose", None)]
        if u < 0.72:
            return [maths(width)]
        if u < 0.85:
            a, b = maths(width), maths(width)
            dy = (np.ptp(np.concatenate(a[0])[:, 1]) + np.ptp(np.concatenate(b[0])[:, 1])) / 4 + r.uniform(0.2, 0.5)
            return [(shift(a[0], 0, -dy), *a[1:]), (shift(b[0], 0, dy), *b[1:])]
        m = maths(max(2.5, width * 0.5))
        w, v = bounds(words), bounds(m[0])
        gap = r.uniform(0.6, 1.1)
        half = (w[2] - w[0] + v[2] - v[0] + gap) / 2
        return [(shift(words, -half - w[0]), "prose", None), (shift(m[0], half - v[2]), *m[1:])]

    def fig_flow(self, b, d):
        """Flowchart: boxes with words or formulas, straight and right-angle arrows, yes/no beside decisions."""
        r = self.r
        n, gap = int(r.integers(2, 6)), r.uniform(1.8, 3.5)
        x, y = (b[0] + b[2]) / 2, b[1]
        ids = []

        def node(cx, top):
            parts = self.content(r.uniform(4, 9))
            q = bounds([s for st, *_ in parts for s in st])
            kind = str(r.choice(["square", "circle", "diamond", "slant"], p=[0.45, 0.15, 0.2, 0.2]))
            pad = np.array([0.7, 0.45]) + (q[2:] - q[:2]) * {"square": 0.05, "circle": 0.2, "diamond": 0.42, "slant": 0.12}[kind] + r.uniform(0, 0.6, 2)
            at = np.array([cx - (q[0] + q[2]) / 2, top + pad[1] - q[1]])
            box = np.r_[q[:2] - pad, q[2:] + pad] + np.r_[at, at]
            late = r.random() < 0.4  # box first or contents first
            inner = []

            def write():
                for st, cls, item in parts:
                    self.picked = item
                    inner.append((self.put(shift(st, *at), cls, parent=d), cls))

            if late:
                write()
            shape = self.outline("square" if kind == "slant" else kind, box)
            if kind == "slant":
                lean = r.uniform(0.15, 0.3) * (box[2] - box[0])
                shape = [np.stack([s[:, 0] + lean * ((box[1] + box[3]) / 2 - s[:, 1]) / max(box[3] - box[1], 1e-3), s[:, 1]], 1) for s in shape]
            c = self.put(shape, "container", parent=d)
            if not late:
                write()
            for g, cls in inner:
                self.relate("encloses", c, g)
                if cls == "math_label":
                    self.relate("labels", g, c)
            return c, kind

        def edge(path, a, z, word=None):
            c = self.put(self.elbow(*path) if len(path) > 2 else self.arrow(*path, r.normal(0, 0.03)), "connector", parent=d)
            self.relate("points_from", c, a)
            self.relate("points_to", c, z)
            if word:
                st = self.text(word)
                if st:
                    q, p = bounds(st), np.asarray(path[0], float)
                    way = np.sign(np.asarray(path[1], float) - p)
                    at = p + ([way[0] * 0.6 - (q[2] if way[0] < 0 else q[0]), -0.5 - q[3]] if abs(path[1][0] - p[0]) > abs(path[1][1] - p[1]) else [0.6 - q[0], 0.3 - q[1]])
                    self.relate("labels", self.put(shift(st, *at), "prose", parent=d), c)

        off = lambda: r.uniform(-0.12, 0.35)  # noqa: E731  arrows stop short, touch, or cross the outline
        for k in range(n):
            c, kind = node(x + r.normal(0, 0.3), y)
            B = self.box[c]
            if ids:
                A = self.box[ids[-1][0]]
                mid = (A[0] + A[2]) / 2
                edge([(mid, A[3] + off()), (np.clip(mid, B[0] + 0.3, B[2] - 0.3), B[1] - off())], ids[-1][0], c, str(r.choice(["yes", "no", "true"])) if ids[-1][1] == "diamond" and r.random() < 0.7 else None)
            ids.append((c, kind))
            y = B[3] + gap * r.uniform(0.8, 1.2)
        right, left = max(self.box[c][2] for c, _ in ids), min(self.box[c][0] for c, _ in ids)
        mid_y = lambda c: (self.box[c][1] + self.box[c][3]) / 2  # noqa: E731
        if n >= 3 and r.random() < 0.7:  # back to an earlier box, or skipping some, along the right or left side
            i, j = sorted(r.choice(n, 2, replace=False))
            if r.random() < 0.6:
                i, j = j, i
            if abs(i - j) > 1 or r.random() < 0.5:
                a, z, east = ids[i][0], ids[j][0], r.random() < 0.6
                lane = right + r.uniform(1.0, 3.0) if east else left - r.uniform(1.0, 3.0)
                s, e = (2, 1) if east else (0, -1)
                edge([(self.box[a][s] + e * off(), mid_y(a)), (lane, mid_y(a)), (lane, mid_y(z)), (self.box[z][s] + e * off(), mid_y(z))], a, z,
                     "no" if ids[i][1] == "diamond" and r.random() < 0.7 else None)
                right, left = max(right, lane), min(left, lane)
        if r.random() < 0.6 and n >= 2:  # a side box reached by one right-angle turn or straight across
            a = ids[int(r.integers(n - 1))][0]
            low = r.random() < 0.6
            c, _ = node(right + r.uniform(5.5, 8), mid_y(a) + (r.uniform(1.5, 4) if low else -1.0))
            B = self.box[c]
            cx = (B[0] + B[2]) / 2
            if low and B[1] - mid_y(a) > 0.8:
                edge([(self.box[a][2] + off(), mid_y(a)), (cx, mid_y(a)), (cx, B[1] - off())], a, c, "no" if r.random() < 0.4 else None)
            elif B[0] - self.box[a][2] > 1.2:
                edge([(self.box[a][2] + off(), mid_y(a)), (B[0] - off(), np.clip(mid_y(a), B[1] + 0.2, B[3] - 0.2))], a, c)

    def fig_traced(self, b, d):
        """A real DiDi diagram. Some of its words become formulas, since DiDi itself never has maths in a box."""
        r = self.r
        for _ in range(8):
            p = self.diagrams[int(r.integers(len(self.diagrams)))]
            if len(p["pts"]) <= 120:
                break
        ids, meta, kinds = np.unique(p["meta"][:, 1]).tolist(), p["meta"], p["info"]["kinds"]
        strokes = {q: list(p["pts"][meta[:, 1] == q].astype(np.float64)) for q in ids}
        words = [q for q in ids if kinds[str(q)] == "plain"]
        tall = np.median([np.ptp(np.concatenate(strokes[q])[:, 1]) for q in words]) if words else 14.0
        k = 1.15 * self.text_k / tall * r.uniform(0.85, 1.2)
        strokes = {q: scaled(st, k) for q, st in strokes.items()}
        at = b[:2] - bounds([s for st in strokes.values() for s in st])[:2]
        rel = [tuple(x) for x in p["relations"].tolist()]
        holder = {t: c for c, t, x in rel if x == REL_ID["encloses"]}
        share = r.choice([0.0, 0.5, 1.0], p=[0.3, 0.4, 0.3])
        cls, item = {q: CLASSES[meta[meta[:, 1] == q][0, 0]] for q in ids}, {}
        for q in words:
            if q in holder and r.random() < share:
                q0, B = bounds(strokes[q]), bounds(strokes[holder[q]])
                room = np.array([max(q0[2] - q0[0], 0.62 * (B[2] - B[0])), max(1.3 * (q0[3] - q0[1]), 0.6 * (B[3] - B[1]))])
                st = self.formula(max(2.0, room[0])) if r.random() < 0.8 else self.symbol()
                item[q], v = self.picked, bounds(st)
                s = min(1.0, *(room / np.maximum(v[2:] - v[:2], 1e-3)))
                strokes[q] = shift(scaled(st, s), *((q0[:2] + q0[2:]) / 2 - (v[:2] + v[2:]) / 2 * s))
                cls[q] = "math_label"
                rel.append((q, holder[q], REL_ID["labels"]))
        self.picked = None
        # Writing order of the original drawing; a group may have been written in several goes.
        new, seen = {q: self.new_id() for q in ids}, dict.fromkeys(ids, 0)
        for q in meta[:, 1].tolist():
            if q in item or cls[q] == "math_label":
                part, seen[q] = (strokes[q] if not seen[q] else []), 1
            else:
                part, seen[q] = [strokes[q][seen[q]]], seen[q] + 1
            if part:
                self.picked = item.get(q)
                self.put(shift(part, *at), cls[q], group=new[q], parent=d)
        self.rel += [(new[x], new[y], z) for x, y, z in rel]

    def fig_object(self, b, d):
        c, half = (b[:2] + b[2:]) / 2, min(b[2:] - b[:2]) / 2
        g = self.put(self.shape(str(self.r.choice(OBJECTS + CLOSED)), np.r_[c - half, c + half]), "drawing", parent=d)
        self.around(g, d)

    def fig_schematic(self, b, d):
        """Apparatus sketch: touching, nested and loose parts, hatching and dashed lines, all one drawing."""
        r = self.r
        w, h = b[2:] - b[:2]
        parts, boxes = [], [np.r_[b[:2] + [w * 0.15, h * 0.2], b[2:] - [w * 0.15, h * 0.2]]]
        parts += self.shape(str(r.choice(["square", "circle", "square", "hexagon", "bucket"])), boxes[0])
        for _ in range(int(r.integers(2, 8))):
            p = boxes[r.integers(len(boxes))]
            size = np.array([w, h]) * r.uniform(0.08, 0.35, 2)
            u = r.random()
            if u < 0.4:  # inside
                c = r.uniform(p[:2], p[2:])
            else:  # resting on an edge, or a short way off it
                side, t, off = r.integers(4), r.random(), r.choice([0.0, 0.0, 0.8])
                c = np.array([(p[0] - off, p[1] + t * (p[3] - p[1])), (p[2] + off, p[1] + t * (p[3] - p[1])),
                              (p[0] + t * (p[2] - p[0]), p[1] - off), (p[0] + t * (p[2] - p[0]), p[3] + off)][side]) + (size / 2) * [(-1, 0), (1, 0), (0, -1), (0, 1)][side]
            q = np.r_[c - size / 2, c + size / 2]
            v = r.random()
            if v < 0.6:
                parts += self.shape(str(r.choice(CLOSED + ("zigzag", "wheel", "light_bulb", "cup"))), q)
                boxes.append(q)
            elif v < 0.8:
                parts.append(self.line(q[:2], q[2:]))
            else:
                n = int(r.integers(4, 9))
                e = np.array([q[2] - q[0], 0]) if r.random() < 0.6 else np.array([0, q[3] - q[1]])
                parts += [self.line(q[:2] + e * i / n, q[:2] + e * (i + 0.55) / n) for i in range(n)]
        if r.random() < 0.45:
            q = boxes[r.integers(len(boxes))]
            n, dy = int(r.integers(4, 12)), (q[3] - q[1]) * r.uniform(0, 0.5)
            parts += [self.line((q[0] + (q[2] - q[0]) * i / n, q[1]), (q[0] + (q[2] - q[0]) * min(1, (i + 1) / n), q[3] - dy)) for i in range(n)]
        g = self.put(parts, "drawing", parent=d)
        self.around(g, d) if r.random() < 0.3 else None
        self.callouts(g, d)

    def callouts(self, g, d) -> None:
        """Words around a drawing, each with a line or arrow running to a point on or inside it."""
        r = self.r
        ink = np.concatenate([s for s, m in zip(self.strokes, self.meta) if m[1] == g])
        B = self.box[g]
        for side in r.permutation(4)[:int(r.integers(0, 5))]:
            tip = ink[r.integers(len(ink))] + r.normal(0, 0.25, 2)
            word = r.random() < 0.75
            st = self.text(str(r.choice(WORDS))) if word else self.symbol()
            q = bounds(st)
            size, gap = q[2:] - q[:2], r.uniform(1.5, 5)
            at = [(B[0] - gap - size[0], tip[1] + r.normal(0, 1.5)), (B[2] + gap, tip[1] + r.normal(0, 1.5)),
                  (tip[0] + r.normal(0, 2), B[1] - gap - size[1]), (tip[0] + r.normal(0, 2), B[3] + gap)][side]
            box = np.r_[at, at + size]
            if any((box[:2] < o[2:] + 0.2).all() and (box[2:] > o[:2] - 0.2).all() for k, o in self.box.items() if k != g):
                continue
            t = self.put(shift(st, *(box[:2] - q[:2])), "prose" if word else "math_label", parent=d)
            if not word:
                self.relate("labels", t, g)
            start = np.clip(tip, box[:2], box[2:])
            start = start + (tip - start) / max(np.hypot(*(tip - start)), 1e-3) * r.uniform(0.2, 0.7)
            if np.hypot(*(tip - start)) < 1.0:
                continue
            u = r.random()
            ends = (start, tip) if u < 0.9 else (tip, start)
            c = self.put([self.line(*ends)] if r.random() < 0.4 else self.arrow(*ends, r.normal(0, 0.12)), "connector", parent=d)
            self.relate("points_from", c, t if u < 0.9 else g)
            self.relate("points_to", c, g if u < 0.9 else t)
        if r.random() < 0.3:  # motion or flow arrow across the drawing
            p, q = r.uniform(B[:2], B[2:]), r.uniform(B[:2], B[2:])
            if np.hypot(*(p - q)) > 2.5:
                self.put(self.arrow(p, q, r.normal(0, 0.2)), "connector", parent=d)

    def fig_real(self, b, d):
        """A drawing by an IAMonDo training writer."""
        items = self.b.by_kind["drawing"]
        w, h = b[2:] - b[:2]
        for _ in range(12):
            i = int(items[self.r.integers(len(items))])
            if (self.b.size[i] < [w * 1.6, h * 1.6]).all():
                st = self.b.get(i)
                k = min(1.0, *(np.array([w, h]) / self.b.size[i]))
                g = self.put(shift(scaled(st, k), *((b[:2] + b[2:]) / 2)), "drawing", parent=d)
                if self.r.random() < 0.4:
                    self.around(g, d)
                self.callouts(g, d)
                return
        self.fig_object(b, d)

    def around(self, g, d) -> None:
        B = self.box[g]
        for _ in range(int(self.r.integers(0, 4))):
            t = self.r.uniform(0, 1)
            at = [(B[0] + t * (B[2] - B[0]), B[1] - 1.1), (B[2] + 1.1, B[1] + t * (B[3] - B[1])),
                  (B[0] + t * (B[2] - B[0]), B[3] + 1.1), (B[0] - 1.1, B[1] + t * (B[3] - B[1]))][self.r.integers(4)]
            self.label(at, d, g)

    # ---- page
    def column(self, x, y, w, limit, target):
        r = self.r
        eqs: list[int] = []
        while y < limit and len(self.strokes) < target:
            u = r.random()
            if u < 0.40:
                y = self.paragraph(x, y, w, int(r.integers(1, 7)))
            elif u < 0.68:
                y, ids = self.derivation(x, y, w)
                eqs += ids
            elif u < 0.94:
                fw, fh = r.uniform(9, 22), r.uniform(8, 16)
                left = w - fw - 6
                n0, top = len(self.strokes), y + 1.5
                fx = x + 2 + (r.uniform(0, max(0.1, w - fw - 4)) if left < 12 else 0)
                self.figure(fx, top, fw, fh)
                b = bounds(self.strokes[n0:])
                dx = max(0.0, x - b[0])  # keep labels inside the column
                dy = max(0.0, y - b[1])
                self.move(n0, dx, dy)
                bottom = b[3] + dy
                if left >= 12 and r.random() < 0.75:  # working beside the figure
                    y2, ids = self.derivation(b[2] + dx + r.uniform(1.5, 4), y + r.uniform(0, 3), max(8, x + w - b[2] - dx - 3))
                    eqs += ids
                    bottom = max(bottom, y2)
                y = bottom + self.line_gap()
            else:
                st = self.drop(self.text(str(r.choice(["Question {n}", "Example {n}", "Chapter {n}", "Definition", "Proof", "Answer"])).replace("{n}", str(r.integers(1, 20)))), x, y)
                g = self.put(st, "prose")
                if r.random() < 0.6:
                    self.underline(g)
                y = bounds(st)[3] + self.line_gap() + 0.4
            y += r.exponential(0.9)
        return y, eqs

    def move(self, start, dx, dy) -> None:
        if not dx and not dy:
            return
        for i in range(start, len(self.strokes)):
            self.strokes[i] = self.strokes[i] + [dx, dy]
        for g in {self.meta[i][1] for i in range(start, len(self.strokes))}:
            self.box[g] = self.box[g] + [dx, dy, dx, dy]

    def build(self, n_points: int = N_POINTS) -> dict:
        r = self.r
        target = int(np.clip(np.exp(r.normal(5.7, 0.5)), 50, 650))
        limit = r.uniform(40, 85)
        eqs: list[int] = []
        if r.random() < 0.25:
            w = r.uniform(19, 28)
            gutter = r.uniform(1.8, 5)
            _, a = self.column(0, 0, w, limit, target * 0.55)
            right = max(w, bounds(self.strokes)[2])
            _, b = self.column(right + gutter, r.uniform(-1, 3), w, limit, target)
            eqs = a + b
        else:
            w = r.uniform(26, 50)
            _, eqs = self.column(0, 0, w, limit, target)
            if r.random() < 0.15 and eqs:  # small rough working in the margin
                right = bounds(self.strokes)[2]
                at = eqs[r.integers(len(eqs))]
                _, ids = self.derivation(right + r.uniform(1.5, 5), self.box[at][1], r.uniform(8, 14), n=int(r.integers(1, 4)), small=r.uniform(0.6, 0.9))
                self.relate("side_scratch_of", ids[0], at)
        if len(eqs) > 3 and r.random() < 0.2:
            i = int(r.integers(len(eqs) - 1))
            self.link(eqs[i], eqs[min(len(eqs) - 1, i + int(r.integers(1, 3)))])
        if eqs and r.random() < 0.08:  # star or cross in the margin
            g = eqs[r.integers(len(eqs))]
            b = self.box[g]
            self.put(self.shape("star", np.r_[b[0] - 2.6, b[1], b[0] - 1.2, b[1] + 1.4]), "mark")
        order = np.argsort(self.key, kind="stable")
        meta = np.asarray(self.meta, dtype=np.int32)[order]
        strokes = [self.strokes[i] for i in order]
        return {"strokes": strokes, "meta": meta, "items": self.item, "relations": np.asarray(self.rel, dtype=np.int32).reshape(-1, 3),
                "pts": np.stack([resample(s, n_points) for s in strokes]).astype(np.float32)}


def make_page(bank: InkBank, seed, n_points: int = N_POINTS, diagrams: list[dict] | None = None) -> dict:
    page = PageGen(bank, np.random.default_rng(seed), diagrams).build(n_points)
    return {**page, "doc": f"synth-{seed}", "writer": "synth"}
