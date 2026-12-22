"""Collect real pen strokes into one compact file that the page generator draws from.

Everything is resampled to the same spacing and expressed in handwriting units (1.0 = typical stroke size), so
sampling rate and device scale do not reveal the source. Only training splits are read.

Kinds: formula, symbol, char (single UJI characters, baseline at y=0), prose, drawing, connector, container, mark,
strike, shape:<name> (QuickDraw, unit box).

    python -m v4.coordinator.ink_bank --out E:/math-recogniser-training/inktex_v4/phase6_coordinator/data/ink_bank_v1.npz
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.schema import CLASSES  # noqa: E402

Q = 400.0  # int16 steps per handwriting unit
DATASETS = Path(r"E:\math-recogniser-datasets")
TRAINING = Path(r"E:\math-recogniser-training")
IAMONDO_KIND = {"prose": "prose", "math": "formula", "math_label": "symbol", "drawing": "drawing", "connector": "connector",
                "container": "container", "mark": "mark", "scratch": "strike"}


def held_out(key: str, mod: int = 20) -> bool:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") % mod == 0


def respace(p: np.ndarray, step: float, cap: int) -> np.ndarray:
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] <= 1e-6:
        return p[:1]
    t = np.linspace(0, s[-1], int(np.clip(np.ceil(s[-1] / step) + 1, 2, cap)))
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def typical_side(strokes: list[np.ndarray]) -> float:
    side = np.array([np.ptp(s, axis=0).max() for s in strokes])
    big = side[side > 0.15 * np.median(side)]
    return float(np.median(big)) if len(big) else 0.0


class Bank:
    def __init__(self) -> None:
        self.pts, self.slens, self.n, self.rows = [], [], [], []

    def add(self, kind, strokes, *, source, writer="", text="", hold=False, step=0.06, cap=96) -> None:
        strokes = [respace(np.asarray(s, dtype=np.float64), step, cap) for s in strokes]
        q = np.round(np.concatenate(strokes) * Q)
        if np.abs(q).max() > 32000:
            return
        self.pts.append(q.astype(np.int16))
        self.slens += [len(s) for s in strokes]
        self.n.append(len(strokes))
        self.rows.append((kind, source, writer, text, hold))


def centre(strokes):
    a = np.concatenate(strokes)
    return [s - (a.min(0) + a.max(0)) / 2 for s in strokes]


def add_formulas(bank: Bank, shards: Path, max_formula: int, max_symbol: int) -> None:
    count = Counter()
    for tar in sorted(shards.glob("*.tar")):
        if count["formula"] >= max_formula and count["symbol"] >= max_symbol:
            break
        with tarfile.open(tar, "r|") as tf:
            meta = None
            for m in tf:
                if m.name.endswith(".json"):
                    meta = json.loads(tf.extractfile(m).read())
                    continue
                if not m.name.endswith(".npz") or meta is None or meta.get("synthetic"):
                    continue
                z = np.load(io.BytesIO(tf.extractfile(m).read()))
                strokes = np.split(z["xy"], z["stroke_starts"][1:])
                unit = typical_side(strokes)
                tex = meta["normalized_latex"]
                atoms = re.findall(r"\\[a-zA-Z]+|[^\s{}_^\\]", tex)
                short = len(strokes) <= 7 and len(atoms) <= 4
                kind = "symbol" if short else "formula"
                if unit <= 0 or len(strokes) > 90 or count[kind] >= (max_symbol if short else max_formula):
                    continue
                if meta["source"].startswith("hwrt") and count["hwrt"] > max_symbol // 3:
                    continue
                count["hwrt"] += meta["source"].startswith("hwrt")
                count[kind] += 1
                bank.add(kind, centre([s / unit for s in strokes]), source=meta["source"], writer=meta.get("writer_id") or "",
                         text=tex, hold=held_out(meta.get("writer_id") or meta["id"]))


def add_uji(bank: Bank, path: Path) -> None:
    ch = strokes = None
    upm = 1.0

    def flush():
        if ch and strokes and ch.isascii():
            writer = ident.rsplit("-", 1)[0]
            s = [(p / upm - [0.0, 12.7]) / 5.2 for p in strokes]  # printed guides: 7.5 mm and 12.7 mm from the top
            x0 = min(p[:, 0].min() for p in s)
            bank.add("char", [p - [x0, 0] for p in s], source="uji", writer=writer, text=ch, hold=held_out(writer))

    for line in path.read_text(encoding="latin-1").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "WORD":
            flush()
            ch, ident, strokes = t[1], t[2], []
            upm = 152.0 if "UPV" in ident else 100.0
        elif t[0] == "POINTS":
            strokes.append(np.array(t[3:], dtype=float).reshape(-1, 2))
    flush()


def add_iamondo(bank: Bank, path: Path) -> None:
    from v4.coordinator.pages import page_scale, resample
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}  # npz re-reads the file on every access
    so, po = np.r_[0, np.cumsum(d["stroke_lens"])], np.r_[0, np.cumsum(d["page_strokes"])]
    for i in range(len(d["page_strokes"])):
        strokes = [d["points"][so[s]:so[s + 1], :2] for s in range(po[i], po[i + 1])]
        meta = d["meta"][po[i]:po[i + 1]]
        unit = page_scale(np.stack([resample(s) for s in strokes]))
        w = str(d["writers"][i])
        for g in np.unique(meta[:, 1]):
            idx = np.flatnonzero(meta[:, 1] == g)
            cls = CLASSES[meta[idx[0], 0]]
            st = centre([strokes[k] / unit for k in idx])
            size = np.ptp(np.concatenate(st), axis=0)
            if len(idx) > 140 or size.max() < 0.3 or size.max() > 75:
                continue
            if cls == "scratch" and (len(idx) > 3 or size[0] < 0.8):  # keep strike-outs, drop pen slips
                continue
            if cls == "prose" and (len(idx) < 3 or size[1] > 4.5 or size[0] < 2):
                continue
            bank.add(IAMONDO_KIND[cls], st, source="iamondo", writer=w, hold=held_out(w), cap=160)


def add_quickdraw(bank: Bank, folder: Path, per_class: int) -> None:
    for f in sorted(folder.glob("*.ndjson")):
        n = 0
        for line in f.open(encoding="utf-8"):
            if n >= per_class or not line.endswith("\n"):  # the last line of a ranged download is cut off
                break
            r = json.loads(line)
            st = [np.stack([np.asarray(s[0], float), np.asarray(s[1], float)], 1) for s in r["drawing"]]
            st = [s for s in st if len(s) > 1]
            if not r["recognized"] or not st or len(st) > 25:
                continue
            side = np.ptp(np.concatenate(st), axis=0).max()
            if side < 60:
                continue
            bank.add(f"shape:{f.stem}", centre([s / side for s in st]), source="quickdraw", hold=held_out(r["key_id"]), step=0.02, cap=96)
            n += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--formulas", type=int, default=45000)
    ap.add_argument("--symbols", type=int, default=12000)
    ap.add_argument("--quickdraw-per-class", type=int, default=1200)
    args = ap.parse_args()
    b = Bank()
    add_uji(b, DATASETS / "external/uji_pen/ujipenchars2.txt")
    add_iamondo(b, TRAINING / "inktex_v4/phase6_coordinator/data/iamondo/train.npz")
    add_quickdraw(b, DATASETS / "external/quickdraw_raw", args.quickdraw_per_class)
    add_formulas(b, TRAINING / "v4-shards/train_online_human", args.formulas, args.symbols)
    kind, source, writer, text, hold = zip(*b.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, points=np.concatenate(b.pts), stroke_lens=np.asarray(b.slens, dtype=np.int32),
                        item_strokes=np.asarray(b.n, dtype=np.int32), kind=np.asarray(kind), source=np.asarray(source),
                        writer=np.asarray(writer), text=np.asarray([json.dumps(t) for t in text]).astype("S400"),
                        hold=np.asarray(hold))
    for (k, s), n in sorted(Counter(zip(kind, source)).items()):
        print(f"{k:22s} {s:18s} {n}")
    print(f"{len(kind):,} items, {args.out.stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
