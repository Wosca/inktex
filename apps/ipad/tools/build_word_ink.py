"""Pre-write the tutor's hint vocabulary in InkForge's neat hand, once, offline. CPU only.

For every word, InkForge v3 writes N candidates in the bundle's neat style. InkTeX v2 reads each one back and
the cleanest candidate is kept (read-back edit distance + the geometric checks the live demo used). Words that
no candidate writes legibly are dropped, so the app only offers Gemini words it can write well. The pen timing
model times each kept word, so playback on the iPad needs no inference at all for these words.

Output (committed with the app): apps/ipad/InkTeX/Resources/tutor_word_ink.json

    python build_word_ink.py --out ../InkTeX/Resources/tutor_word_ink.json
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_ML = str(Path(__file__).resolve().parents[3] / "ml")
p = argparse.ArgumentParser()
p.add_argument("--inktex-ml", default=DEFAULT_ML)
p.add_argument("--generator", default=r"E:\math-recogniser-training\inkforge_v3_spelled_ft\best.pt")
p.add_argument("--recognizer", default=r"E:\math-recogniser-training\inktex_v2\release_v2\inktex_v2_release.pt")
p.add_argument("--timing", default=r"E:\math-recogniser-training\inkforge_timing\inkforge_timing.pt")
p.add_argument("--neat-style", default=r"E:\math-recogniser-training\inkforge_ipad_export\neat_style.npy")
p.add_argument("--out", required=True)
p.add_argument("--candidates", type=int, default=10)
p.add_argument("--words-per-batch", type=int, default=8)
p.add_argument("--threads", type=int, default=6)
p.add_argument("--max-cer", type=float, default=0.34)
p.add_argument("--limit", type=int, default=0, help="debug: only the first N words")
ARGS = p.parse_args()
sys.path.insert(0, ARGS.inktex_ml)

import torch  # noqa: E402

torch.set_num_threads(ARGS.threads)
assert not torch.cuda.is_available()

from inkforge.composer import passes_geometry_gate  # noqa: E402
from inkforge.generate_overnight import _load_generator_checkpoint  # noqa: E402
from v2.eval_v2 import _featurize_eval_batch, _prepare_row_vision, load_v2_checkpoint  # noqa: E402
from v2.ink_preprocess import estimate_glyph_scale  # noqa: E402
from v2.vision_raster import WIDTH_BUCKETS_V2, select_width_bucket  # noqa: E402

try:
    from inkforge import timing as T  # noqa: E402
except ImportError:
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "inkforge_timing", Path(__file__).resolve().parents[3] / "ml" / "inkforge" / "timing.py")
    T = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(T)

# Short everyday words a margin hint needs (all <= 7 letters). The app tells Gemini to use only the words that
# survive the legibility check; anything else is written live on the iPad.
VOCAB = """
what where which why how when who whose is are was were does did do done can could should would will
the a an this that these those it its they them there here now then so if and or not no yes
any all each both one two three four five six seven eight nine ten half same new old next last first
still just only again also more less else other about from with into over under of to in on at by for
up down out off back after before your you we our my me i have has had be been get got need keep look
see try use mean make take move put write read find show give let work happen become stay turn change
cancel divide times plus minus sign signs power powers root roots square cube term terms factor factors
side sides left right top bottom inside outside outer inner value values number zero base slope line
area angle limit sum total ratio rule chain product part parts step steps order unit units degree sine
cosine log logs exp bracket expand split add take away drop drops carry swap flip equal equals true
false wrong sure missing lost whole x y each every many much most few same divide shared common
denom numer top over under twice double triple negative opposite reverse inverse
""".split()
VOCAB = list(dict.fromkeys(w for w in VOCAB if len(w) <= 7))
EXTRA = ["?"]


def norm_read(s: str) -> str:
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)
    return re.sub(r"[\s{}^_\\]", "", s).lower()


def edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_body(strokes) -> float:
    segs = [s for s in strokes if len(s) >= 2]
    total = sum(float(np.linalg.norm(np.diff(s, axis=0), axis=1).sum()) for s in segs)
    if total <= 1e-9:
        return 1.0
    step = total / 400
    ys = []
    for s in segs:
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))])
        ys.append(np.interp(np.arange(0, cum[-1] + 1e-9, step), cum, s[:, 1]))
    y = np.concatenate(ys)
    return float(np.percentile(y, 85) - np.percentile(y, 15)) * 1.15 + 1e-6


def char_units(word: str) -> float:
    return max(1.0, len(word.replace(" ", "")) + 0.7 * word.count(" "))


def main() -> None:
    t_all = time.time()
    gen, gtok, _ = _load_generator_checkpoint(Path(ARGS.generator), torch.device("cpu"))
    gen = gen.float().eval()
    rec, rtok, _ = load_v2_checkpoint(Path(ARGS.recognizer), None, torch.device("cpu"), use_ema=True)
    rec = rec.float().eval()
    tm = T.load_timing_model(ARGS.timing, "cpu").eval()
    mu = torch.from_numpy(np.load(ARGS.neat_style).astype(np.float32)).view(1, -1)
    words = VOCAB[: ARGS.limit] if ARGS.limit else VOCAB
    words = words + EXTRA
    K = ARGS.candidates
    print(f"[words] {len(words)} words x {K} candidates", flush=True)

    @torch.inference_mode()
    def read_back(cands):
        rows, buckets = [], {}
        for i, s in enumerate(cands):
            s = [np.asarray(a, np.float64)[:, :2] * 30.0 for a in s if len(a)]
            if not s or sum(len(a) for a in s) < 2:
                rows.append(None)
                continue
            r = {"id": str(i), "target": "", "strokes": s, "times": None}
            img, w = _prepare_row_vision(r)
            r["_cached_image"], r["_cached_width"] = img, w
            rows.append(r)
            buckets.setdefault(select_width_bucket(w, WIDTH_BUCKETS_V2), []).append(i)
        out = [None] * len(cands)
        for idxs in buckets.values():
            b = _featurize_eval_batch([rows[i] for i in idxs], use_vision=True, use_strokes=True, pad_id=rtok.pad_id)
            mem, mm, _ = rec.encode(images=b["images"], image_widths=b["image_widths"],
                                    chunk_points=b["chunk_points"], chunk_point_mask=b["chunk_point_mask"],
                                    chunk_meta=b["chunk_meta"], chunk_mask=b["chunk_mask"], modality_mode="auto")
            ids = rec.decoder.decode_greedy_cached(mem, mm, bos_id=rtok.bos_l2r_id, eos_id=rtok.eos_id,
                                                   pad_id=rtok.pad_id, max_tokens=48).tolist()
            for i, t in zip(idxs, ids):
                out[i] = rtok.decode(t)
        return out

    entries, dropped = {}, []
    rng = np.random.default_rng(11)
    for bi in range(0, len(words), ARGS.words_per_batch):
        chunk = words[bi: bi + ARGS.words_per_batch]
        t0 = time.time()
        enc = [gtok.encode(r"\text{" + w + "}") for w in chunk]
        L = max(len(e) for e in enc)
        rows = []
        for e in enc:
            rows += [e + [gtok.pad_id] * (L - len(e))] * K
        torch.manual_seed(1000 + bi)
        max_steps = int(min(480, 80 + 28 * L))
        with torch.inference_mode():
            st, meta = gen.generate_batch(torch.tensor(rows), style_z=mu.expand(len(rows), -1), temperature=0.24,
                                          cfg_scale=1.5, max_steps=max_steps, return_meta=True,
                                          early_stop_frac=0.9)
        reads = read_back(st)
        for wi, w in enumerate(chunk):
            target = norm_read(w)
            best, bs = None, 1e9
            infos = []
            for j in range(wi * K, (wi + 1) * K):
                s = [np.asarray(a, np.float64)[:, :2] for a in st[j] if len(a)]
                if not s or not meta[j]["finished"]:
                    continue
                pts = np.concatenate(s)
                wd, ht = float(np.ptp(pts[:, 0])) + 1e-6, float(np.ptp(pts[:, 1])) + 1e-6
                cer = edit(norm_read(reads[j] or ""), target) / max(len(target), 1)
                infos.append(dict(s=s, w=wd, h=ht, gs=float(estimate_glyph_scale(s)), cer=cer, read=reads[j],
                                  gate=bool(passes_geometry_gate(r"\text{" + w + "}", s)), n=len(s)))
            if not infos:
                dropped.append((w, "no finished candidate"))
                continue
            med_aspect = float(np.median([x["w"] / x["h"] for x in infos]))
            med_n = float(np.median([x["n"] for x in infos]))
            for x in infos:
                if w == "?":  # a compact hook with its dot close underneath
                    x["score"] = abs(x["h"] / x["w"] - 1.7) + (0 if x["n"] == 2 else 3) + 6.0 * min(x["cer"], 1.0)
                    if x["score"] < bs:
                        best, bs = x, x["score"]
                    continue
                score = (0 if x["gate"] else 5) + 0.6 * abs(math.log((x["w"] / x["h"]) / med_aspect))
                score += 0.10 * abs(x["n"] - med_n)
                score += max(0.0, x["h"] / max(x["gs"], 1e-6) - 2.6) * 1.5
                ob = word_body(x["s"])
                wb = x["w"] / (char_units(w) * 0.85)
                score += max(0.0, x["h"] / wb - 3.4) * 1.5 + 1.4 * abs(math.log(max(ob, 1e-6) / max(wb, 1e-6)))
                score += 6.0 * min(x["cer"], 1.0)
                if score < bs:
                    best, bs = x, score
            if w != "?" and best["cer"] > ARGS.max_cer:
                dropped.append((w, f"best read-back {best['read']!r} cer={best['cer']:.2f}"))
                continue
            s = best["s"]
            times = T.predict_times(tm, s, rng, speed=1.0, noise=0.5)
            o = np.concatenate(s).min(0)
            body = math.sqrt(max(word_body(s), 1e-6) * max(best["w"] / (char_units(w) * 0.85), 1e-6))
            entries[w] = {
                "strokes": [[[round(float(x - o[0]), 3), round(float(y - o[1]), 3), round(float(t), 1)]
                             for (x, y), t in zip(a, tt)] for a, tt in zip(s, times)],
                "body": round(body, 4),
                "baseline": round(float(np.percentile(np.concatenate(s)[:, 1], 82) - o[1]), 4),
                "read_back": best["read"], "cer": round(best["cer"], 3), "score": round(bs, 3),
            }
        print(f"[words] {bi + len(chunk)}/{len(words)}  kept={len(entries)} dropped={len(dropped)}  "
              f"{time.time() - t0:.0f}s", flush=True)

    out = {
        "format": "tutor-word-ink-v1",
        "units": "InkForge glyph units (x right, y down); per point [x, y, t_ms]",
        "style": "neat", "generator": Path(ARGS.generator).parent.name + "/" + Path(ARGS.generator).name,
        "words": entries,
        "dropped": {w: why for w, why in dropped},
    }
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ARGS.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"[words] wrote {len(entries)} words ({Path(ARGS.out).stat().st_size / 1e6:.2f} MB) in "
          f"{(time.time() - t_all) / 60:.1f} min; dropped: {', '.join(w for w, _ in dropped)}")


if __name__ == "__main__":
    main()
