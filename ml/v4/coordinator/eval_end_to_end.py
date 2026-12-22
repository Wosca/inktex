"""End to end: coordinator finds the equations on a page, InkTeX reads them. Compared with giving InkTeX perfect groups.

Two page sets, because IAMonDo formulas have no LaTeX transcription:
  composed  held-out page layouts filled with val_crohme / val_mw equations (human ink InkTeX never trained on).
            True reading accuracy: `alone` (original ink), `oracle` (perfect groups on the page), `coordinator`.
  real      IAMonDo validation pages. Agreement only: does InkTeX read the coordinator's group and the true group the same?
            With --real .../data/diagrams/fc_val.npz the pages are real flowcharts whose formulas are transcribed, so this is
            true reading accuracy too. The transcription is the pattern people copied, so slips of the pen count as errors.

Latency is measured one page and one equation at a time, after warming up every image size.

    python -m v4.coordinator.eval_end_to_end --inktex .../stage_c/best.pt --out report.json
    python -m v4.coordinator.eval_end_to_end --device cpu --pages 2 --real-pages 2 --out smoke.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import time

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator  # noqa: E402
from v4.coordinator.grouping import Score, average_linkage, smooth_classes  # noqa: E402
from v4.coordinator.ink_bank import centre, typical_side  # noqa: E402
from v4.coordinator.pagegen import InkBank, PageGen  # noqa: E402
from v4.coordinator.pages import N_INK, collate, featurize, page_scale, resample  # noqa: E402
from v4.coordinator.schema import CLASS_ID  # noqa: E402

ROOT = Path(r"E:\math-recogniser-training")
PHASE6 = ROOT / "inktex_v4/phase6_coordinator"
EQUATION = (CLASS_ID["math"], CLASS_ID["math_label"])


class Coordinator:
    """Strokes in, groups out. `segment` returns (group id per stroke, class per stroke, seconds per stage)."""

    def __init__(self, ckpt: Path, device: torch.device) -> None:
        k = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model = BimodalCoordinator(BimodalConfig(**k["config"]), pretrained=False)
        self.model.load_state_dict(k["model_state_dict"])
        self.model.to(device).eval()
        self.device, self.threshold, self.rel_threshold = device, k["threshold"], k.get("rel_threshold", 0.5)

    def sync(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    @torch.inference_mode()
    def segment(self, strokes: list[np.ndarray], vision: bool = True):
        t0 = time.perf_counter()
        pts = np.stack([resample(s, N_INK) for s in strokes]).astype(np.float32)
        x = featurize({"pts": pts, "meta": np.zeros((len(pts), 4), dtype=np.int32)})
        b = collate([x])
        t1 = time.perf_counter()
        b = {k: v.to(self.device) for k, v in b.items()}
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
            c, link, _ = self.model(b, vision)
        logp, prob = c[0].float().log_softmax(-1).cpu().numpy(), link.float().sigmoid().cpu().numpy()
        t2 = self.sync()
        g = average_linkage(len(pts), x["links"], prob, self.threshold)
        cls = smooth_classes(g, logp)
        return g, cls, {"features": t1 - t0, "network": t2 - t1, "grouping": time.perf_counter() - t2}


class ValBank(InkBank):
    """Held-out layout ink, with every equation replaced by one from InkTeX's locked validation sets."""

    def __init__(self, path: Path, shards: Path, splits=("val_crohme", "val_mw"), max_strokes: int = 60) -> None:
        self.base, self.extra, self.latex, self.split = 1 << 62, [], [], []  # the parent constructor already calls get()
        super().__init__(path, held_out=True)
        self.base = len(self.io) - 1
        for split in splits:
            for tar in sorted((shards / split).glob("*.tar")):
                meta = None
                with tarfile.open(tar, "r|") as tf:
                    for m in tf:
                        if m.name.endswith(".json"):
                            meta = json.loads(tf.extractfile(m).read())
                        elif m.name.endswith(".npz") and meta:
                            z = np.load(io.BytesIO(tf.extractfile(m).read()))
                            st = np.split(z["xy"].astype(np.float64), z["stroke_starts"][1:])
                            unit = typical_side(st)
                            if 4 <= len(st) <= max_strokes and unit > 0:
                                self.extra.append(centre([s / unit for s in st]))
                                self.latex.append(meta["normalized_latex"])
                                self.split.append(split)
        if not self.extra:
            raise ValueError(f"no validation equations under {shards}")
        n = np.arange(len(self.extra)) + self.base
        self.by_kind["formula"] = n
        self.formula_w = np.array([np.ptp(np.concatenate(s)[:, 0]) for s in self.extra])

    def get(self, i: int):
        return self.extra[i - self.base] if i >= self.base else super().get(i)


def composed_pages(bank: ValBank, n: int, seed: int) -> list[dict]:
    pages = []
    for i in range(n):
        g = PageGen(bank, np.random.default_rng((seed, i)))
        g.p_own_math = 0.0  # equations in the prose writer's hand have no transcription
        p = g.build()
        target = {k: bank.latex[v - bank.base] for k, v in p["items"].items()}
        pages.append({"id": f"composed:{i}", "strokes": p["strokes"], "meta": p["meta"], "target": target,
                      "original": {k: bank.get(v) for k, v in p["items"].items()}, "split": {k: bank.split[v - bank.base] for k, v in p["items"].items()}})
    return pages


def same_ink(latex: str) -> str:
    """One spelling for formulas that look alike on paper, used on both sides when scoring flowcharts."""
    from v3.tokenizer_v3 import safe_standardize_v3
    latex = re.sub(r"\\(ge|le)(?![a-zA-Z]*q)(?=[A-Z])", r"\\\1 ", latex.replace("$", ""))  # the files contain \geB
    latex = re.sub(r"\s+", "", safe_standardize_v3(latex))
    for a, b in ((r"\geqslant", ">="), (r"\leqslant", "<="), (r"\geq", ">="), (r"\leq", "<="), (r"\ge", ">="), (r"\le", "<="), (r"\gt", ">"), (r"\lt", "<")):
        latex = re.sub(re.escape(a) + r"(?![a-z])", b, latex)
    return latex


def real_pages(path: Path, n: int | None) -> list[dict]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    so, po = np.r_[0, np.cumsum(d["stroke_lens"])], np.r_[0, np.cumsum(d["page_strokes"])]
    out = []
    for i in range(len(d["page_strokes"])):
        meta = d["meta"][po[i]:po[i + 1]]
        target = {}
        if "info" in d:
            info = json.loads(d["info"][i])
            target = {int(q): same_ink(t) for q, t in info["texts"].items() if info["kinds"][q] == "math"}
        out.append({"id": f"real:{d['docs'][i]}", "meta": meta, "target": target, "transcribed": "info" in d,
                    "strokes": [d["points"][so[s]:so[s + 1], :2].astype(np.float64) for s in range(po[i], po[i + 1])]})
    return out if n is None or n >= len(out) else [out[i] for i in np.linspace(0, len(out) - 1, n).astype(int)]  # spread over writers


def match(true_sets: dict[int, frozenset], pred_sets: list[frozenset]) -> dict[int, frozenset | None]:
    """Each true equation takes the predicted equation it overlaps most, or None if nothing touches it."""
    out = {}
    for g, t in true_sets.items():
        best = max(pred_sets, key=lambda p: len(p & t) / len(p | t), default=frozenset())
        out[g] = best if best & t else None
    return out


def crossings_out(strokes: list[np.ndarray], meta: np.ndarray) -> dict[int, bool]:
    """IAMonDo's scratch class is partly i-dots and stray marks. True = the group is big enough and lies over other ink."""
    pts = np.stack([resample(s, N_INK) for s in strokes])
    unit, out = page_scale(pts), {}
    for q in np.unique(meta[meta[:, 0] == CLASS_ID["scratch"], 1]).tolist():
        i = meta[:, 1] == q
        own, rest = pts[i].reshape(-1, 2), pts[~i].reshape(-1, 2)
        lo, hi = own.min(0), own.max(0)
        over = ((rest > lo - 0.15 * unit) & (rest < hi + 0.15 * unit)).all(1).sum()
        out[q] = bool((hi - lo).max() >= 0.8 * unit and over >= 6)
    return out


def plan(pages: list[dict], coord: Coordinator) -> tuple[list[dict], int, list[dict], dict]:
    """One record per true equation, the number of predicted equations that touch no true one, per-page timings, scores by class."""
    records, spurious, times, score = [], 0, [], Score()
    scratch = {True: [], False: []}
    for page in pages:
        g, cls, t = coord.segment(page["strokes"])
        times.append({**t, "strokes": len(g)})
        m = page["meta"]
        score.add(m[:, 0], m[:, 1], cls, g, np.zeros((0, 2), dtype=np.int64))
        for q, real in crossings_out(page["strokes"], m).items():
            i = m[:, 1] == q
            scratch[real].append(bool(np.array_equal(g == g[i][0], i) and cls[i][0] == CLASS_ID["scratch"]))
        known = page.get("transcribed") or "original" in page  # then an empty target means no equation to read, not a missing transcription
        wanted = page["target"] if known else {int(q): None for q in np.unique(m[np.isin(m[:, 0], EQUATION), 1])}
        true = {q: frozenset(np.flatnonzero(m[:, 1] == q).tolist()) for q in wanted}
        pred = [frozenset(np.flatnonzero(g == q).tolist()) for q in np.unique(g[np.isin(cls, EQUATION)])]
        every = frozenset(np.flatnonzero(np.isin(m[:, 0], EQUATION)).tolist())
        spurious += sum(not (p & every) for p in pred)
        for q, p in match(true, pred).items():
            records.append({"page": page, "group": q, "oracle": true[q], "coordinator": p, "target": wanted[q]})
    groups = {k: {x: v[x] for x in ("groups", "group_recall", "group_precision")} for k, v in score.result()["classes"].items()}
    groups["scratch_split"] = {n: {"groups": len(v), "group_recall": round(100 * float(np.mean(v)), 1) if v else None}
                               for n, v in (("crossings_out", scratch[True]), ("stray_marks", scratch[False]))}
    return records, spurious, times, groups


def read_all(records: list[dict], read) -> None:
    """Fills record['read'][variant]. Identical stroke sets are read once."""
    jobs: dict[tuple, list[np.ndarray]] = {}
    for r in records:
        for k in ("oracle", "coordinator"):
            if r[k]:
                jobs[(r["page"]["id"], r[k])] = [r["page"]["strokes"][i] for i in sorted(r[k])]
        if "original" in r["page"]:
            jobs[(r["page"]["id"], "alone", r["group"])] = r["page"]["original"][r["group"]]
    texts = dict(zip(jobs, read(list(jobs.values()))))
    for r in records:
        r["read"] = {k: texts[(r["page"]["id"], r[k])] if r[k] else None for k in ("oracle", "coordinator")}
        if "original" in r["page"]:
            r["read"]["alone"] = texts[(r["page"]["id"], "alone", r["group"])]


def summarise(records: list[dict], spurious: int, n_pages: int) -> dict:
    from v4.ctx.eval_symbol_boost import bootstrap_ci
    pct = lambda x: round(100 * float(np.mean(x)), 2) if len(x) else None  # noqa: E731
    if not records:
        return {"pages": n_pages, "equations": 0, "spurious_equations_per_page": round(spurious / max(1, n_pages), 3)}
    same = np.array([r["coordinator"] == r["oracle"] for r in records])
    out = {"pages": n_pages, "equations": len(records), "grouped_exactly": pct(same), "missed": pct([r["coordinator"] is None for r in records]),
           "spurious_equations_per_page": round(spurious / max(1, n_pages), 3)}
    if "read" not in records[0]:
        return out
    page = np.array([r["page"]["id"] for r in records])

    def paired(a, b):
        d = np.asarray(b, int) - np.asarray(a, int)
        return {"change_pp": round(100 * float(d.mean()), 2), "ci95": bootstrap_ci([d[page == p] for p in np.unique(page)])}

    if records[0]["target"] is None:
        agree = np.array([r["read"]["coordinator"] == r["read"]["oracle"] for r in records])
        out["same_reading_as_true_group"] = pct(agree)
        out["same_reading_when_grouping_differs"] = pct(agree[~same])
        return out
    norm = same_ink if records[0]["page"].get("transcribed") else lambda t: t
    ok = {k: np.array([r["read"][k] is not None and norm(r["read"][k]) == r["target"] for r in records]) for k in records[0]["read"]}
    out["exact_reading"] = {k: pct(v) for k, v in ok.items()}
    if "alone" in ok:
        out["cost_of_page_scale_and_tilt"] = paired(ok["alone"], ok["oracle"])
    out["cost_of_coordinator"] = paired(ok["oracle"], ok["coordinator"])
    out["still_read_right_when_grouping_differs"] = pct(ok["coordinator"][~same])
    if "split" not in records[0]["page"]:
        return out
    out["by_source"] = {s: {k: pct(v[m]) for k, v in ok.items()} for s in ("val_crohme", "val_mw")
                        if (m := np.array([r["page"]["split"][r["group"]] == s for r in records])).any()}
    return out


def percentiles(ms) -> dict:
    return {f"p{q}": round(float(np.percentile(ms, q)), 2) for q in (50, 95)} if len(ms) else {}


def load_reader(ckpt: Path, device: torch.device, batch: int):
    from v3.model_v3 import load_v3_checkpoint
    from v3.tokenizer_v3 import safe_standardize_v3
    from v4.ctx.build_page_beams import decode_lines
    model, tok, _ = load_v3_checkpoint(ckpt, device, use_ema=True)
    model.eval()

    def read(ink: list[list[np.ndarray]], batch: int = batch) -> list[str]:
        rows = [{"id": str(i), "target": "", "strokes": [np.asarray(s, dtype=np.float32) for s in st], "times": None} for i, st in enumerate(ink)]
        decode_lines(rows, model, tok, device, batch)
        return [safe_standardize_v3(r["beams"][0]) for r in rows]

    return read


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--coordinator", type=Path, default=PHASE6 / "bimodal_30m_v1/best.pt")
    ap.add_argument("--inktex", type=Path, help="omit to score grouping and coordinator latency only")
    ap.add_argument("--bank", type=Path, default=PHASE6 / "data/ink_bank_v1.npz")
    ap.add_argument("--shards", type=Path, default=ROOT / "v4-shards")
    ap.add_argument("--real", type=Path, default=PHASE6 / "data/iamondo/val.npz")
    ap.add_argument("--pages", type=int, default=150, help="composed pages; 0 = none")
    ap.add_argument("--real-pages", type=int, help="this many, evenly spread; default all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--vram-gb", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    sets = {"composed": composed_pages(ValBank(args.bank, args.shards), args.pages, args.seed) if args.pages else [], "real": real_pages(args.real, args.real_pages)}
    coord = Coordinator(args.coordinator, device)
    if device.type == "cuda":
        for h, w in coord.model.cfg.canvases:  # the first use of each image size is slow and would distort latency
            coord.segment([np.array([[0, 0], [w / 10 - 3, h / 10 - 3]]), np.array([[0, 1], [2, 3.0]])])
    report: dict = {"coordinator": str(args.coordinator), "inktex": str(args.inktex), "device": args.device}
    plans = {k: plan(p, coord) for k, p in sets.items()}
    times = [t for _, _, ts, _ in plans.values() for t in ts]
    report["latency_ms"] = {k: percentiles([1000 * t[k] for t in times]) for k in ("features", "network", "grouping")}
    report["latency_ms"]["coordinator_total"] = percentiles([1000 * (t["features"] + t["network"] + t["grouping"]) for t in times])
    report["latency_ms"]["strokes_per_page"] = percentiles([t["strokes"] for t in times])
    if args.inktex:
        read = load_reader(args.inktex, device, args.batch_size)
        for records, _, _, _ in plans.values():
            read_all(records, read)
        ink = [[r["page"]["strokes"][i] for i in sorted(r["oracle"])] for r in (plans["composed"][0] or plans["real"][0])[:45]]
        one = []
        for st in ink:
            t = coord.sync()
            read([st], 1)
            one.append(1000 * (coord.sync() - t))
        report["latency_ms"]["inktex_beam5_per_equation"] = percentiles(one[len(one) // 3:])  # the first third warms up
    for k, (records, spurious, _, groups) in plans.items():
        report[k] = summarise(records, spurious, len(sets[k]))
        report[k]["equations_by_class"] = dict(Counter(int(r["page"]["meta"][min(r["oracle"]), 0]) for r in records))
        report[k]["groups"] = groups
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
