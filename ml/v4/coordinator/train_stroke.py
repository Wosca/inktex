"""Train the stroke-only coordinator (local pipeline check before the bimodal Colab run).

Model selection uses val only. The IAMonDo test split is never read here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v4.coordinator.grouping import Score, average_linkage, smooth_classes  # noqa: E402
from v4.coordinator.model import CoordinatorConfig, PageCoordinator  # noqa: E402
from v4.coordinator.pages import augment, collate, featurize, load_pages  # noqa: E402
from v4.coordinator.schema import CLASSES, UNLABELLED  # noqa: E402

DATA = Path(r"E:\math-recogniser-training\inktex_v4\phase6_coordinator\data")


class TrainPages(Dataset):
    """`length` augmented draws. Pages containing maths are drawn more often because they are what we ship."""

    def __init__(self, pages: list[dict], length: int, seed: int, synth: tuple[str, Path] | None = None, share: float = 0.0) -> None:
        self.pages, self.length, self.seed, self.synth, self.share, self._gen = pages, length, seed, synth, share, None
        w = np.array([2.0 if (p["meta"][:, 0] == 1).any() else 1.0 for p in pages])
        self.p = w / w.sum()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict:
        rng = np.random.default_rng((self.seed, i))
        if self.synth and rng.random() < self.share:
            self._gen = self._gen or generator(*self.synth, self.pages)  # built once inside each worker
            return featurize(augment(self._gen((self.seed, i)), rng))
        return featurize(augment(self.pages[rng.choice(len(self.pages), p=self.p)], rng))


def generator(kind: str, source: Path, real_pages: list[dict], held_out: bool = False):
    """Function (seed) -> page. `bank` is pagegen.py on the ink bank, `pieces` is synth.py on cut-up training pages."""
    if kind == "bank":
        from v4.coordinator.pagegen import InkBank, make_page
        bank = InkBank(source, held_out)
        return lambda seed: make_page(bank, seed)
    from v4.coordinator.synth import Library, make_page as compose
    lib = Library(real_pages, load_pages(DATA / "crohme/train.npz"))
    return lambda seed: compose(lib, np.random.default_rng(seed))


@torch.inference_mode()
def predict(model, items, device, batch=8):
    out = []
    model.eval()
    for s in range(0, len(items), batch):
        sub = items[s:s + batch]
        b = {k: v.to(device) for k, v in collate(sub).items()}
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            c, link = model(b["shape"], b["geom"], b["box"], b["mask"], b["links"])
        logp, prob = c.float().log_softmax(-1).cpu().numpy(), link.float().sigmoid().cpu().numpy()
        at = 0
        for i, x in enumerate(sub):
            e = len(x["links"])
            out.append((logp[i, :len(x["cls"])], prob[at:at + e]))
            at += e
    return out


def score(items, preds, threshold: float) -> dict:
    sc = Score()
    for x, (logp, prob) in zip(items, preds):
        g = average_linkage(len(x["cls"]), x["links"], prob, threshold)
        sc.add(x["cls"], x["group"], smooth_classes(g, logp), g, x["links"])
    return sc.result()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, nargs="+", default=[DATA / "iamondo/train.npz"])
    ap.add_argument("--val", type=Path, default=DATA / "iamondo/val.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--synth", choices=("none", "bank", "pieces"), default="none")
    ap.add_argument("--synth-share", type=float, default=0.6)
    ap.add_argument("--bank", type=Path, default=DATA / "ink_bank_v1.npz")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    train = [p for f in args.train for p in load_pages(f)]
    val = [featurize(p) for p in load_pages(args.val)]
    synth_val = generator("bank", args.bank, train, held_out=True)
    synth_val = [featurize(synth_val((10**6, i))) for i in range(150)]
    count = lambda pages: np.bincount(np.concatenate([p["meta"][:, 0] for p in pages]).clip(0), minlength=len(CLASSES))  # noqa: E731
    counts = count(train) / len(train)
    synth = None if args.synth == "none" else (args.synth, args.bank)
    if synth:
        gen = generator(*synth, train)
        counts = (1 - args.synth_share) * counts + args.synth_share * count([gen((10**6 + 1, i)) for i in range(300)]) / 300
        del gen
    counts = counts * len(train)
    weight = torch.tensor((counts.sum() / np.maximum(counts, 50)) ** 0.35, dtype=torch.float32, device=device)
    weight = weight / weight[0]
    cfg = CoordinatorConfig(d=args.d, layers=args.layers, dropout=args.dropout)
    model = PageCoordinator(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"[coord] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params train={len(train)} val={len(val)} "
          f"class_weight={[round(x, 2) for x in weight.tolist()]}", flush=True)
    decay = [p for p in model.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                             {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98))
    warm = min(300, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    dl = DataLoader(TrainPages(train, args.steps * args.batch, args.seed, synth, args.synth_share), args.batch, num_workers=args.workers,
                    collate_fn=collate, pin_memory=True, persistent_workers=args.workers > 0)
    best, t0, run = -1.0, time.perf_counter(), np.zeros(2)
    for step, b in enumerate(dl, 1):
        model.train()
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", torch.bfloat16):
            c, link = model(b["shape"], b["geom"], b["box"], b["mask"], b["links"])
        l_cls = F.cross_entropy(c.float().flatten(0, 1), b["cls"].flatten(), weight=weight, ignore_index=UNLABELLED, label_smoothing=0.02)
        l_link = F.binary_cross_entropy_with_logits(link.float(), b["same"])
        opt.zero_grad(set_to_none=True)
        (l_cls + 2.0 * l_link).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(0.999, step / (step + 20)))
        run += [l_cls.item(), l_link.item()]
        if step % 200 == 0:
            print(f"[coord] {step}/{args.steps} cls={run[0] / 200:.4f} link={run[1] / 200:.4f} {step / (time.perf_counter() - t0):.1f} it/s", flush=True)
            run[:] = 0
        if step % args.eval_every == 0 or step == args.steps:
            preds = predict(ema, val, device)
            res = {t: score(val, preds, t) for t in (0.4, 0.5, 0.6)}

            def key(r):  # equations first, then every other group type
                rec = {k: v["group_recall"] for k, v in r["classes"].items()}
                return 0.5 * rec["math"] + 0.5 * float(np.mean(list(rec.values())))

            t = max(res, key=lambda k: key(res[k]))
            syn = score(synth_val, predict(ema, synth_val, device), t)
            r = {"step": step, "threshold": t, "select": round(key(res[t]), 2), **res[t], "synth_val": syn}
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            m = r["classes"]["math"]
            print(f"[coord EVAL] step={step} thr={t} stroke_acc={r['stroke_acc']} macroF1={r['stroke_macro_f1']} "
                  f"math_f1={m['stroke_f1']} math_exact_group={m['group_recall']}/{m['group_precision']} select={r['select']} "
                  f"| synth: acc={syn['stroke_acc']} math={syn['classes']['math']['group_recall']} label={syn['classes']['math_label']['group_recall']}", flush=True)
            if r["select"] > best:
                best = r["select"]
                torch.save({"format": "inktex-page-coordinator-v0", "config": cfg.to_dict(), "threshold": t,
                            "model_state_dict": ema.state_dict(), "metrics": r}, args.out / "best.pt")
    print(f"[coord] done best={best} {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
