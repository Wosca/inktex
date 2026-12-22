"""Train the ~30M bimodal page coordinator on real pages plus generated pages. Resumes from `last.pt` automatically.

IAMonDo pages teach class and grouping. Generated pages and DiDi diagrams (real ink, CC BY 4.0) also teach relations. DiDi is used
as whole pages and as figures inside generated pages. Model selection uses the IAMonDo and DiDi validation pages, never a test
split; FA and FC are not used here at all (evaluation only, see eval_diagrams.py).

    python -m v4.coordinator.train_bimodal_page --data DIR --out DIR
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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

from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator  # noqa: E402
from v4.coordinator.grouping import Score, average_linkage, smooth_classes  # noqa: E402
from v4.coordinator.pagegen import RELATIONS, InkBank, make_page  # noqa: E402
from v4.coordinator.pages import N_INK, augment, collate, featurize, load_pages  # noqa: E402
from v4.coordinator.schema import CLASSES, UNLABELLED  # noqa: E402


def collate_page(items: list[dict]) -> dict:
    """Adds batch-wide group ids and, on pages that have relations, a set of relations per ordered pair of groups."""
    out = collate(items)
    groups, pairs, rel, base = [], [], [], 0
    for x in items:
        ids, inv = np.unique(x["group"], return_inverse=True)
        first = np.full(len(ids), len(inv))
        np.minimum.at(first, inv, np.arange(len(inv)))
        rank = np.argsort(np.argsort(first))  # number groups in writing order
        g, n = rank[inv], len(ids)
        groups.append(torch.from_numpy(g + base))
        if x["relations"] is not None and n > 1:
            label = np.zeros((n, n, len(RELATIONS)), dtype=np.float32)
            at = {int(v): int(r) for v, r in zip(ids, rank)}
            for a, b, r in x["relations"].tolist():
                if a in at and b in at:  # augmentation may have removed one side
                    label[at[a], at[b], r] = 1
            i, j = np.nonzero(~np.eye(n, dtype=bool))
            pairs.append(torch.from_numpy(np.stack([i, j], 1) + base))
            rel.append(torch.from_numpy(label[i, j]))
        base += n
    out["groups"], out["n_groups"] = torch.cat(groups), base
    out["pairs"] = torch.cat(pairs) if pairs else torch.zeros((0, 2), dtype=torch.long)
    out["rel"] = torch.cat(rel) if rel else torch.zeros(0, len(RELATIONS))
    return out


class Pages(Dataset):
    def __init__(self, real: list[dict], diagrams: list[dict], bank: Path, synth: float, didi: float, start: int, length: int, seed: int) -> None:
        self.real, self.diagrams, self.bank_path, self.bank = real, diagrams, bank, None
        self.synth, self.didi, self.start, self.length, self.seed = synth, didi, start, length, seed
        w = np.array([2.0 if (p["meta"][:, 0] == 1).any() else 1.0 for p in real])
        self.p = w / w.sum()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict:
        i += self.start
        rng = np.random.default_rng((self.seed, i))
        u = rng.random()
        if u < self.synth:
            self.bank = self.bank or InkBank(self.bank_path)
            page = make_page(self.bank, (self.seed, i), N_INK, self.diagrams)
        elif u < self.synth + self.didi:
            page = self.diagrams[int(rng.integers(len(self.diagrams)))]
        else:
            page = self.real[rng.choice(len(self.real), p=self.p)]
        return featurize(augment(page, rng))


def to_device(b, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in b.items()}


@torch.inference_mode()
def evaluate(model, items, device, amp, vision: bool, thresholds, rel_thresholds=(0.5,), batch=8) -> dict:
    """{link threshold: scores}; `relation_f1` holds one table per relation threshold, measured on the annotated groups."""
    model.eval()
    scores = {t: Score() for t in thresholds}
    n_rel = {r: np.zeros((3, len(RELATIONS)), dtype=np.int64) for r in rel_thresholds}  # hits, predicted, annotated
    order = sorted(range(len(items)), key=lambda i: len(items[i]["cls"]))
    for s in range(0, len(order), batch):
        sub = [items[i] for i in order[s:s + batch]]
        b = to_device(collate_page(sub), device)
        with torch.autocast(device.type, amp, enabled=device.type == "cuda"):
            c, link, x = model(b, vision)
            rel = relate_batch(model, b, x)
        if rel is not None:
            true = b["rel"].bool()
            for r, n in n_rel.items():
                p = model.related(rel, r)
                n += torch.stack([(p & true).sum(0), p.sum(0), true.sum(0)]).cpu().numpy()
        logp, prob, at = c.float().log_softmax(-1).cpu().numpy(), link.float().sigmoid().cpu().numpy(), 0
        for i, it in enumerate(sub):
            e, n = len(it["links"]), len(it["cls"])
            for t, sc in scores.items():
                g = average_linkage(n, it["links"], prob[at:at + e], t)
                sc.add(it["cls"], it["group"], smooth_classes(g, logp[i, :n]), g, it["links"])
            at += e
    res = {t: s.result() for t, s in scores.items()}
    f1 = {r: {name: round(200 * int(h) / max(1, int(p + t)), 1) for name, h, p, t in zip(RELATIONS, *n) if t} for r, n in n_rel.items()}
    for r in res.values():
        r["relation_f1"] = f1
    return res


def relate_batch(model, b, x):
    m = b["mask"]
    return model.relate(x[m], b["box"][m], b["groups"], b["n_groups"], b["pairs"], b["ink"][m]) if len(b["pairs"]) else None


def relation_loss(logits: torch.Tensor, true: torch.Tensor, unrelated: float = 0.1) -> torch.Tensor:
    """Every relation is its own yes/no question, so a self-loop can have two. Almost all pairs are unrelated and count less."""
    w = torch.where(true > 0, 1.0, unrelated)
    pairs = torch.where(true.any(1), 1.0, unrelated).sum()
    return (F.binary_cross_entropy_with_logits(logits.float(), true, reduction="none") * w).sum() / pairs


def select(r: dict) -> float:
    """Same rule as the stroke-only runs: half equations, half the mean over all group types."""
    rec = {k: v["group_recall"] for k, v in r["classes"].items()}
    return 0.5 * rec["math"] + 0.5 * float(np.mean(list(rec.values())))


def diagram_score(r: dict, rel: float) -> float:
    """Half exact groups, half relations."""
    return 0.5 * float(np.mean([v["group_recall"] for v in r["classes"].values()])) + 0.5 * float(np.mean(list(r["relation_f1"][rel].values())))


def spread(x: list, n: int) -> list:
    return x if n >= len(x) else [x[i] for i in np.linspace(0, len(x) - 1, n).astype(int)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(r"E:\math-recogniser-training\inktex_v4\phase6_coordinator\data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--synth-share", type=float, default=0.55, help="generated pages; some of them contain DiDi figures")
    ap.add_argument("--didi-share", type=float, default=0.12, help="DiDi diagrams on their own; IAMonDo gets the rest")
    ap.add_argument("--val-pages", type=int, default=300, help="at most this many pages per validation set")
    ap.add_argument("--device", default="cuda", help="cpu is only for checking that everything runs")
    ap.add_argument("--vision-drop", type=float, default=0.2)
    ap.add_argument("--no-vision", action="store_true", help="stroke-only control at the same size")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--vram-gb", type=float, default=0.0, help="hard cap; use about 9 on the 12 GB Windows card")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if args.vram_gb:
        torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    amp = torch.bfloat16 if not gpu or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)

    real = load_pages(args.data / "iamondo/train.npz", N_INK)
    diagrams = load_pages(args.data / "didi/didi_train.npz", N_INK)
    val = [featurize(p) for p in spread(load_pages(args.data / "iamondo/val.npz", N_INK), args.val_pages)]
    didi = load_pages(args.data / "didi/didi_val.npz", N_INK)
    didi_val = [featurize(p) for p in spread(didi, args.val_pages)]
    bank = args.data / "ink_bank_v1.npz"
    held = InkBank(bank, held_out=True)
    synth_val = [featurize(make_page(held, (10**6, i), N_INK, didi)) for i in range(min(150, args.val_pages))]
    count = lambda pages: np.bincount(np.concatenate([p["meta"][:, 0] for p in pages]).clip(0), minlength=len(CLASSES)) / len(pages)  # noqa: E731
    sample = InkBank(bank)
    counts = (args.synth_share * count([make_page(sample, (10**6 + 1, i), diagrams=diagrams) for i in range(200)])
              + args.didi_share * count(diagrams) + (1 - args.synth_share - args.didi_share) * count(real))
    del sample, held, didi
    weight = torch.tensor((counts.sum() / np.maximum(counts, 0.1)) ** 0.35, dtype=torch.float32, device=device)
    weight = weight / weight[0]

    cfg = BimodalConfig(relations="many")
    last = args.out / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=False) if last.is_file() else None
    model = BimodalCoordinator(cfg, pretrained=state is None).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    vis = {id(p) for p in model.backbone.parameters()}
    parts = [([p for p in model.parameters() if (id(p) in vis) == v and (p.ndim > 1) == d], lr, 0.05 if d else 0.0)
             for v, lr in ((True, args.backbone_lr), (False, args.lr)) for d in (True, False)]
    opt = torch.optim.AdamW([{"params": p, "lr": lr, "weight_decay": wd} for p, lr, wd in parts], betas=(0.9, 0.98))
    warm = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    done, best = 0, -1.0
    if state:
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        done, best = state["step"], state["best"]
    print(f"[page] {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params (vision {sum(p.numel() for p in model.backbone.parameters()) / 1e6:.1f}M) "
          f"iamondo={len(real)} didi={len(diagrams)} val={len(val)}+{len(didi_val)} from step {done} amp={amp} class_weight={[round(x, 2) for x in weight.tolist()]}", flush=True)
    if done >= args.steps:
        return
    data = Pages(real, diagrams, bank, args.synth_share, args.didi_share, done * args.batch, (args.steps - done) * args.batch, args.seed)
    dl = DataLoader(data, args.batch, num_workers=args.workers, collate_fn=collate_page, pin_memory=gpu, persistent_workers=args.workers > 0)
    t0, run = time.perf_counter(), torch.zeros(3, device=device)
    for step, b in enumerate(dl, done + 1):
        model.train()
        b = to_device(b, device)
        vision = False if args.no_vision else torch.rand(len(b["mask"]), device=device) >= args.vision_drop
        with torch.autocast(device.type, amp, enabled=gpu):
            c, link, x = model(b, vision)
            rel = relate_batch(model, b, x)
        l_cls = F.cross_entropy(c.float().flatten(0, 1), b["cls"].flatten(), weight=weight, ignore_index=UNLABELLED, label_smoothing=0.02)
        l_link = F.binary_cross_entropy_with_logits(link.float(), b["same"])
        l_rel = relation_loss(rel, b["rel"]) if rel is not None else l_cls.new_zeros(())
        opt.zero_grad(set_to_none=True)
        scaler.scale(l_cls + 2.0 * l_link + 0.5 * l_rel).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(0.999, step / (step + 20)))
        run += torch.stack([l_cls.detach(), l_link.detach(), l_rel.detach()])
        if step % 200 == 0 or step == args.steps:
            m = (run / (step % 200 or 200)).tolist()
            if not all(map(math.isfinite, m)):
                raise FloatingPointError(f"loss is not finite at step {step}: {m}")
            print(f"[page] {step}/{args.steps} cls={m[0]:.4f} link={m[1]:.4f} rel={m[2]:.4f} {(step - done) / (time.perf_counter() - t0):.1f} it/s "
                  f"peak={torch.cuda.max_memory_allocated() / 2**30 if gpu else 0:.1f}GB", flush=True)
            run.zero_()
        if step % args.eval_every == 0 or step == args.steps:
            full = not args.no_vision
            res = evaluate(ema, val, device, amp, full, (0.4, 0.5, 0.6))
            t = max(res, key=lambda k: select(res[k]))
            dia = evaluate(ema, didi_val, device, amp, full, (t,), (0.5, 0.65, 0.8, 0.9))[t]
            rt = max(dia["relation_f1"], key=lambda k: diagram_score(dia, k))
            pick = lambda x: {**x, "relation_f1": x["relation_f1"][rt]}  # noqa: E731
            r = {"step": step, "threshold": t, "rel_threshold": rt, "select": round(0.75 * select(res[t]) + 0.25 * diagram_score(dia, rt), 2),
                 "select_iamondo": round(select(res[t]), 2), "real": res[t], "didi": pick(dia),
                 "synth": pick(evaluate(ema, synth_val, device, amp, full, (t,), (rt,))[t])}
            if full:
                r["real_stroke_only"] = evaluate(ema, val, device, amp, False, (t,))[t]
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            m, s, v = r["real"]["classes"], r["synth"], r["didi"]
            print(f"[page EVAL] step={step} thr={t} select={r['select']} acc={r['real']['stroke_acc']} math={m['math']['group_recall']}/{m['math']['group_precision']} "
                  f"prose={m['prose']['group_recall']}/{m['prose']['group_precision']} drawing={m['drawing']['group_recall']} connector={m['connector']['group_recall']}"
                  + (f" | stroke-only math={r['real_stroke_only']['classes']['math']['group_recall']}" if full else "")
                  + f" | didi arrow={v['classes']['connector']['group_recall']} box={v['classes']['container']['group_recall']} rel={v['relation_f1']}"
                  + f" | synth math={s['classes']['math']['group_recall']} label={s['classes']['math_label']['group_recall']} rel={s['relation_f1']}", flush=True)
            if r["select"] > best:
                best = r["select"]
                torch.save({"format": "inktex-page-coordinator-v2", "config": cfg.to_dict(), "threshold": t, "rel_threshold": rt, "model_state_dict": ema.state_dict(), "metrics": r}, args.out / "best.pt")
            tmp = args.out / "last.tmp"
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "best": best}, tmp)
            tmp.replace(last)
    print(f"[page] done best={best} {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
