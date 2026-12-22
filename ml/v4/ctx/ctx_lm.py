"""Pilot of the page-context LaTeX prior: does a language model that can read the other lines pick better beams?

Sequence:  <L2R> ctx line <EOS> ctx line <EOS> ... then  <L2R> line <EOS>   or   <R2L> reversed line <EOS>
With no context this is exactly the Phase 1 format, so one model gives both log P(y | page) and log P(y).

Training context is made noisy with InkTeX's own confusions, and loss is taken on the target line only.
Topics in `is_eval_topic` (the page-beam test set) are never trained on. Phase 1's weights HAVE seen 98% of the test
lines, so a model warm-started from them recalls answers: use `--clean BEAMS`, which starts from random weights and
removes every test line from both the Phase 1 corpus and the derivation pages.

    python -m v4.ctx.ctx_lm train --out DIR
    python -m v4.ctx.ctx_lm eval  --ckpt DIR/best.pt --beams beams.jsonl --out DIR/eval.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from v3.tokenizer_v3 import LatexTokenizerV3, safe_standardize_v3  # noqa: E402
from v4.ctx.build_page_beams import DERIVATIONS, ROOT, is_eval_topic  # noqa: E402
from v4.ctx.eval_symbol_boost import bootstrap_ci, fold_of  # noqa: E402
from v4.latex_prior_v4 import LatexPriorV4, LatexPriorV4Config, load_latex_prior_v4  # noqa: E402
from v4.train_latex_prior_v4 import RerankGroupDataset, cosine_lr  # noqa: E402

PHASE1 = ROOT / "inktex_v4/phase1_lm"
MAX_LEN, MAX_CTX, MAX_LINE = 512, 380, 126
L2R, R2L, EOS = 1, 2, 3


def load_pages(tok, want_eval: bool) -> list[list[list[int]]]:
    pages, seen = [], set()
    with DERIVATIONS.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["dropped_steps"] or is_eval_topic(r["topic"]) != want_eval:
                continue
            steps = [tok.encode_body(safe_standardize_v3(s)) for s in r["steps"]]
            steps = [s for s in steps if 0 < len(s) <= MAX_LINE and tok.unk_id not in s]
            key = tuple(map(tuple, steps))
            if len(steps) >= 2 and key not in seen:
                seen.add(key)
                pages.append(steps)
    return pages


def confusion_table(max_groups: int = 60000, top: int = 6) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """token -> tokens InkTeX writes in its place, from winner/loser beams that differ in one or two positions."""
    ds, count = RerankGroupDataset(PHASE1 / "data", "train"), defaultdict(Counter)
    for g in range(min(len(ds), max_groups)):
        cands, w = ds.get_group(g)
        for k, c in enumerate(cands):
            if k != w and len(c) == len(cands[w]):
                d = np.flatnonzero(c != cands[w])
                if 0 < len(d) <= 2:
                    for i in d:
                        count[int(cands[w][i])][int(c[i])] += 1
    out = {}
    for t, c in count.items():
        ids, n = zip(*c.most_common(top))
        out[t] = (np.array(ids), np.array(n) / sum(n))
    return out


def corrupt(line, table, rng, p_line=0.4):
    if rng.random() > p_line:
        return line
    at = [i for i, t in enumerate(line) if t in table]
    line = list(line)
    for i in rng.permutation(at)[:int(rng.integers(1, 3))]:
        ids, p = table[line[i]]
        line[i] = int(rng.choice(ids, p=p))
    return line


def sequence(ctx, line, r2l: bool) -> tuple[list[int], int]:
    """Token ids and the index where the target line starts (its <BOS>). Nearest context lines are kept if too long."""
    head: list[int] = []
    for c in reversed(ctx):
        if len(head) + len(c) + 2 > MAX_CTX:
            break
        head = [*c, EOS, *head]
    head = [L2R, *head] if head else []
    return [*head, R2L if r2l else L2R, *(line[::-1] if r2l else line), EOS], len(head)


def pack(seqs, device):
    n = max(len(s) for s, _ in seqs)
    ids = np.zeros((len(seqs), n), dtype=np.int64)
    tgt = np.zeros((len(seqs), n), dtype=bool)
    for i, (s, a) in enumerate(seqs):
        ids[i, :len(s)] = s
        tgt[i, a + 1:len(s)] = True  # predict everything after the target's own BOS
    return torch.from_numpy(ids).to(device), torch.from_numpy(tgt).to(device)


def token_logp(model, ids):
    with torch.autocast("cuda", torch.bfloat16):
        _, logits = model.forward_backbone(ids[:, :-1])
    return -F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none")


@torch.inference_mode()
def line_logp(model, seqs, device, batch=96) -> np.ndarray:
    model.eval()
    out, order = np.zeros(len(seqs)), np.argsort([len(s) for s, _ in seqs])
    for s in range(0, len(seqs), batch):
        idx = order[s:s + batch]
        ids, tgt = pack([seqs[i] for i in idx], device)
        out[idx] = (token_logp(model, ids) * tgt[:, 1:]).sum(1).cpu().numpy()
    return out


def train(args) -> None:
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    rng = np.random.default_rng(args.seed)
    tok = LatexTokenizerV3.load(ROOT / "v4-shards/tokenizer_v3.json")
    pages, dev = load_pages(tok, False), load_pages(tok, True)
    table = confusion_table()
    singles = None
    if args.clean:
        banned = {tuple(tok.encode_body(ln["target"])) for x in args.clean.open(encoding="utf-8") for ln in json.loads(x)["lines"]}
        banned = {b for b in banned if len(b) >= 6}  # "x=2" is common knowledge, not an answer
        n0 = len(pages)
        pages = [p for p in pages if not any(tuple(s) in banned for s in p)]
        toks_, offs = (np.load(PHASE1 / f"data/lm_train_{k}.npy") for k in ("tokens", "offsets"))
        keep = [i for i in range(len(offs) - 1) if offs[i + 1] - offs[i] <= MAX_LINE and tuple(toks_[offs[i]:offs[i + 1]].tolist()) not in banned]
        singles = lambda r: toks_[slice(*offs[(k := keep[int(r.integers(len(keep)))]):k + 2])].tolist()  # noqa: E731
        print(f"[ctx] clean: dropped {n0 - len(pages):,} pages and {len(offs) - 1 - len(keep):,} single lines", flush=True)
        model = LatexPriorV4(LatexPriorV4Config()).to(device)
    else:
        model, _ = load_latex_prior_v4(PHASE1 / "run_v1/lm_pretrained_best.pt", device)
    print(f"[ctx] train pages={len(pages):,} dev={len(dev):,} confusable tokens={len(table)} "
          f"e.g. v->{[tok.tokens[i] for i in table[tok.token_to_id['v']][0]]}", flush=True)

    def example(steps, r, p_empty=0.15):
        if singles and r.random() < 0.5:  # plain equations, as in Phase 1
            return sequence([], singles(r), bool(r.random() < 0.5))
        i = int(r.integers(len(steps)))
        u = r.random()
        # nothing, the lines above, or the whole page (later edits, or reranking once the page is finished)
        ctx = [] if u < p_empty else steps[:i] if u < 0.6 else steps[:i] + steps[i + 1:]
        return sequence([corrupt(c, table, r) for c in ctx], steps[i], bool(r.random() < 0.5))

    r = np.random.default_rng(1)
    pick = [dev[i] for i in r.permutation(len(dev))[:1500]]
    last = [len(p) - 1 for p in pick]
    noisy = [[corrupt(c, table, r) for c in p] for p in pick]
    sets = {"none": [sequence([], p[k], False) for p, k in zip(pick, last)],
            "prev": [sequence(n[:k], p[k], False) for p, n, k in zip(pick, noisy, last)],
            "wrong_page": [sequence(noisy[(j + 1) % len(pick)], p[k], False) for j, (p, k) in enumerate(zip(pick, last))]}
    toks = sum(len(p[k]) + 1 for p, k in zip(pick, last))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.05)
    t0, run, best = time.perf_counter(), [], 1e9
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            ce = {k: round(-line_logp(model, s, device).sum() / toks, 4) for k, s in sets.items()}
            print(f"[ctx EVAL] step={step} nats/token {ce} train={np.mean(run) if run else 0:.4f} {time.perf_counter() - t0:.0f}s", flush=True)
            run = []
            if step and ce["prev"] < best:
                best = ce["prev"]
                torch.save({"format": "latex-prior-v4-ctx-pilot", "config": model.cfg.to_dict(), "model_state_dict": model.state_dict(), "dev": ce}, args.out / "best.pt")
        if step == args.steps:
            break
        model.train()
        lens = sorted((example(pages[int(rng.integers(len(pages)))], rng) for _ in range(args.batch * 4)), key=lambda s: len(s[0]))
        opt.zero_grad(set_to_none=True)
        for s in range(0, len(lens), args.batch):  # length-sorted chunks keep padding small
            ids, tgt = pack(lens[s:s + args.batch], device)
            lp = token_logp(model, ids)
            m = tgt[:, 1:]
            loss = -(lp * m).sum() / m.sum()
            (loss / 4).backward()
            run.append(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.steps, 200, args.lr)
        opt.step()


def evaluate(args) -> None:
    device = torch.device("cuda")
    tok = LatexTokenizerV3.load(ROOT / "v4-shards/tokenizer_v3.json")
    model, _ = load_latex_prior_v4(args.ckpt, device)
    pages = [json.loads(x) for x in args.beams.open(encoding="utf-8")]
    pages = [p for p in {p["page_id"]: p for p in reversed(pages)}.values() if p["lines"]]
    with (PHASE1 / "data/lm_train_tokens.npy").open("rb") as f:
        t = np.load(f)
    o = np.load(PHASE1 / "data/lm_train_offsets.npy")
    phase1 = {t[a:b].tobytes() for a, b in zip(o[:-1], o[1:])}
    enc = lambda s: tok.encode_body(s)[:254]  # noqa: E731
    lines = [(pi, i) for pi, p in enumerate(pages) for i in range(len(p["lines"]))]
    get = lambda pi, i: pages[pi]["lines"][i]  # noqa: E731
    top = [[enc(ln["beams"][0]) for ln in p["lines"]] for p in pages]
    gold = [[enc(ln["target"]) for ln in p["lines"]] for p in pages]
    context = {
        "prev": lambda pi, i: top[pi][:i], "all": lambda pi, i: top[pi][:i] + top[pi][i + 1:],
        "all_gold": lambda pi, i: gold[pi][:i] + gold[pi][i + 1:],
        "wrong_page": lambda pi, i: top[(pi + 1) % len(pages)],
    }

    def score(ctx):
        seqs = [sequence(ctx(pi, i), enc(b), d) for pi, i in lines for b in get(pi, i)["beams"] for d in (False, True)]
        flat, out, at = line_logp(model, seqs, device), [], 0
        for pi, i in lines:
            n = len(get(pi, i)["beams"])
            both = flat[at:at + 2 * n].reshape(n, 2).mean(1)
            size = np.array([len(enc(b)) + 1 for b in get(pi, i)["beams"]])
            out.append(both / size ** 0.6)  # same length penalty as the beam scores
            at += 2 * n
        return out

    base = [np.array(get(pi, i)["scores"]) for pi, i in lines]
    ok = [np.array([b == get(pi, i)["target"] for b in get(pi, i)["beams"]]) for pi, i in lines]
    fold = np.array([fold_of(pages[pi]["topic"]) for pi, _ in lines])
    owner = np.array([pi for pi, _ in lines])
    fresh = np.array([np.asarray(gold[pi][i], dtype=t.dtype).tobytes() not in phase1 for pi, i in lines])
    # Tokens by which a line differs from the closest same-length line a `--clean` model could have trained on.
    banned = {tuple(g) for p in gold for g in p if len(g) >= 6}
    pool = defaultdict(list)
    for s in itertools.chain((t[a:b] for a, b in zip(o[:-1], o[1:])), (np.asarray(s, dtype=t.dtype) for p in load_pages(tok, False) for s in p)):
        pool[len(s)].append(s)
    pool = {k: np.stack(v) for k, v in pool.items() if k in {len(gold[pi][i]) for pi, i in lines}}
    def nearest(g):
        if len(g) not in pool:
            return 99
        d = (pool[len(g)] != np.asarray(g, dtype=t.dtype)).sum(1)
        if tuple(g) in banned:
            d = d[d > 0]
        return int(d.min()) if len(d) else 99
    near = np.array([nearest(gold[pi][i]) for pi, i in lines])
    top1 = np.array([k[0] for k in ok])
    free = score(lambda pi, i: [])
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.8]

    def fit(terms):
        """5-fold by topic: choose one weight per term on the other folds, apply to the held-out fold."""
        combos = list(itertools.product(grid, repeat=len(terms)))
        res = np.array([[k[np.argmax(b + sum(w * t[j] for w, t in zip(c, terms)))] for j, (b, k) in enumerate(zip(base, ok))] for c in combos])
        out, chosen = np.zeros(len(lines), bool), []
        for f in range(5):
            g = int(np.argmax(res[:, fold != f].sum(1)))
            chosen.append(combos[g])
            out[fold == f] = res[g, fold == f]
        return out, chosen, [int(np.argmax(b + sum(w * t[j] for w, t in zip(chosen[fold[j]], terms)))) for j, b in enumerate(base)]

    n = len(lines)
    report = {"lines": n, "top1": round(100 * top1.mean(), 2), "oracle5": round(100 * np.mean([k.any() for k in ok]), 2),
              "lines_not_in_phase1": int(fresh.sum()), "modes": {}}

    def row(res, chosen, ref):
        d = res.astype(int) - ref.astype(int)
        return {"exact": round(100 * res.mean(), 2), "gain_pp": round(100 * d.mean(), 2),
                "ci95": bootstrap_ci([d[owner == p] for p in np.unique(owner)]), "wins": int((d > 0).sum()), "steals": int((d < 0).sum()),
                "fresh_lines_gain_pp": round(100 * d[fresh].mean(), 2), "weights": chosen,
                "gain_by_distance_to_training": {k: [round(100 * d[m].mean(), 1), int(m.sum())] for k, m in
                                                 (("0", near == 0), ("1", near == 1), ("2-3", (near > 1) & (near < 4)), ("4+", near >= 4)) if m.any()}}

    lm, chosen, choice = fit([free])
    better = [list(p) for p in top]
    for (pi, i), k in zip(lines, choice):
        better[pi][i] = enc(get(pi, i)["beams"][k])
    context["all_cleaned"] = lambda pi, i: better[pi][:i] + better[pi][i + 1:]  # other lines after their own LM pass
    context["prev_cleaned"] = lambda pi, i: better[pi][:i]
    report["context_lines_right"] = {"as_read": round(100 * top1.mean(), 1), "cleaned": round(100 * lm.mean(), 1)}
    report["modes"]["lm_no_context_vs_top1"] = row(lm, chosen, top1)
    for name, ctx in context.items():
        res, chosen, _ = fit([score(ctx), free])
        report["modes"][name + "_vs_top1"] = row(res, chosen, top1)
        report["modes"][name + "_vs_no_context"] = row(res, chosen, lm)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for k, v in report.items():
        if k != "modes":
            print(k, v)
    for k, v in report["modes"].items():
        print(f"{k:28s} exact={v['exact']} gain={v['gain_pp']:+} ci={v['ci95']} wins={v['wins']} steals={v['steals']} near={v['gain_by_distance_to_training']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--steps", type=int, default=5000)
    a.add_argument("--batch", type=int, default=32, help="4 of these per step")
    a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--eval-every", type=int, default=1000)
    a.add_argument("--vram-gb", type=float, default=8.0)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--clean", type=Path, help="page beams whose lines must never be trained on; starts from random weights")
    b = sub.add_parser("eval")
    b.add_argument("--ckpt", type=Path, required=True)
    b.add_argument("--beams", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    (train if args.cmd == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
