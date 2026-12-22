"""Turn link scores into stroke groups with average-linkage merging, and score the groups."""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq

import numpy as np

from v4.coordinator.schema import CLASSES


def average_linkage(n: int, links: np.ndarray, prob: np.ndarray, threshold: float) -> np.ndarray:
    """Merge the two clusters with the highest MEAN link probability until none is above threshold.

    One confident wrong link cannot join two equations if their other links disagree.
    """
    adj: list[dict[int, list[float]]] = [dict() for _ in range(n)]
    for (i, j), p in zip(links.tolist(), prob.tolist()):
        adj[i][j] = [p, 1]
        adj[j][i] = [p, 1]
    alive, version = [True] * n, [0] * n
    parent = list(range(n))
    heap = [(-v[0], i, j, 0, 0) for i in range(n) for j, v in adj[i].items() if i < j and v[0] > threshold]
    heapq.heapify(heap)
    while heap:
        _, i, j, vi, vj = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or version[i] != vi or version[j] != vj:
            continue
        if len(adj[i]) < len(adj[j]):
            i, j = j, i
        alive[j] = False
        parent[j] = i
        version[i] += 1
        adj[i].pop(j, None)
        for k, (s, c) in adj[j].items():
            if k == i:
                continue
            cur = adj[i].setdefault(k, [0.0, 0])
            cur[0] += s
            cur[1] += c
            adj[k].pop(j, None)
            adj[k][i] = cur
        for k, (s, c) in adj[i].items():
            if s / c > threshold:
                a, b = (i, k) if i < k else (k, i)
                heapq.heappush(heap, (-s / c, a, b, version[a], version[b]))
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        out[i] = r
    return out


def smooth_classes(groups: np.ndarray, logp: np.ndarray) -> np.ndarray:
    """One class per group: highest summed log-probability over its strokes."""
    cls = np.empty(len(groups), dtype=np.int64)
    for g in np.unique(groups):
        m = groups == g
        cls[m] = logp[m].sum(0).argmax()
    return cls


class Score:
    """Accumulates stroke accuracy and exact-group precision/recall per class over pages."""

    def __init__(self) -> None:
        self.conf = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
        self.gt, self.pred, self.hit = Counter(), Counter(), Counter()
        self.near: Counter = Counter()
        self.link_ceiling: Counter = Counter()

    def add(self, true_cls, true_grp, pred_cls, pred_grp, links) -> None:
        np.add.at(self.conf, (true_cls, pred_cls), 1)

        def sets(cls, grp):
            d = defaultdict(set)
            for i, (c, g) in enumerate(zip(cls.tolist(), grp.tolist())):
                d[(c, g)].add(i)
            return {(c, frozenset(s)) for (c, _), s in d.items()}

        t, p = sets(true_cls, true_grp), sets(pred_cls, pred_grp)
        for c, _ in t:
            self.gt[c] += 1
        for c, _ in p:
            self.pred[c] += 1
        for c, _ in t & p:
            self.hit[c] += 1
        by_cls = defaultdict(list)
        for c, s in p:
            by_cls[c].append(s)
        for c, s in t:
            self.near[c] += any(len(s & q) >= 0.9 * len(s | q) for q in by_cls[c])
        # Groups that the candidate links could never join, whatever the model says.
        root = list(range(len(true_grp)))

        def find(x):
            while root[x] != x:
                root[x] = root[root[x]]
                x = root[x]
            return x

        for i, j in links.tolist():
            if true_grp[i] == true_grp[j]:
                root[find(i)] = find(j)
        for c, s in t:
            self.link_ceiling[c] += len({find(i) for i in s}) == 1

    def result(self) -> dict:
        out = {"stroke_acc": round(100 * float(np.trace(self.conf)) / max(1, int(self.conf.sum())), 2), "classes": {}}
        f1s = []
        for c, name in enumerate(CLASSES):
            if not self.gt[c]:
                continue
            tp, fn, fp = self.conf[c, c], self.conf[c].sum() - self.conf[c, c], self.conf[:, c].sum() - self.conf[c, c]
            f1 = 200 * tp / max(1, 2 * tp + fn + fp)
            f1s.append(f1)
            out["classes"][name] = {
                "groups": self.gt[c], "stroke_f1": round(float(f1), 1),
                "group_recall": round(100 * self.hit[c] / self.gt[c], 1),
                "group_precision": round(100 * self.hit[c] / max(1, self.pred[c]), 1),
                "near_recall_iou90": round(100 * self.near[c] / self.gt[c], 1),
                "link_ceiling": round(100 * self.link_ceiling[c] / self.gt[c], 1)}
        out["stroke_macro_f1"] = round(float(np.mean(f1s)), 2)
        return out
