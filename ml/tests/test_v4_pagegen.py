from pathlib import Path

import numpy as np
import pytest

from v4.coordinator.pagegen import REL_ID, InkBank, PageGen, make_page
from v4.coordinator.pages import featurize
from v4.coordinator.schema import CLASS_ID

BANK = Path(r"E:\math-recogniser-training\inktex_v4\phase6_coordinator\data\ink_bank_v1.npz")
pytestmark = pytest.mark.skipif(not BANK.is_file(), reason="ink bank not built")


@pytest.fixture(scope="module")
def bank():
    return InkBank(BANK)


def test_pages_are_reproducible_and_consistent(bank):
    for i in range(40):
        p = make_page(bank, (5, i))
        assert np.array_equal(p["pts"], make_page(bank, (5, i))["pts"])
        assert np.isfinite(p["pts"]).all() and len(p["strokes"]) == len(p["meta"]) == len(p["pts"])
        cls = {}
        for c, g, *_ in p["meta"].tolist():
            assert cls.setdefault(g, c) == c, "a group has two classes"
        for a, b, r in p["relations"].tolist():
            assert a in cls and b in cls
            if r == REL_ID["next_step"]:
                assert cls[a] == cls[b] == CLASS_ID["math"]
            if r == REL_ID["labels"]:  # words may only label arrows ("yes" beside a decision)
                assert cls[a] == CLASS_ID["math_label"] or (cls[a] == CLASS_ID["prose"] and cls[b] == CLASS_ID["connector"])


def test_every_group_is_reachable_through_candidate_links(bank):
    lost = total = 0
    for i in range(40):
        x = featurize(make_page(bank, (6, i)))
        root = np.arange(len(x["cls"]))
        for a, b in x["links"][x["same"] > 0]:
            root[root == root[b]] = root[a]
        for g in np.unique(x["group"]):
            total += 1
            lost += len(np.unique(root[x["group"] == g])) > 1
    assert lost / total < 0.01


def test_callouts_name_and_point_at_their_drawing(bank):
    words = symbols = arrows = 0
    for i in range(40):
        g = PageGen(bank, np.random.default_rng((11, i)))
        d = g.new_id()
        fig = g.put([np.array([[0, 0], [12, 0], [12, 9], [0, 9], [0, 0.0]])], "drawing", parent=d)
        g.callouts(fig, d)
        meta, rel = np.array(g.meta), set(map(tuple, g.rel))
        cls = {int(q): int(c) for c, q, *_ in meta}
        for q, c in cls.items():
            if c == CLASS_ID["math_label"]:
                symbols += 1
                assert (q, fig, REL_ID["labels"]) in rel
            words += c == CLASS_ID["prose"]
            arrows += c == CLASS_ID["connector"]
        assert set(cls.values()) <= {CLASS_ID[k] for k in ("drawing", "prose", "math_label", "connector")}
        assert (meta[:, 3] == d).all(), "everything belongs to the same figure"
        for a, b, r in rel:
            if r in (REL_ID["points_from"], REL_ID["points_to"]):
                assert cls[a] == CLASS_ID["connector"] and cls[b] != CLASS_ID["connector"]
    assert words > 20 and symbols > 5 and arrows > 25


def test_struck_words_are_scratch_over_their_line(bank):
    n = 0
    for i in range(40):
        g = PageGen(bank, np.random.default_rng((12, i)))
        st = g.prose_line(24)
        q = g.put(st, "prose")
        g.strike_word(st, q)
        for a, b, r in g.rel:
            n += 1
            assert r == REL_ID["strikes"] and b == q and g.meta_class(a) == CLASS_ID["scratch"]
            x, y = g.box[a], g.box[q]
            assert (x[:2] < y[2:]).all() and (x[2:] > y[:2]).all(), "the scribble misses the line"
    assert n > 30


def test_items_name_the_bank_formula_behind_each_equation(bank):
    seen = 0
    for i in range(30):
        p = make_page(bank, (13, i))
        for q, item in p["items"].items():
            m = p["meta"][:, 1] == q
            assert set(p["meta"][m, 0]) <= {CLASS_ID["math"], CLASS_ID["math_label"]}
            assert sorted(len(s) for s, k in zip(p["strokes"], m) if k) == sorted(map(len, bank.get(item)))
            seen += 1
    assert seen > 60


def test_held_out_ink_is_disjoint(bank):
    other = InkBank(BANK, held_out=True)
    assert not set(bank.writers) & set(other.writers) and not set(bank.prose_writers) & set(other.prose_writers)
    for k in other.by_kind:
        assert not set(bank.by_kind.get(k, [])) & set(other.by_kind[k])


def test_bimodal_forward_relations_and_drawing(bank):
    import torch
    from v4.coordinator.bimodal import N_ENDS, N_REL, BimodalConfig, BimodalCoordinator, draw
    from v4.coordinator.pages import N_INK, augment
    from v4.coordinator.train_bimodal_page import collate_page, relate_batch, relation_loss

    rng = np.random.default_rng(0)
    b = collate_page([featurize(augment(make_page(bank, (8, i), N_INK), rng)) for i in range(2)])
    assert (b["rel"] > 0).any() and int(b["groups"].max()) == b["n_groups"] - 1 and len(b["groups"]) == int(b["mask"].sum())
    img, k = draw(b["ink"], b["mask"], ((640, 640), (768, 544)), 10.0)
    p, s = 0, 3  # every stroke's sampled position must land on ink
    q = ((b["ink"][p, s] + 1) * k[p]).round().long()
    assert img[p, q[:, 1], q[:, 0]].min() > 0.2 and 0.001 < img[p].mean() < 0.2
    small = dict(d=64, layers=2, heads=4, backbone="convnext_atto", canvases=((320, 320),))
    m = BimodalCoordinator(BimodalConfig(**small, relations="many"), pretrained=False)
    c, link, x = m(b, torch.tensor([True, False]))
    r = relate_batch(m, b, x)
    assert c.shape[:2] == b["mask"].shape and len(link) == len(b["links"]) and r.shape == b["rel"].shape == (len(b["pairs"]), N_REL)
    (c.sum() + link.sum() + relation_loss(r, b["rel"])).backward()
    assert m.backbone.stem_0.weight.grad.abs().sum() > 0 and m.rel_head[0].weight.grad[:, -N_ENDS:].abs().sum() > 0
    old = BimodalCoordinator(BimodalConfig(**small), pretrained=False).eval()  # the first checkpoint's form still loads and answers
    yes = old.related(relate_batch(old, b, x.detach()))
    assert yes.shape == r.shape and yes.sum(1).max() <= 1


def figure(bank, kind, seed, diagrams=None):
    g = PageGen(bank, np.random.default_rng(seed), diagrams)
    d = g.new_id()
    getattr(g, f"fig_{kind}")(np.array([0, 0, 18, 13.0]), d)
    meta = np.array(g.meta)
    return g, {int(q): int(c) for c, q, *_ in meta}, set(map(tuple, g.rel))


def test_automata_have_loops_double_circles_and_entry_arrows(bank):
    loops = double = entries = 0
    for i in range(60):
        g, cls, rel = figure(bank, "graph", (21, i))
        frm = {(a, b) for a, b, r in rel if r == REL_ID["points_from"]}
        to = {(a, b) for a, b, r in rel if r == REL_ID["points_to"]}
        loops += len(frm & to)
        entries += len({a for a, _ in to} - {a for a, _ in frm})
        for a in {a for a, _ in to}:
            assert cls[a] == CLASS_ID["connector"]
        double += sum(c == CLASS_ID["container"] and sum(m[1] == q for m in g.meta) == 2 for q, c in cls.items())
    assert loops > 20 and double > 20 and entries > 15


def test_flowchart_boxes_hold_formulas_and_arrows_turn_corners(bank):
    maths = words = corners = 0
    for i in range(60):
        g, cls, rel = figure(bank, "flow", (22, i))
        for a, b, r in rel:
            if r == REL_ID["encloses"]:
                assert cls[a] == CLASS_ID["container"]
                x, y = g.box[a], g.box[b]
                assert (x[:2] < (y[:2] + y[2:]) / 2).all() and (x[2:] > (y[:2] + y[2:]) / 2).all()
                maths += cls[b] == CLASS_ID["math_label"]
                words += cls[b] == CLASS_ID["prose"]
        for q, c in cls.items():
            if c == CLASS_ID["connector"]:
                p = max((s for s, m in zip(g.strokes, g.meta) if m[1] == q), key=lambda s: np.hypot(*np.diff(s, axis=0).T).sum())
                corners += np.hypot(*(p[-1] - p[0])) < 0.85 * np.hypot(*np.diff(p, axis=0).T).sum() and np.ptp(p, axis=0).min() > 1.5
    assert maths > 60 and words > 60 and corners > 25


def test_every_generated_arrow_has_its_head_where_it_points(bank):
    """The ink cue the relation head relies on must agree with the label, whichever way the arrow was drawn."""
    import torch
    from v4.coordinator.bimodal import arrow_ends
    from v4.coordinator.pages import N_INK, resample

    right = total = 0
    for i in range(300):
        g = PageGen(bank, np.random.default_rng((23, i)))
        a, b = np.zeros(2), np.array([6.0, 2.0])
        st = g.arrow(a, b) if i % 3 else g.elbow(a, (6.0, 0.0), b)
        ink = torch.tensor(np.stack([resample(s, N_INK) for s in st]))
        ends, _, cue = arrow_ends(ink, torch.zeros(len(st), dtype=torch.long), 1)
        tip = int((ends[0] - torch.tensor(b)).norm(dim=-1).argmin())
        right += bool(cue[0, tip] > cue[0, 1 - tip])
        total += 1
    assert right / total > 0.95


def test_traced_diagrams_keep_groups_and_swap_words_for_formulas(bank):
    from v4.coordinator.schema import CLASS_ID as C

    box = lambda x: np.stack([np.linspace(x, x + 60, 64), np.r_[np.zeros(32), np.full(32, 30.0)]], 1)  # noqa: E731
    word = lambda x: np.stack([np.linspace(x + 20, x + 40, 64), 15 + 7 * np.sin(np.linspace(0, 9, 64))], 1)  # noqa: E731
    page = {"pts": np.stack([box(0), word(0), box(100), np.linspace([60, 15], [100, 15], 64), word(100)]).astype(np.float32),
            "meta": np.array([[C["container"], 0, -1, 9], [C["prose"], 1, -1, 9], [C["container"], 2, -1, 9], [C["connector"], 4, -1, 9], [C["prose"], 3, -1, 9]]),
            "info": {"kinds": {"0": "box", "1": "plain", "2": "box", "3": "plain", "4": "arrow"}},
            "relations": np.array([[0, 1, REL_ID["encloses"]], [2, 3, REL_ID["encloses"]], [4, 0, REL_ID["points_from"]], [4, 2, REL_ID["points_to"]]])}
    swapped = 0
    for i in range(30):
        g, cls, rel = figure(bank, "traced", (24, i), [page])
        assert sorted(cls.values())[-2:] == [C["container"]] * 2 and sum(c == C["connector"] for c in cls.values()) == 1
        inside = {b: a for a, b, r in rel if r == REL_ID["encloses"]}
        assert len(inside) == 2 and all(cls[b] in (C["prose"], C["math_label"]) for b in inside)
        for q, c in cls.items():
            if c == C["math_label"]:
                swapped += 1
                assert (q, inside[q], REL_ID["labels"]) in rel
                assert (g.box[q][:2] > g.box[inside[q]][:2]).all() and (g.box[q][2:] < g.box[inside[q]][2:]).all()
    assert 15 < swapped < 55
