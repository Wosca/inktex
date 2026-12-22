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
            if r == REL_ID["labels"]:
                assert cls[a] == CLASS_ID["math_label"]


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
    from v4.coordinator.bimodal import N_REL, BimodalConfig, BimodalCoordinator, draw
    from v4.coordinator.pages import N_INK, augment
    from v4.coordinator.train_bimodal_page import collate_page

    rng = np.random.default_rng(0)
    b = collate_page([featurize(augment(make_page(bank, (8, i), N_INK), rng)) for i in range(2)])
    assert (b["rel"] > 0).any() and int(b["groups"].max()) == b["n_groups"] - 1 and len(b["groups"]) == int(b["mask"].sum())
    img, k = draw(b["ink"], b["mask"], ((640, 640), (768, 544)), 10.0)
    p, s = 0, 3  # every stroke's sampled position must land on ink
    q = ((b["ink"][p, s] + 1) * k[p]).round().long()
    assert img[p, q[:, 1], q[:, 0]].min() > 0.2 and 0.001 < img[p].mean() < 0.2
    m = BimodalCoordinator(BimodalConfig(d=64, layers=2, heads=4, backbone="convnext_atto", canvases=((320, 320),)), pretrained=False)
    c, link, x = m(b, torch.tensor([True, False]))
    r = m.relate(x[b["mask"]], b["box"][b["mask"]], b["groups"], b["n_groups"], b["pairs"])
    assert c.shape[:2] == b["mask"].shape and len(link) == len(b["links"]) and r.shape == (len(b["pairs"]), N_REL)
    (c.sum() + link.sum() + r.sum()).backward()
    assert m.backbone.stem_0.weight.grad.abs().sum() > 0
