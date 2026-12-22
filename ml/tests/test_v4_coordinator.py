import numpy as np

from v4.coordinator.grouping import Score, average_linkage
from v4.coordinator.import_iamondo import classify
from v4.coordinator.pages import augment, candidate_links, collate, featurize, resample


def test_one_false_link_does_not_merge_two_groups():
    a = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    b = [(i + 4, j + 4) for i, j in a]
    cross = [(0, 4), (1, 5), (2, 6), (3, 7)]
    links = np.array(a + b + cross)
    prob = np.array([0.95] * 12 + [0.9, 0.05, 0.05, 0.05])
    g = average_linkage(8, links, prob, 0.5)
    assert len(set(g[:4])) == 1 and len(set(g[4:])) == 1 and g[0] != g[4]


def test_perfect_links_recover_groups_and_score_100():
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.normal(c, 0.4, (6, 1, 2)) + rng.normal(0, 0.3, (6, 24, 2)) for c in (0, 20)]).astype(np.float32)
    meta = np.array([[1, 7, -1, -1]] * 6 + [[0, 9, -1, -1]] * 6)
    x = featurize({"pts": pts, "meta": meta})
    g = average_linkage(12, x["links"], x["same"], 0.5)
    s = Score()
    s.add(x["cls"], x["group"], x["cls"], g, x["links"])
    r = s.result()
    assert r["stroke_acc"] == 100 and all(c["group_recall"] == 100 for c in r["classes"].values())


def test_label_priority():
    p = lambda *n: tuple((t, i) for i, t in enumerate(n))  # noqa: E731
    assert classify(p("Document", "Formula"))[0] == "math"
    assert classify(p("Document", "Diagram", "Formula"))[0] == "math_label"
    assert classify(p("Document", "Textblock", "Textline", "Word", "Correction"))[0] == "scratch"
    assert classify(p("Document", "Textblock", "Textline", "Word")) == ("prose", 2)
    assert classify(p("Document", "Marking", "Marking_Encircling"))[0] == "container"


def test_resample_links_augment_collate():
    line = np.array([[0, 0, 0], [1, 0, 1], [10, 0, 2]], dtype=float)
    assert np.allclose(np.diff(resample(line)[:, 0]), 10 / 23)
    assert candidate_links(np.zeros((1, 4))).shape == (0, 2)
    rng = np.random.default_rng(1)
    page = {"pts": rng.normal(0, 5, (80, 24, 2)).astype(np.float32), "meta": np.c_[np.zeros(80, int), np.arange(80) // 8, -np.ones((80, 2), int)]}
    b = collate([featurize(augment(page, rng)) for _ in range(3)])
    assert np.isfinite(b["shape"].numpy()).all() and len(b["links"]) == len(b["same"])
    assert (b["links"][:, 1] < b["links"][:, 2]).all()


def test_end_to_end_matching_and_summary():
    from v4.coordinator.eval_end_to_end import crossings_out, match, summarise

    true = {5: frozenset({0, 1, 2}), 6: frozenset({3, 4}), 7: frozenset({9})}
    pred = [frozenset({0, 1, 2}), frozenset({3, 4, 8}), frozenset({11})]
    m = match(true, pred)
    assert m == {5: pred[0], 6: pred[1], 7: None} and match(true, [])[5] is None

    page = {"id": "p", "split": {q: "val_mw" for q in true}}
    reads = {5: ("x", "x"), 6: ("y", "z"), 7: ("w", None)}  # target equals the oracle reading; group 7 was missed
    rec = [{"page": page, "group": q, "oracle": true[q], "coordinator": m[q], "target": reads[q][0],
            "read": {"alone": reads[q][0], "oracle": reads[q][0], "coordinator": reads[q][1]}} for q in true]
    s = summarise(rec, 1, 1)
    assert s["exact_reading"] == {"alone": 100.0, "oracle": 100.0, "coordinator": 33.33}
    assert s["grouped_exactly"] == 33.33 and s["missed"] == 33.33 and s["cost_of_coordinator"]["change_pp"] == -66.67
    assert summarise([], 2, 4) == {"pages": 4, "equations": 0, "spurious_equations_per_page": 0.5}

    word = [np.array([[x, 0], [x + 1, 1.0]]) for x in range(5)]
    strokes = word + [np.array([[0, 0.5], [5, 0.5]]), np.array([[20, 20], [20.1, 20.0]])]
    meta = np.array([[0, 1, -1, -1]] * 5 + [[7, 2, -1, -1], [7, 3, -1, -1]])
    assert crossings_out(strokes, meta) == {2: True, 3: False}


def test_transcribed_formulas_compare_by_what_is_on_paper():
    from v4.coordinator.eval_end_to_end import same_ink

    assert same_ink(r"$A\geB$") == same_ink(r"A \geq B") == same_ink("A>=B")
    assert same_ink(r"$i<n$") == same_ink(r"i \lt n") and same_ink(r"\left(a\right)") == same_ink("(a)")
    assert same_ink("a>b") != same_ink(r"a\ge b")


def test_a_composed_page_without_an_equation_gives_no_records():
    """Its diagram labels have no transcription, so they must not be sent to the reader."""
    from v4.coordinator.eval_end_to_end import EQUATION, plan, read_all, summarise
    strokes = [np.array([[x, 0.0], [x + 0.5, 1.0]]) for x in (0, 1, 8)]
    meta = np.array([[EQUATION[1], 0, -1, -1], [EQUATION[1], 0, -1, -1], [EQUATION[0], 1, -1, -1]])

    class Perfect:
        def segment(self, strokes):
            return meta[:, 1], meta[:, 0], {}

    page = {"id": "composed:0", "strokes": strokes, "meta": meta, "target": {}, "original": {}, "split": {}}
    records, spurious, _, _ = plan([page], Perfect())
    assert (records, spurious) == ([], 0)
    read_all(records, lambda ink: [""] * len(ink))
    assert summarise(records, spurious, 1)["equations"] == 0
    real = {k: page[k] for k in ("id", "strokes", "meta", "target")}  # an untranscribed real page still counts every equation
    assert [r["target"] for r in plan([real], Perfect())[0]] == [None, None]
