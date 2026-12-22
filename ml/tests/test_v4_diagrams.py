"""Importers for real diagrams (FA, FC, DiDi) and their evaluation. CPU only, no data files needed."""
import json

import numpy as np
import pytest

from v4.coordinator.import_didi import align, read_prompt
from v4.coordinator.import_diagrams import parse, split_lines, text_kind
from v4.coordinator.pagegen import REL_ID
from v4.coordinator.schema import CLASS_ID

R = REL_ID


def ring(c, r, n=30):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([np.cos(a), np.sin(a)], 1) * r + c


def test_text_kinds():
    assert text_kind("label", "q0") == text_kind("label", "0,1") == text_kind("label", "III") == "math"
    assert text_kind("label", "Start") == text_kind("text", "Yes") == "plain"
    assert text_kind("text", "$r=0$?") == "math" and text_kind("text", "Output $X$") == "mixed"


def test_lines_are_split_only_when_clearly_apart():
    word = lambda y: [np.array([[x, y], [x + 1, y + 1.0]]) for x in range(4)]  # noqa: E731
    assert split_lines(word(0) + word(3) + word(6), 3).tolist() == [0] * 4 + [1] * 4 + [2] * 4
    back = word(0)[:1] + word(3)[:1] + word(0)[1:] + word(3)[1:]  # both first letters, then the rest of each line
    assert split_lines(back, 2).tolist() == [0, 1, 0, 0, 0, 1, 1, 1]
    assert split_lines(word(0) + word(0.1), 2) is None and split_lines(word(0)[:1], 2) is None


INKML = """<?xml version="1.0"?><ink>
<trace id="0">{a}</trace><trace id="1">{b}</trace><trace id="2">{q}</trace><trace id="3">{shaft}</trace><trace id="4">{head}</trace>
<trace id="5">{loop}</trace><trace id="6">90 90 7 1</trace>
<traceGroup id="r"><annotation type="truth">Annotation Tool 1.0</annotation></traceGroup>
{groups}{relations}</ink>"""


def test_automaton_file_becomes_groups_and_relations(tmp_path):
    fmt = lambda p, t: ", ".join(f"{x:.2f} {y:.2f} {t + i / 1000:.3f} 1" for i, (x, y) in enumerate(np.asarray(p, float)))  # noqa: E731
    group = lambda i, truth, refs, text="": (f'<traceGroup id="{i}"><annotation type="truth">{truth}</annotation>'  # noqa: E731
                                             + (f'<annotation type="textMeaning">{text}</annotation>' if text else "")
                                             + "".join(f'<traceView traceDataRef="{r}" />' for r in refs) + "</traceGroup>")
    rel = lambda truth, *ids: f'<symbolGroup id="x"><annotation type="truth">{truth}</annotation>' + "".join(f'<symbolView symbolDataRef="{i}" />' for i in ids) + "</symbolGroup>"  # noqa: E731
    text = INKML.format(a=fmt(ring((0, 0), 3), 0), b=fmt(ring((20, 0), 3), 1), q=fmt([(-1, 0), (1, 0)], 2), shaft=fmt([(3, 0), (17, 0)], 4),
                        head=fmt([(16, 1), (17, 0), (16, -1)], 5), loop=fmt(ring((20, 5), 2), 3),
                        groups=group(0, "state", [0]) + group(1, "final state", [1]) + group(2, "label", [2], "q0") + group(3, "arrow", [3, 4]) + group(4, "arrow", [5]),
                        relations=rel("arrow_connection", 3, 0, 1) + rel("arrow_connection", 4, 1, 1) + rel("text_inside", 2, 0))
    text = text.replace('<traceGroup id="r"><annotation type="truth">Annotation Tool 1.0</annotation></traceGroup>\n', "")
    f = tmp_path / "writer007_fa_001.inkml"
    f.write_text(text)
    p = parse(f)
    kinds = json.loads(p["info"])["kinds"]
    assert p["writer"] == "007" and p["lens"][3] == 30, "strokes are in writing order: the loop was drawn before the arrow"
    cls = {int(g): int(c) for c, g, *_ in p["meta"]}
    assert [cls[i] for i in range(6)] == [CLASS_ID[c] for c in ("container", "container", "math_label", "connector", "connector", "scratch")]
    assert kinds["5"] == "stray" and (p["meta"][:, 1] == 3).sum() == 2
    assert set(map(tuple, p["relations"].tolist())) == {(3, 0, R["points_from"]), (3, 1, R["points_to"]), (4, 1, R["points_from"]), (4, 1, R["points_to"]),
                                                        (0, 2, R["encloses"]), (2, 0, R["labels"])}


PROMPT = '''digraph G {
\tgraph [bb="0,0,254,36",
\t\trankdir=LR
\t];
\tnode [label="\\N"];
\t0\t [height=0.5,
\t\tlabel="  lime  ",
\t\tpos="36,18",
\t\tshape=box,
\t\twidth=1.0];
\t1\t [height=0.5,
\t\tlabel="    ",
\t\tpos="218,18",
\t\tshape=diamond,
\t\twidth=1.0];
\t0 -> 1\t [label=go,
\t\tlp="127,28",
\t\tpos="e,182,18 72,18 100,18 140,18 172,18"];
}'''


def test_didi_strokes_go_to_the_element_they_trace():
    size, items = read_prompt(PROMPT)
    assert size.tolist() == [254, 36] and [e["kind"] for e in items] == ["box", "plain", "diamond", "arrow", "plain"]
    assert items[1]["of"] == 0 and items[4]["of"] == 3 and (items[3]["from"], items[3]["to"]) == (0, 2)
    box = [np.array([[1, 1], [1, 35.0]]), np.array([[1, 35], [71, 34], [71, 1], [1, 1.0]])]
    lime = [np.array([[24 + 6 * i, 14], [27 + 6 * i, 22.0]]) for i in range(4)]
    diamond = [np.array([[218, 1], [253, 18], [218, 35], [183, 18], [218, 1.0]])]
    arrow = [np.array([[73, 17], [180, 19.0]]), np.array([[174, 24], [182, 18], [174, 12.0]])]
    go = [np.array([[121, 26], [125, 32.0]]), np.array([[128, 26], [133, 31.0]])]
    at, why = align(box + lime + diamond + arrow + go, items)
    assert at.tolist() == [0, 0, 1, 1, 1, 1, 2, 3, 3, 4, 4], why
    assert align(box + lime + diamond + arrow + go + [np.array([[100, 90], [110, 95.0]])], items)[0] is None  # stray mark
    assert align(box[:1] + lime + diamond + arrow + go, items)[0] is None  # half a box
    assert align(box + lime + diamond + arrow, items)[0] is None  # arrow text missing


def test_relation_scoring_counts_lost_groups_and_both_halves_of_a_loop():
    from v4.coordinator.eval_diagrams import f1_table, score_relations

    F, T, L = R["points_from"], R["points_to"], R["labels"]
    true = {(3, 0, F), (3, 1, T), (4, 1, F), (4, 1, T), (2, 0, L)}
    pred = {(13, 10, F), (13, 11, F), (14, 11, F), (14, 11, T), (12, 13, L)}
    same = {0: 10, 1: 11, 2: 12, 3: 13, 4: 14}
    t = f1_table(score_relations(true, pred, same))
    assert t["points_from"] == {"annotated": 2, "recall": 100.0, "precision": 66.7, "f1": 80.0}
    assert t["points_to"] == {"annotated": 2, "recall": 50.0, "precision": 100.0, "f1": 66.7}
    assert t["labels"]["recall"] == 0 and t["labels"]["precision"] == 0
    del same[3]  # the arrow 3 was grouped wrongly
    lost = f1_table(score_relations(true, pred, same))
    assert lost["points_from"]["recall"] == 50.0 and lost["points_to"]["recall"] == 50.0


def test_arrow_ends_see_the_head_and_the_nearest_box():
    import torch
    from v4.coordinator.bimodal import N_ENDS, arrow_ends, end_features
    from v4.coordinator.pages import N_INK, resample

    shaft, head = np.array([[17, 0], [3, 0.0]]), np.array([[16, 1], [17, 0], [16, -1.0]])  # drawn from the head backwards
    ink = torch.tensor(np.stack([resample(s, N_INK) for s in (ring((0, 0), 3), ring((20, 0), 3), shaft, head)]), dtype=torch.float32)
    groups = torch.tensor([0, 1, 2, 2])
    ends, _, cue = arrow_ends(ink, groups, 3)
    assert ends[2].tolist() == [[17, 0], [3, 0]] and cue[2, 0] > cue[2, 1] + 0.3
    pairs = torch.tensor([(a, b) for a in range(3) for b in range(3) if a != b])
    f = end_features(ink, groups, 3, pairs)
    row = {tuple(p): x for p, x in zip(pairs.tolist(), f)}
    assert f.shape == (6, N_ENDS)
    assert row[(2, 1)][2] == 0 and row[(2, 0)][3] == 0  # end 0 is nearest to box 1, end 1 to box 0
    assert row[(2, 0)][2] > 1 and row[(2, 1)][3] > 1
    moved = end_features(ink + torch.tensor([5.0, -2.0]), groups, 3, pairs)
    assert torch.allclose(f, moved, atol=1e-3)


def test_group_scoring_and_the_test_split_lock(monkeypatch):
    from v4.coordinator import eval_diagrams as ed

    m = CLASS_ID["math_label"]
    page = {"meta": np.array([[m, 0, -1, 9]] * 2 + [[CLASS_ID["prose"], 1, -1, 9]] * 3 + [[CLASS_ID["container"], 2, -1, 9]]),
            "info": {"kinds": {"0": "math", "1": "mixed", "2": "state"}}}
    group = np.array([5, 5, 6, 6, 7, 8])  # the mixed text comes out as two clean groups
    rows = {r["kind"]: r for r in ed.score_groups(page, group, np.array([0, 0, 0, 0, m, CLASS_ID["drawing"]]))}
    assert rows["math_label"]["exact"] and not rows["math_label"]["exact_and_class"] and rows["math_label"]["called"] == "prose"
    assert rows["text_mixed"]["clean"] and not rows["text_mixed"]["exact"] and rows["box"]["exact"]
    at, ids = ed.numbered(np.array([9, 4, 9, 7]))
    assert at.tolist() == [0, 1, 0, 2] and ids.tolist() == [9, 4, 7]
    monkeypatch.setattr("sys.argv", ["x", "--data", "fa_test.npz", "--out", "x.json"])
    with pytest.raises(SystemExit):
        ed.main()


def test_loaded_relations_and_evaluation_run_on_a_small_model(tmp_path):
    import torch
    from v4.coordinator.bimodal import BimodalConfig, BimodalCoordinator
    from v4.coordinator.eval_diagrams import evaluate
    from v4.coordinator.eval_end_to_end import Coordinator
    from v4.coordinator.pages import N_INK, load_pages

    strokes = [ring((0, 0), 3), ring((20, 0), 3), np.array([[-1, 0], [1, 0.5]]), np.array([[3, 0], [17, 0.2]]), np.array([[16, 1], [17, 0], [16, -1.0]])]
    meta = np.array([[CLASS_ID[c], g, -1, 9] for c, g in (("container", 0), ("container", 1), ("math_label", 2), ("connector", 3), ("connector", 3))])
    rel = np.array([(3, 0, R["points_from"]), (3, 1, R["points_to"]), (2, 0, R["labels"]), (0, 2, R["encloses"])])
    f = tmp_path / "d.npz"
    np.savez(f, points=np.concatenate([np.c_[s, np.zeros(len(s))] for s in strokes] * 2), stroke_lens=[len(s) for s in strokes] * 2, page_strokes=[5, 5],
             meta=np.r_[meta, meta], docs=np.array(["a", "b"]), writers=np.array(["1", "2"]), relations=np.r_[rel, rel], page_relations=[4, 4],
             info=np.array([json.dumps({"kinds": {0: "state", 1: "state", 2: "math", 3: "arrow"}, "texts": {2: "q0"}})] * 2))
    pages = load_pages(f, N_INK)
    assert np.array_equal(pages[1]["relations"], rel) and pages[1]["info"]["texts"]["2"] == "q0"
    c = Coordinator.__new__(Coordinator)
    small = dict(d=64, layers=2, heads=4, backbone="convnext_atto", canvases=((320, 320),))
    c.model = BimodalCoordinator(BimodalConfig(**small), pretrained=False).eval()
    c.device, c.threshold, c.rel_threshold = torch.device("cpu"), 0.5, 0.5
    r = evaluate(c, pages)
    assert r["groups"]["box"]["groups"] == 4 and r["groups"]["arrow"]["groups"] == 2
    c.model = BimodalCoordinator(BimodalConfig(**small, relations="many"), pretrained=False).eval()
    many = evaluate(c, pages)
    assert many["relations"]["given_groups"]["encloses"]["annotated"] == 2 and many["self_loops"]["annotated"] == 0
    assert r["relations"]["given_groups"]["encloses"]["annotated"] == 2 and r["label_recall_given_groups"]["symbol in box"]["annotated"] == 2
