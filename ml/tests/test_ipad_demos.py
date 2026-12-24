"""The demo files the iPad app plays back: format, timing, bounds, size and licences. Needs no models or datasets."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

import export_ipad_demos as ex  # noqa: E402

KEYS = {"format", "id", "title", "subtitle", "mode", "width", "height", "attribution", "expected", "strokes"}
CANVAS = {"equation": (900, 420), "page": (1000, 1150)}
SECONDS = {"equation": (4, 12), "page": (15, 30)}
NAMES = json.loads((ex.OUT / "index.json").read_text(encoding="utf-8"))


@pytest.fixture(params=NAMES)
def doc(request) -> dict:
    return json.loads((ex.OUT / request.param).read_text(encoding="utf-8"))


def test_index_lists_every_demo_once_and_the_folder_is_small():
    assert NAMES == [f"{d['id']}.json" for d in ex.DEMOS] and len(set(NAMES)) == 5
    assert {p.name for p in ex.OUT.iterdir()} == {*NAMES, "index.json", "ATTRIBUTION.md"}
    assert sum(p.stat().st_size for p in ex.OUT.iterdir()) < 1_000_000


def test_schema(doc):
    demo = next(d for d in ex.DEMOS if d["id"] == doc["id"])
    assert set(doc) == KEYS and doc["format"] == "inktex-demo-v1" and doc["mode"] == demo["mode"]
    assert all(isinstance(doc[k], str) and doc[k] for k in ("title", "subtitle", "attribution"))
    assert len(doc["expected"]) == sum("mw" in i for i in demo["items"]) and all(isinstance(t, str) and t for t in doc["expected"])
    assert (len(doc["expected"]) == 1) == (doc["mode"] == "equation")
    assert doc["strokes"] and all(s and all(len(p) == 3 for p in s) for s in doc["strokes"])


def test_ink_stays_on_the_canvas(doc):
    p = np.concatenate([np.asarray(s, dtype=float)[:, :2] for s in doc["strokes"]])
    assert doc["width"] <= CANVAS[doc["mode"]][0] and doc["height"] <= CANVAS[doc["mode"]][1]
    assert (p >= 10).all() and (p <= [doc["width"] - 10, doc["height"] - 10]).all()
    assert np.allclose(p, p.round(1), atol=1e-9)


def test_times_start_at_zero_and_always_increase(doc):
    t = [[p[2] for p in s] for s in doc["strokes"]]
    flat = [x for s in t for x in s]
    assert flat[0] == 0 and all(isinstance(x, int) for x in flat) and all(a < b for a, b in zip(flat, flat[1:]))
    assert min(b[0] - a[-1] for a, b in zip(t, t[1:])) >= 30  # the pen is lifted between strokes
    assert SECONDS[doc["mode"]][0] <= flat[-1] / 1000 <= SECONDS[doc["mode"]][1]


def test_only_licensed_sources(doc):
    demo, note = next(d for d in ex.DEMOS if d["id"] == doc["id"]), (ex.OUT / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert all(("mw" in i) != ("didi" in i) for i in demo["items"])
    assert ("CC BY-NC-SA 4.0" in doc["attribution"]) == any("mw" in i for i in demo["items"])
    assert ("CC BY 4.0" in doc["attribution"]) == any("didi" in i for i in demo["items"])
    assert not re.search(r"iamondo|quickdraw|uji|ink_bank|\btest\b", doc["attribution"] + note, re.I)
    for i in demo["items"]:
        assert f"`{i['mw'] if 'mw' in i else i['didi'].removeprefix('didi-')}`" in note


def test_attribution_file_is_current():
    assert (ex.OUT / "ATTRIBUTION.md").read_text(encoding="utf-8") == ex.attribution_text(ex.DEMOS)


def test_other_didi_splits_are_refused(tmp_path):
    with pytest.raises(ValueError, match="validation"):
        ex.load_didi(tmp_path / "didi_train.npz", set())


def test_arrow_is_moved_without_bending_its_head():
    arrow = [np.array([[0, 0], [0, 10.0]]), np.array([[-2, 8], [0, 10], [2, 8.0]])]
    shaft, head = ex.place(arrow, {"ends": ((5, 5), (45, 5))}, False)
    assert np.allclose(shaft, [[5, 5], [45, 5]]) and np.allclose(head, [[37, 13], [45, 5], [37, -3]])
    tail, tip = ex.arrow_tail_tip([arrow[0][::-1], arrow[1]])  # drawn from the tip
    assert np.allclose(tail, [0, 0]) and np.allclose(tip, [0, 10])


def test_clock_cuts_long_pauses_and_speeds_up_long_demos():
    p = np.zeros((2, 2))
    items = [{"strokes": [p, p], "times": [np.array([0, 100.0]), np.array([9000, 9100.0])]}, {"strokes": [p], "times": [np.array([50, 150.0])]}]
    whole = 300 + ex.GAP_MS[1] + ex.MOVE_MS
    assert ex.one_clock(items, 1e9)[-1][-1, 2] == whole
    assert ex.one_clock(items, whole / 2)[-1][-1, 2] == round(whole / 2)
