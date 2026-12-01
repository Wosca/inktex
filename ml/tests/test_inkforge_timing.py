"""CPU coverage for learned pen timing."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkforge.timing import (  # noqa: E402
    KIND_DRAW,
    KIND_FIRST,
    KIND_LIFT,
    MAX_POINTS,
    N_FEATURES,
    InkTimingModel,
    _parse_timed_inkml,
    point_features,
    predict_times,
    resample,
    stroke_windows,
)

INKML = """<ink xmlns="http://www.w3.org/2003/InkML">
  <traceFormat>
    <channel name="X" type="decimal" />
    <channel name="Y" type="decimal" />
    <channel name="T" type="decimal" units="ms" />
  </traceFormat>
  <trace id="0">0 0 0.0, 10 0 20.0, 20 0 40.0</trace>
  <trace id="1">0 10 300.0, 0 20 330.0</trace>
</ink>"""


def test_parser_reads_traces_not_trace_format(tmp_path):
    path = tmp_path / "a.inkml"
    path.write_text(INKML, encoding="utf-8")

    strokes, times = _parse_timed_inkml(str(path))

    assert [len(s) for s in strokes] == [3, 2]
    assert times[1][0] == 300.0


def test_parser_rejects_time_running_backwards(tmp_path):
    path = tmp_path / "b.inkml"
    path.write_text(INKML.replace("300.0", "10.0").replace("330.0", "15.0"), encoding="utf-8")

    assert _parse_timed_inkml(str(path)) is None


def test_point_kinds_mark_first_point_and_pen_lifts():
    strokes = [np.array([[0.0, 0.0], [0.12, 0.0], [0.24, 0.0]]), np.array([[0.0, 1.0], [0.0, 1.12]])]

    feats, kinds = point_features(strokes)

    assert feats.shape == (5, N_FEATURES)
    assert kinds.tolist() == [KIND_FIRST, KIND_DRAW, KIND_DRAW, KIND_LIFT, KIND_DRAW]
    assert np.allclose(feats[3, 18:20], [-0.24, 1.0])


def test_windows_keep_strokes_whole_and_bounded():
    lengths = [300, 200, 100, 600, 5]

    windows = stroke_windows(lengths)

    assert windows == [(0, 2), (2, 3), (3, 4), (4, 5)]
    assert all(sum(lengths[a:b]) <= MAX_POINTS or b - a == 1 for a, b in windows)


def test_resample_interpolates_time_by_arc_length():
    strokes = [np.array([[0.0, 0.0], [1.2, 0.0]])]
    times = [np.array([0.0, 100.0])]

    rs, rt = resample(strokes, times)

    assert len(rs[0]) == 11
    assert np.allclose(np.diff(rt[0]), 10.0)


def test_predict_times_matches_input_shape_and_increases():
    torch.manual_seed(0)
    model = InkTimingModel(d_model=32, n_layers=1, n_heads=2, d_ff=64).eval()
    t = np.linspace(0, 2 * np.pi, 40)
    strokes = [
        np.stack([np.cos(t), np.sin(t)], axis=1) * 30 + 100,  # arbitrary pixel units
        np.empty((0, 2)),
        np.array([[200.0, 100.0]]),  # a dot
        np.array([[220.0, 80.0], [260.0, 140.0], [300.0, 80.0]]),
    ]

    times = predict_times(model, strokes, np.random.default_rng(0))

    assert [len(x) for x in times] == [len(s) for s in strokes]
    flat = np.concatenate([x for x in times if len(x)])
    assert flat[0] == 0.0
    assert np.all(np.diff(flat) >= 0)
    assert times[2][0] > times[0][-1]  # a pen lift takes time


def test_fixed_speed_scales_duration():
    torch.manual_seed(0)
    model = InkTimingModel(d_model=32, n_layers=1, n_heads=2, d_ff=64).eval()
    strokes = [np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]), np.array([[8.0, 0.0], [8.0, 5.0]])]

    slow = predict_times(model, strokes, np.random.default_rng(1), speed=1.0, noise=0.0)
    fast = predict_times(model, strokes, np.random.default_rng(1), speed=2.0, noise=0.0)

    assert np.isclose(fast[-1][-1] * 2.0, slow[-1][-1], rtol=1e-4)
