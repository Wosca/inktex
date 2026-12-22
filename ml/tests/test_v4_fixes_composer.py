"""Dots and commas of the InkForge composers keep their size, and a cache can be repaired without touching its other rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from inkforge import build_data_v3 as b3
from inkforge import dataset as ds
from inkforge import redraw_small_marks as rd
from inkforge.tokenizer import InkForgeTokenizer

FLAT = [np.array([[0.0, 0.0], [1.0, 0.0]])]
TALL = [np.array([[0.3, 0.0], [0.0, 1.0]])]
DOTS = [np.array([[x, 0.0], [x + 0.01, 0.01]]) for x in (0.0, 1.0, 2.0)]
LETTER = [np.array([[0.0, 0.0], [0.6, 1.0]]), np.array([[0.6, 0.0], [0.0, 1.0]])]
DONORS = {r"\cdot": FLAT, ",": TALL, r"\ldots": DOTS}


def _pen(n_strokes: int) -> np.ndarray:
    return np.array([0, 1] * n_strokes, dtype=np.uint8)


@pytest.mark.parametrize(("tok", "strokes"), [(r"\cdot", 1), (",", 1), (".", 1), (r"\ldots", 3)])
def test_donors_with_another_stroke_count_are_rejected(tok: str, strokes: int) -> None:
    assert ds._usable_donor(tok, _pen(strokes))
    assert not ds._usable_donor(tok, _pen(2))
    assert ds._usable_donor("=", _pen(2)) and ds._usable_donor("x", _pen(1))


@pytest.mark.parametrize("tok", [r"\cdot", ",", r"\ldots"])
@pytest.mark.parametrize("scale", [1.0, 0.6])
def test_linear_layout_draws_marks_at_mark_size(tok: str, scale: float) -> None:
    bank = {tok: [ds._normalize_donor_glyph(DONORS[tok])], "x": [ds._normalize_donor_glyph(LETTER)]}
    strokes, *_ = ds._layout_linear_tokens(["x", tok, "x"], bank, np.random.default_rng(0), scale=scale)
    mark = np.concatenate(strokes[2:-2])
    w, h, centre = ds.SMALL_MARKS[tok]
    assert np.ptp(mark, axis=0).max() <= 1.1 * max(w, h) * scale
    assert np.ptp(mark[:, 1]) <= 1.1 * max(h, 0.05) * scale
    assert abs((mark[:, 1].min() + mark[:, 1].max()) / 2 - centre * scale) < 0.13 * scale
    # it stays between its neighbours
    assert np.concatenate(strokes[:2])[:, 0].max() < mark[:, 0].min() and mark[:, 0].max() < np.concatenate(strokes[-2:])[:, 0].min()


@pytest.mark.parametrize("tok", [r"\cdot", ",", r"\ldots"])
def test_v3_layout_draws_marks_at_mark_size(tok: str) -> None:
    bank = {t: b3._pack_donors([ds._normalize_donor_glyph(s)]) for t, s in {tok: DONORS[tok], "x": LETTER}.items()}
    box = b3.Layout(["x", tok, "x"], bank).sequence()
    g = box.glyphs[1]
    w, h, centre = ds.SMALL_MARKS[tok]
    assert (g.symbol, g.width, g.height) == (tok, w, h)
    assert g.y + g.height / 2 == pytest.approx(centre - 1.0)  # this composer puts the baseline at 0
    assert box.glyphs[0].x + box.glyphs[0].width < g.x and g.x + g.width < box.glyphs[2].x


def test_marks_are_small_and_sit_on_the_right_height() -> None:
    """Absolute bounds: the layout tests above only compare with the table itself."""
    for tok in (r"\cdot", "."):
        assert max(ds.SMALL_MARKS[tok][:2]) < 0.1
    assert 0.4 < ds.SMALL_MARKS[r"\cdot"][2] < 0.65
    comma = ds.SMALL_MARKS[","]
    assert 0.2 < comma[1] < 0.45 and 0.9 < comma[2] < 1.15
    assert ds.SMALL_MARKS[r"\ldots"][1] < 0.15 and ds.SMALL_MARKS[r"\ldots"][2] > 0.9
    bank = {t: b3._pack_donors([ds._normalize_donor_glyph(g)]) for t, g in {r"\ldots": DOTS, "m": LETTER}.items()}
    m, dots = b3.Layout(["m", r"\ldots"], bank).sequence().glyphs
    assert dots.x - (m.x + m.width) > 0.25  # the first dot must not touch the letter


def test_other_glyphs_keep_their_size_and_place() -> None:
    plus = [np.array([[0.0, 0.5], [1.0, 0.5]]), np.array([[0.5, 0.0], [0.5, 1.0]])]
    equals = [np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 0.5], [1.0, 0.5]])]
    glyphs = {"x": LETTER, "+": plus, "=": equals, r"\cdot": FLAT}
    bank = {t: [ds._normalize_donor_glyph(g)] for t, g in glyphs.items()}
    strokes, *_ = ds._layout_linear_tokens(["x", "+", "=", r"\cdot", "x"], bank, np.random.default_rng(0))
    x, add, eq, end = (np.concatenate(strokes[i:j]) for i, j in ((0, 2), (2, 4), (4, 6), (7, 9)))
    for ink, height in ((x, 1.0), (add, 1.0), (eq, 0.5 / 0.5), (end, 1.0)):
        assert np.ptp(ink[:, 1]) == pytest.approx(height, abs=0.09)
        assert (ink[:, 1].min() + ink[:, 1].max()) / 2 == pytest.approx(0.5, abs=0.09)
    assert 0.1 < end[:, 0].min() - strokes[6][:, 0].max() < 0.3  # a mark advances by its own width, not by a letter's
    v3_bank = {t: b3._pack_donors([ds._normalize_donor_glyph(g)]) for t, g in glyphs.items()}
    boxes = [b3.Layout([t], v3_bank).sequence().glyphs[0] for t in ("x", "+", "=")]
    assert [(round(g.y, 3), round(g.height, 3)) for g in boxes] == [(-0.73, 0.73), (-0.82, 0.76), (-0.63, 0.38)]


def test_label_key_matches_template_and_cached_spelling() -> None:
    assert rd.label_key(list("max(a,b)")) == rd.label_key([r"\max", *"(a,b)"])
    assert rd.label_key(["e", "^", "2"]) == rd.label_key(["e", "^", "{", "2", "}"])
    assert rd.label_key(["x", "_", "2"]) != rd.label_key(["x", "^", "2"])


def _write_cache(root: Path) -> list[tuple[str, int]]:
    """A small cache: donors for the formulas of both composers, the broken rows, and rows that must not change."""
    cdot, forall = r"\vec{u}\cdot\vec{v}=0", r"\hat{x}\cdot\bar{y}+\tilde{\phi}\equiv0"
    labels = [("max(a,b)", 10), (cdot, 7), ("x", 0), ("max(a,b)", 10), ("a,b", 0), (forall, 10), (cdot, 7)]
    glyphs = {t: LETTER for t in [*"maxbuv0(PrABXYRistnyzkcopq+)123456789", r"\cap", r"\cup"]}
    glyphs.update({t: [np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 0.5], [1.0, 0.5]])] for t in ["="]})
    glyphs.update({t: LETTER for t in (r"\hat", r"\overline", r"\tilde", r"\phi", r"\equiv")})
    glyphs.update({r"\cdot": FLAT, ",": TALL})
    rows = labels + [(t, 3) for t in glyphs]
    tok = InkForgeTokenizer.build([t for t, _ in rows] * 10, min_frequency=1, max_vocab=600)
    for split, part in (("train", rows), ("val", [("x", 0)])):
        recs = []
        for i, (label, source) in enumerate(part):
            strokes = glyphs[label] if source == 3 else [np.array([[0.0, 0.0], [1.0 + i, 0.5]]), np.array([[0.0, 1.0], [1.0, 1.0 + i]])]
            xy = np.concatenate(strokes).astype(np.float16)
            recs.append((tok.encode(label, max_len=160), "", source, xy, _pen(len(strokes))))
        ds._write_packed_split(root / split, recs)
    tok.save(root / "tokenizer.json")
    sources = [*ds.SOURCE_NAMES, "source_8", "real_alias", "composed_v3"]
    (root / "meta.json").write_text(json.dumps({"sources": sources, "spacing": 0.12, "max_points": 512, "max_text_len": 160, "train_samples": len(rows)}), encoding="utf-8")
    return rows


def test_redraw_changes_only_the_affected_rows(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    rows = _write_cache(src)
    before = {p.relative_to(src): p.read_bytes() for p in src.rglob("*") if p.is_file()}
    assert rd.redraw_cache(src, out, seed=1) == {"composed": 2, "composed_v3": 3}
    assert {p.relative_to(src): p.read_bytes() for p in src.rglob("*") if p.is_file()} == before

    old, new = b3.PackedSplit(src / "train"), b3.PackedSplit(out / "train")
    redrawn = np.load(out / "train" / "redrawn_mask.npy")
    assert np.flatnonzero(redrawn).tolist() == [0, 1, 3, 5, 6]  # not the human comma row
    for name in ("tokens", "tok_offsets", "source_ids", "writer_ids"):
        assert (out / "train" / f"{name}.npy").read_bytes() == before[Path("train") / f"{name}.npy"]
    for row in range(len(rows)):
        same = np.array_equal(old.ink(row)[0], new.ink(row)[0]) and np.array_equal(old.ink(row)[1], new.ink(row)[1])
        assert same == (not redrawn[row])
    assert not np.array_equal(new.ink(0)[0], new.ink(3)[0])
    # 5 letters and 2 parentheses of two strokes, 1 comma: the pen states are drawn too, not only the points
    assert [int((new.ink(row)[1] == 1).sum()) for row in (0, 3)] == [15, 15]
    assert len(new.ink(0)[1]) >= 30
    for p in (src / "val").iterdir():
        assert (out / "val" / p.name).read_bytes() == p.read_bytes()

    with pytest.raises(SystemExit, match="already exists"):
        rd.redraw_cache(src, out)


def test_redraw_fails_without_writing_when_a_label_cannot_be_drawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    src.mkdir()
    _write_cache(src)
    monkeypatch.setattr(rd, "COMPOSITION_TEMPLATES", ())
    with pytest.raises(ValueError, match="Could not redraw every row"):
        rd.redraw_cache(src, tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src"]


def test_v3_donors_prefer_clean_marks_but_fall_back(tmp_path: Path) -> None:
    tok = InkForgeTokenizer.build([",", "x"] * 10, min_frequency=1, max_vocab=600)
    xy = np.array([[0, 0], [0.1, 1], [0.5, 0], [0.5, 1]], dtype=np.float16)
    odd, clean = (tok.encode(","), "", 3, xy, _pen(2)), (tok.encode(","), "", 3, xy[:2], _pen(1))
    for name, recs, strokes in (("odd", [odd], 2), ("both", [odd, clean, odd], 1)):
        ds._write_packed_split(tmp_path / name, recs)
        bank = b3._load_donors(b3.PackedSplit(tmp_path / name), tok, np.random.default_rng(0))
        assert bank[","].pen.shape[0] == 1 and int((bank[","].pen == 1).sum()) == strokes


def test_redraw_never_uses_validation_or_bad_donors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    src.mkdir()
    _write_cache(src)
    train, tok = b3.PackedSplit(src / "train"), InkForgeTokenizer.load(src / "tokenizer.json")
    row = next(i for i in range(len(train)) if train.sources[i] == 3 and tok.decode(train.label(i).tolist()) == ",")
    comma = b3._ink_digest(*train.ink(row))
    assert rd._v2_donor_bank(train, tok, set())[","] and not rd._v2_donor_bank(train, tok, {comma})[","]
    # the only comma donor is banned: the redraw must stop instead of using it
    monkeypatch.setattr(rd, "BAD_DONORS", frozenset({comma}))
    with pytest.raises(ValueError):
        rd.redraw_cache(src, tmp_path / "out")
    monkeypatch.undo()
    # the same when that ink is in validation
    np.save(src / "val" / "points_xy.npy", train.ink(row)[0])
    np.save(src / "val" / "points_pen.npy", train.ink(row)[1])
    np.save(src / "val" / "pt_offsets.npy", np.array([0, len(train.ink(row)[1])]))
    with pytest.raises(ValueError):
        rd.redraw_cache(src, tmp_path / "out")


def test_redraw_stops_at_once_on_a_leftover_partial_cache(tmp_path: Path) -> None:
    (tmp_path / "out.partial").mkdir()
    with pytest.raises(SystemExit, match="partial already exists"):
        rd.redraw_cache(tmp_path / "missing", tmp_path / "out")
