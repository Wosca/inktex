"""Copy a packed InkForge cache and redraw the composed rows with a dot or comma: the composers drew those marks far too large.

Row order, labels and every other row stay as they are; only the ink of the affected `composed` / `composed_v3` rows is replaced, using the
composers with fixed mark sizes (`SMALL_MARKS`) and symbol donors from the cache's own train split. The redrawn rows are marked in
`train/redrawn_mask.npy`. `orig_sample_indices.npy` still names the row's label in the source cache, but not its ink.

Start from a cache that still has the dot rows (`inkforge_data_v4_clean`, not `_v2`, which dropped them).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Sequence

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from inkforge.build_data_v3 import (  # noqa: E402
    COMPOSITION_TEMPLATES,
    _WORD_OPERATORS,
    PackedSplit,
    _compose_rows,
    _ink_digest,
    _load_donors,
)
from inkforge.dataset import (  # noqa: E402
    SMALL_MARKS,
    SOURCE_TO_ID,
    V3_COMPOSED_SOURCE_ID,
    _generate_composed_weak_structures,
    _normalize_donor_glyph,
    _usable_donor,
    unpack_points_to_strokes,
)
from inkforge.tokenizer import InkForgeTokenizer, tokenize_inkforge  # noqa: E402

COMPOSED_SOURCE_ID = SOURCE_TO_ID["composed"]
Ink = tuple[np.ndarray, np.ndarray]
# Ink digests of symbol donors that do not show their label (`\\forall` without its bar, `\\geq` drawn as `>`), found by viewing every donor used
BAD_DONORS: frozenset[bytes] = frozenset(bytes.fromhex(h) for h in """
04f7a994672ab402e9b29855570ec5b4 07ccb778b65bf9089a0926a401b3efcb 0903b8e445e0d0cef512bc99bb15b87d 0d1b0f959a6e70a62106179feeb9f7b4
0f3365e3317d96287004a8f79f884af6 16a172b36f3ee9fca6aac788848c48ef 1f193fd6cf00b533e3876fe901c33b1c 28398e03771fad4e4b292523eb8e3ab3
2fbfc4c1162108c27f4c52ce8a2b8d76 34b761402f8e2639ba8ca387db10c54d 3ec84a43acdb3d135d87cff1a9be8620 3f7f19bbda66f26b80fc170d420c5e27
4316f4fd390085a9a700f741f67106f9 484dfa1b4c3103d0755e3cf5b257a353 490a6a10aabf1e197eab5b5d85075fe6 56227d598eb4dc6dcca78dc106a2a2f6
57829a7c5234b63d445f6d1a5763b97d 5c6e3a39ee106d60e74c1d7b933ad34d 60a5d09257a683e934eb001e85cad6c5 667982ba0ee125a62c8f1da8b450784d
669ac0f785e79d4661bb625ed1984565 6cabdc8ae0e18947fac1d315e1e8cd58 761493f8aa5658eb649fe74a24ae1ccc 7eb5804f451e03f43da6ca9f66e5a8f4
81047381c6a5b3aaa964436b2280f8fa 81369db13b932ebeb2388761642212f9 851cd9310106caecb105b85b5c9f243b 8991f84e44a66ea1a3a40b02fa319737
8ae28484a2100139d19c69b7167ec96d 8bf4ad1de6bf6e18f68d1d7b5eb54f0a 8e124409f0aab86ad0b785a550503b92 90ea776ac0765b42b50fd404067d1dec
9c0598d71c92c8c37a1c1044a3cf8f5a a157e06371b859bc0a70f33fc228e6ed a160e425e2b007f5e34e84924543a48d a26f74a81bd37e2d40ce191838a328bf
a8e9b74e0eb0cf4de9e1276a90d3027a aed1216315f34fad3abe1476ad2462e1 b2dedc37d207fa786a606b886b338e75 b68412316c9ee5ddbbc0068eeec5a4da
b6ce05e9704f74dbc680cdfb49e10ae1 c2cfb8f9948c7dc47a048ac3456f3c7b c899b7ca7a8abe88ad8b5cc3040917a8 d237a8b72d4fd73a2d47b5cb289dc008
d401545fddf68f355571a87f89e8c9d3 dada9e3137a319da266a85e3838410bd e0d005786281ebf692810cde61ce97bf e5d6c79156370ae30222e9e135f51d85
e9bbd8b25905bfed2c119c079d03e253 fa38d2b668db3a6862014b1254f08f89
""".split())


def label_key(tokens: Sequence[str]) -> tuple[str, ...]:
    """Label without what differs between a composer template and its cached form: `\\max` / `max`, `^2` / `^{2}`, spaces."""
    out: list[str] = []
    for tok in tokens:
        if tok[1:] in _WORD_OPERATORS and tok.startswith("\\"):
            out.extend(tok[1:])
        elif tok not in ("{", "}", "<SPACE>", "<BOS>", "<EOS>"):
            out.append(tok)
    return tuple(out)


def affected_rows(train: PackedSplit, tokenizer: InkForgeTokenizer) -> dict[tuple[int, tuple[str, ...]], list[int]]:
    """Rows of both composers that contain a small mark, grouped by (source, label key)."""
    out: dict[tuple[int, tuple[str, ...]], list[int]] = defaultdict(list)
    marks = {tokenizer.token_to_id[t] for t in SMALL_MARKS if t in tokenizer.token_to_id}
    for source in (COMPOSED_SOURCE_ID, V3_COMPOSED_SOURCE_ID):
        for row in np.flatnonzero(train.sources == source):
            ids = train.label(row).tolist()
            if not marks.isdisjoint(ids):
                out[source, label_key([tokenizer.tokens[i] for i in ids])].append(int(row))
    return out


def _draw_v3(need: dict[tuple[str, ...], int], train: PackedSplit, tokenizer: InkForgeTokenizer, val_ink: set[bytes], meta: dict,
             rng: np.random.Generator) -> dict[tuple[str, ...], list[Ink]]:
    out: dict[tuple[str, ...], list[Ink]] = {k: [] for k in need}
    bank = _load_donors(train, tokenizer, rng, val_ink=val_ink | BAD_DONORS)
    for template in COMPOSITION_TEMPLATES:
        tokens = tokenize_inkforge(template)
        swap = {"x": "u", "y": "v"}
        keys = {label_key(tokens), label_key([swap.get(t, t) for t in tokens])} & need.keys()
        if not keys:
            continue
        # A template yields its variants in equal shares, so ask for twice the larger one
        count = 2 * max(need[k] for k in keys)
        for row in _compose_rows(bank, tokenizer, val_ink, count=count, max_points=int(meta["max_points"]), max_text_len=int(meta["max_text_len"]),
                                 rng=rng, templates=(template,)):
            key = label_key([tokenizer.tokens[i] for i in row.tokens])
            if key in out and len(out[key]) < need[key]:
                out[key].append((row.xy, row.pen))
    return out


def _v2_donor_bank(train: PackedSplit, tokenizer: InkForgeTokenizer, banned: set[bytes]) -> dict[str, list]:
    bank: dict[str, list] = defaultdict(list)
    donor_sources = [SOURCE_TO_ID[s] for s in ("hwrt", "detexify", "mw_symbols")]
    for row in np.flatnonzero((np.diff(train.token_offsets) == 3) & np.isin(train.sources, donor_sources)):
        tok = tokenizer.tokens[int(train.label(row)[1])]
        xy, pen = train.ink(row)
        if len(bank[tok]) < 80 and _usable_donor(tok, pen) and _ink_digest(xy, pen) not in banned:
            bank[tok].append(_normalize_donor_glyph(unpack_points_to_strokes(np.asarray(xy, dtype=np.float64), pen)))
    return bank


def _draw_v2(need: dict[tuple[str, ...], int], train: PackedSplit, tokenizer: InkForgeTokenizer, val_ink: set[bytes], meta: dict,
             seed: int, max_batches: int = 40) -> dict[tuple[str, ...], list[Ink]]:
    out: dict[tuple[str, ...], list[Ink]] = {k: [] for k in need}
    bank = _v2_donor_bank(train, tokenizer, val_ink | BAD_DONORS)
    # This composer picks formulas at random: draw until every label has enough
    for batch in range(max_batches):
        if all(len(out[k]) >= n for k, n in need.items()):
            break
        for ids, _writer, _source, xy, pen in _generate_composed_weak_structures(
            bank, tokenizer, count=10_000, spacing=float(meta["spacing"]), max_points=int(meta["max_points"]),
            max_text_len=int(meta["max_text_len"]), seed=seed + batch,
        ):
            key = label_key([tokenizer.tokens[i] for i in ids])
            if key in out and len(out[key]) < need[key] and _ink_digest(xy, pen) not in val_ink:
                out[key].append((xy, pen))
    return out


def redraw_cache(cache: Path, out_cache: Path, *, seed: int = 4242) -> dict[str, int]:
    stage = out_cache.with_name(out_cache.name + ".partial")
    for path in (out_cache, stage):
        if path.exists():
            raise SystemExit(f"{path} already exists; refusing to overwrite it.")
    t0 = time.perf_counter()
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    tokenizer = InkForgeTokenizer.load(cache / "tokenizer.json")
    train, val = PackedSplit(cache / "train"), PackedSplit(cache / "val")
    train.verify(len(tokenizer))
    val_ink = {_ink_digest(*val.ink(row)) for row in range(len(val))}

    groups = affected_rows(train, tokenizer)
    new_ink: dict[int, Ink] = {}
    for source in (COMPOSED_SOURCE_ID, V3_COMPOSED_SOURCE_ID):
        need = {key: len(rows) for (src, key), rows in groups.items() if src == source}
        if not need:
            continue
        drawn = (_draw_v2(need, train, tokenizer, val_ink, meta, seed) if source == COMPOSED_SOURCE_ID
                 else _draw_v3(need, train, tokenizer, val_ink, meta, np.random.default_rng(seed)))
        short = {" ".join(k): (len(drawn[k]), n) for k, n in need.items() if len(drawn[k]) < n}
        if short:
            raise ValueError(f"Could not redraw every row; (drawn, needed) per label: {short}")
        for key in need:
            new_ink.update(zip(groups[source, key], drawn[key]))
    print(f"[redraw] {len(new_ink):,} of {len(train):,} rows redrawn ({time.perf_counter() - t0:.1f}s)", flush=True)

    mask = np.zeros(len(train), dtype=np.uint8)
    lengths = np.diff(train.point_offsets).astype(np.int64)
    for row, (xy, _) in new_ink.items():
        mask[row], lengths[row] = 1, len(xy)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    xy_out, pen_out = np.empty((int(offsets[-1]), 2), dtype=train.xy.dtype), np.empty(int(offsets[-1]), dtype=train.pen.dtype)
    # Copy the stretches between redrawn rows in one go
    prev = 0
    for row in [*sorted(new_ink), len(train)]:
        src = slice(int(train.point_offsets[prev]), int(train.point_offsets[row]))
        dst = slice(int(offsets[prev]), int(offsets[row]))
        xy_out[dst], pen_out[dst] = train.xy[src], train.pen[src]
        if row < len(train):
            dst = slice(int(offsets[row]), int(offsets[row + 1]))
            xy_out[dst], pen_out[dst] = new_ink[row]
        prev = row + 1

    # Build next to the target and rename, so a failed run leaves no half-written cache under the final name
    shutil.copytree(cache, stage, ignore=shutil.ignore_patterns("points_xy.npy", "points_pen.npy", "pt_offsets.npy"))
    shutil.copytree(cache / "val", stage / "val", dirs_exist_ok=True)
    np.save(stage / "train" / "points_xy.npy", xy_out)
    np.save(stage / "train" / "points_pen.npy", pen_out)
    np.save(stage / "train" / "pt_offsets.npy", offsets.astype(train.point_offsets.dtype))
    np.save(stage / "train" / "redrawn_mask.npy", mask)
    counts = {meta["sources"][s]: int(mask[train.sources == s].sum()) for s in (COMPOSED_SOURCE_ID, V3_COMPOSED_SOURCE_ID)}
    meta.update({"redrawn_from": cache.name, "redrawn_small_mark_rows": counts, "redraw_seed": seed, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (stage / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    check = PackedSplit(stage / "train")
    check.verify(len(tokenizer))
    del check
    os.replace(stage, out_cache)
    print(f"[redraw] DONE in {time.perf_counter() - t0:.1f}s -> {out_cache} | {counts}", flush=True)
    return counts


def main(argv: Sequence[str] | None = None) -> None:
    root = Path(r"E:\math-recogniser-training")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=root / "inkforge_data_v4_clean")
    p.add_argument("--out-cache", type=Path, default=root / "inkforge_data_v4_clean_v3")
    p.add_argument("--seed", type=int, default=4242)
    args = p.parse_args(argv)
    redraw_cache(args.cache, args.out_cache, seed=args.seed)


if __name__ == "__main__":
    main()
