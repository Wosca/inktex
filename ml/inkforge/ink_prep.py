"""CPU ink preparation (smoothing, raster strip, stroke chunks) in a small spawn-safe process pool.

Shared by the STaR/DPO judge and the InkTeX v3 pre-scorer. The pure-Python work costs ~55 ms a row and
keeps the GPU idle. Workers never touch CUDA or a model. Results come back in the caller's order.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from itertools import islice
import multiprocessing as mp
import os
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch

JUDGE_TIMES_SEED = 12345


def _init_worker() -> None:
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    torch.set_num_threads(1)


def _run_chunk(fn: Callable[[Any], Any], items: list[Any]) -> list[Any]:
    return [fn(item) for item in items]


class InkPrepPool:
    """Lazily started, reusable pool. `workers=0`, or fewer than `min_items` rows, means "stay in-process"."""

    def __init__(self, workers: int = 0, *, min_items: int = 32, chunk_items: int = 8) -> None:
        if workers < 0:
            raise ValueError("--prep-workers must be nonnegative")
        self.workers = workers
        self.min_items = min_items
        self.chunk_items = chunk_items
        self._executor: ProcessPoolExecutor | None = None

    def use_for(self, n_items: int) -> bool:
        return self.workers > 0 and n_items >= self.min_items

    def map(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> Iterator[Any]:
        """Yield `fn(item)` in order with at most `2 * workers + 1` chunks submitted but not yet consumed."""
        if self._executor is None:
            self._executor = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker)
        source = iter(items)
        pending: deque[Future] = deque()
        try:
            while True:
                while len(pending) <= 2 * self.workers and (chunk := list(islice(source, self.chunk_items))):
                    pending.append(self._executor.submit(_run_chunk, fn, chunk))
                if not pending:
                    return
                yield from pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> InkPrepPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def timing_draws(strokes: Sequence[np.ndarray]) -> int:
    """Uniform draws `synthesize_realistic_times` makes for these strokes after 2x Catmull-Rom smoothing.

    The serial judge feeds one generator through all rows. Knowing each row's draw count lets a worker jump
    to that row's position in the stream, so the pool reproduces the serial timestamps exactly.
    """
    draws = 2
    seen = False
    for st in strokes:
        n = len(st)
        if n == 0:
            continue
        if seen:
            draws += 2
        if n > 1:
            draws += 3 + (1 if n == 2 else 2 * (n - 1))
        seen = True
    return draws


def _times_generator(offset: int) -> np.random.Generator:
    rng = np.random.default_rng(JUDGE_TIMES_SEED)
    rng.bit_generator.advance(offset)
    return rng


def _chunk(strokes: Sequence[np.ndarray], times: Sequence[np.ndarray] | None) -> dict[str, Any]:
    from v2.ink_preprocess import InkPreprocessV2Config, chunk_ink_v2

    ch = chunk_ink_v2(strokes, times, InkPreprocessV2Config())
    v = max(ch.valid_chunks, 1)
    return {
        "chunk_points": ch.chunk_points[:v].copy(),
        "chunk_point_mask": ch.chunk_point_mask[:v].copy(),
        "chunk_meta": ch.chunk_meta[:v].copy(),
        "chunk_mask": ch.chunk_mask[:v].copy(),
        "coarsened": ch.coarsened,
    }


def prepare_judge_row(task: tuple[Sequence[np.ndarray], int, bool]) -> dict[str, Any] | None:
    """`(raw rollout strokes, times-stream offset, judge_v3)` -> numpy features, or None if the raster fails."""
    from inkforge.composer import smooth_strokes_catmull_rom, synthesize_realistic_times

    strokes, offset, judge_v3 = task
    smoothed = smooth_strokes_catmull_rom(strokes, subdivisions=2)
    rng = _times_generator(offset)
    times = synthesize_realistic_times(smoothed, rng)
    if rng.bit_generator.state["state"] != _times_generator(offset + timing_draws(strokes)).bit_generator.state["state"]:
        raise RuntimeError("timing_draws no longer matches synthesize_realistic_times")
    try:
        if judge_v3:
            from v3.eval_v3 import _row_vision as render_row
        else:
            from v2.eval_v2 import _prepare_row_vision as render_row
        image, width = render_row({"strokes": smoothed})
    except Exception:
        return None
    return {"image": image.numpy(), "image_width": width, **_chunk(smoothed, times)}


def prepare_score_row(task: tuple[Sequence[np.ndarray], Sequence[np.ndarray] | None]) -> dict[str, Any]:
    """`(strokes, times)` -> numpy features for the InkTeX v3 pre-scorer."""
    from v3.eval_v3 import _row_vision

    strokes, times = task
    image, width = _row_vision({"strokes": strokes})
    return {"image": image.numpy(), "image_width": width, **_chunk(strokes, times)}


def precomputed_sample(row_id: str, target: str, prepared: dict[str, Any]) -> dict[str, Any]:
    """Wrap worker output as the `precomputed` sample both InkTeX eval featurizers accept."""
    dummy = torch.zeros((2,), dtype=torch.long)
    return {
        "id": row_id, "source": "eval", "writer_id": None, "latex": target, "normalized_latex": target, "synthetic": False,
        **{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in prepared.items()},
        "l2r_tokens": dummy, "r2l_tokens": dummy,
    }
