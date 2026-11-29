"""Streaming batches from the D1 memmap (task I-02; `configs/improve.json` `loader`).

D1 (about 21 GB of float16) fits neither on the GPU (12 GB) nor in RAM (16 GB), and a SATA SSD reads scattered
386 KB rows much more slowly than contiguous runs. So an epoch reads whole storage chunks:

1. **Order** (`epoch_sequence`, main thread, from the unit's generator): the epoch's rows (each training row once, or
   a weighted draw with repeats) are grouped by chunk (row // chunk_rows); the distinct chunks go in random order,
   `buffer_chunks` at a time, and the rows of each group are shuffled. `batches` cuts the sequence into batches and
   drops the last partial one. D1 is stored in random order within each outer fold, so a chunk is a random sample of
   its fold, and a group of chunks gives well-mixed batches.
2. **Reading** (`PrefetchReader`, one background thread): reads each needed chunk once, as one contiguous slice of
   the memmap, assembles the batches in order and hands them over through a bounded queue. A chunk is released
   once its last row has been used. No worker processes (Windows-safe).

The batches depend only on the order, never on thread timing, so a seeded run is deterministic.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np


def loader_params(icfg: Mapping[str, Any]) -> tuple[int, int, int]:
    """(chunk_rows, buffer_chunks, prefetch_batches) from the config's `loader` block."""
    lp = icfg["loader"]
    out = int(lp["chunk_rows"]), int(lp["buffer_chunks"]), int(lp["prefetch_batches"])
    if min(out) < 1:
        raise ValueError(f"loader values must be >= 1, got {out}")
    return out


def epoch_sequence(rows: np.ndarray, chunk_rows: int, buffer_chunks: int, rng: np.random.Generator) -> np.ndarray:
    """The epoch's rows (a multiset of row numbers) in read-local random order: chunks in random order, grouped
    `buffer_chunks` at a time, rows shuffled within each group. Every element of `rows` appears exactly once."""
    rows = np.asarray(rows, dtype=np.int64)
    if not rows.size:
        return rows
    chunk = rows // chunk_rows
    uniq = np.unique(chunk)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[rng.permutation(uniq.size)] = np.arange(uniq.size)
    group = rank[np.searchsorted(uniq, chunk)] // buffer_chunks
    key = rng.random(rows.size)
    return rows[np.lexsort((key, group))]


def batches(seq: np.ndarray, batch_size: int) -> np.ndarray:
    """(n_batches, batch_size) row numbers: the sequence cut into whole batches; the last partial batch is dropped."""
    n = len(seq) // batch_size
    return np.asarray(seq[:n * batch_size], dtype=np.int64).reshape(n, batch_size)


def read_rows(path: Path | str, rows: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Rows of the memmap in the given order, read in ascending row order (for locality). E.g. an evaluation set."""
    mm = np.load(path, mmap_mode="r")
    rows = np.asarray(rows, dtype=np.int64)
    res = out if out is not None else np.empty((rows.size, *mm.shape[1:]), dtype=mm.dtype)
    order = np.argsort(rows, kind="stable")
    for a in range(0, rows.size, 256):
        sel = order[a:a + 256]
        res[sel] = mm[rows[sel]]
    del mm
    return res


class PrefetchReader:
    """Iterates `(rows, x)` for each batch of `batch_rows` in order; `x` is float16 (B, *row shape).

    One background thread reads whole chunks of `chunk_rows` rows and keeps at most `prefetch` assembled batches
    ahead. Use as a context manager, or call `close()`; an error in the thread is raised in the consumer.
    """

    _DONE = object()

    def __init__(self, path: Path | str, batch_rows: np.ndarray, chunk_rows: int, prefetch: int = 8):
        self.path = Path(path)
        self.batch_rows = np.asarray(batch_rows, dtype=np.int64)
        if self.batch_rows.ndim != 2:
            raise ValueError("batch_rows must be (n_batches, batch_size)")
        self.chunk_rows = int(chunk_rows)
        self.q: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch)))
        self.stop = threading.Event()
        self.max_live_chunks = 0
        self.chunks_read = 0
        self.thread: threading.Thread | None = None

    def _put(self, item: Any) -> bool:
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _work(self) -> None:
        try:
            mm = np.load(self.path, mmap_mode="r")
            n_total = mm.shape[0]
            chunk_of = self.batch_rows // self.chunk_rows
            remaining: dict[int, int] = {}
            for c in chunk_of.ravel().tolist():
                remaining[c] = remaining.get(c, 0) + 1
            live: dict[int, np.ndarray] = {}
            for b in range(len(self.batch_rows)):
                if self.stop.is_set():
                    return
                rows = self.batch_rows[b]
                x = np.empty((rows.size, *mm.shape[1:]), dtype=mm.dtype)
                for j, (r, c) in enumerate(zip(rows.tolist(), chunk_of[b].tolist())):
                    data = live.get(c)
                    if data is None:
                        a = c * self.chunk_rows
                        data = np.array(mm[a:min(a + self.chunk_rows, n_total)])
                        live[c] = data
                        self.chunks_read += 1
                        self.max_live_chunks = max(self.max_live_chunks, len(live))
                    x[j] = data[r - c * self.chunk_rows]
                    remaining[c] -= 1
                    if remaining[c] == 0:
                        del live[c]
                if not self._put((rows, x)):
                    return
            del mm
            self._put(self._DONE)
        except BaseException as e:  # noqa: BLE001 - handed to the consumer
            self._put(e)

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        if self.thread is not None:
            raise RuntimeError("a PrefetchReader can be iterated once")
        self.thread = threading.Thread(target=self._work, name="d1-prefetch", daemon=True)
        self.thread.start()
        while True:
            item = self.q.get()
            if item is self._DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=10)

    def __enter__(self) -> PrefetchReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
