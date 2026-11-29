"""Tests for `landslide.improve.stream`: the read-local epoch order, batching, the prefetch reader (exact batches,
bounded memory, one read per chunk, early close, errors) and `read_rows`."""

from __future__ import annotations

import numpy as np
import pytest

from landslide.improve import stream as ST
from landslide.improve.config import load_improve_config


@pytest.fixture()
def store(tmp_path):
    """A small memmap whose row i is filled with the value i (exact in float16 up to 2048)."""
    path = tmp_path / "p.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(500, 2, 3, 3))
    mm[:] = np.arange(500, dtype=np.float16)[:, None, None, None]
    mm.flush()
    del mm
    return path


def test_loader_params_from_config():
    assert ST.loader_params(load_improve_config()) == (32, 64, 8)


def test_epoch_sequence_is_a_local_permutation():
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(5000, size=3000, replace=False))
    seq = ST.epoch_sequence(rows, chunk_rows=32, buffer_chunks=4, rng=np.random.default_rng(1))
    assert np.array_equal(np.sort(seq), rows)
    assert np.array_equal(seq, ST.epoch_sequence(rows, 32, 4, np.random.default_rng(1)))
    assert not np.array_equal(seq, ST.epoch_sequence(rows, 32, 4, np.random.default_rng(2)))
    # The sequence falls into consecutive groups of at most 4 chunks each, every chunk in one group.
    chunks = seq // 32
    seen: set[int] = set()
    group: set[int] = set()
    for ch in chunks.tolist():
        if ch not in group:
            if len(group) == 4:
                seen |= group
                group = set()
            assert ch not in seen, "a chunk appears in two groups"
            group.add(ch)


def test_epoch_sequence_keeps_repeats():
    rows = np.array([5, 5, 5, 40, 41, 100, 5])
    seq = ST.epoch_sequence(rows, 16, 2, np.random.default_rng(0))
    assert sorted(seq.tolist()) == sorted(rows.tolist())


def test_batches_drop_the_last_partial_batch():
    b = ST.batches(np.arange(10), 3)
    assert b.shape == (3, 3) and b.ravel().tolist() == list(range(9))


def test_prefetch_reader_gives_exact_batches(store):
    rows = np.random.default_rng(3).choice(500, size=400, replace=False)
    seq = ST.epoch_sequence(rows, 16, 3, np.random.default_rng(4))
    bt = ST.batches(seq, 32)
    got = []
    with ST.PrefetchReader(store, bt, chunk_rows=16, prefetch=2) as rd:
        for r, x in rd:
            assert x.shape == (32, 2, 3, 3) and x.dtype == np.float16
            assert np.array_equal(x[:, 0, 0, 0].astype(np.int64), r)
            got.append(r)
        assert rd.max_live_chunks <= 2 * 3 + 2          # about two groups of chunks live at once
        assert rd.chunks_read == len(np.unique(bt // 16))   # every chunk read once
    assert np.array_equal(np.concatenate(got), bt.ravel())


def test_prefetch_reader_close_early_and_errors(store, tmp_path):
    bt = ST.batches(np.arange(480), 16)
    rd = ST.PrefetchReader(store, bt, chunk_rows=16, prefetch=1)
    it = iter(rd)
    next(it)
    rd.close()
    assert not rd.thread.is_alive()
    with pytest.raises(FileNotFoundError):
        for _ in ST.PrefetchReader(tmp_path / "missing.npy", bt, chunk_rows=16):
            pass
    rd2 = ST.PrefetchReader(store, bt, 16)
    list(rd2)
    with pytest.raises(RuntimeError):
        list(rd2)


def test_read_rows(store):
    rows = np.array([499, 3, 250, 3])
    x = ST.read_rows(store, rows)
    assert x[:, 0, 0, 0].astype(np.int64).tolist() == rows.tolist()
