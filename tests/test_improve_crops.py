"""Tests for `landslide.improve.crops`: the torch crop and re-planing against the numpy reference
(`landslide.improve.dataset.crop`), per-sample offsets, and `load_crops` (centre crops; D0-sized rows unchanged)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from landslide.channels import detrend
from landslide.config import load_config
from landslide.improve import crops as C
from landslide.improve.dataset import crop as np_crop
from landslide.train import rows_to_device

NAMES = list(load_config()["channels"])
K = C.detr_index(NAMES)
S, PX = 48, 32


def stored(n: int, seed: int = 0) -> np.ndarray:
    """Stored float16 patches: smooth-ish random fields with a tilted plane in detr, as D1 holds them."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(NAMES), S, S)) * 2 + 5
    yy, xx = np.mgrid[0:S, 0:S]
    x[:, K] += 0.3 * xx - 0.2 * yy + rng.normal(size=(n, 1, 1)) * 10
    return x.astype(np.float16)


def test_detr_index():
    assert NAMES[K] == "detr"


def test_t_detrend_equals_numpy():
    z = np.random.default_rng(1).normal(size=(3, 17, 17)) * 50
    np.testing.assert_allclose(C.t_detrend(torch.from_numpy(z)).numpy(), detrend(z), rtol=0, atol=1e-9)


@pytest.mark.parametrize("off", [(0, 0), (8, 8), (16, 3), (5, 16)])
def test_t_crop_equals_numpy_crop(off):
    x = stored(4)
    got64 = C.t_crop(torch.from_numpy(x), *off, PX, K, torch.float64).numpy()
    for i in range(len(x)):
        ref = np_crop(x[i], off[0], off[1], PX, NAMES)
        np.testing.assert_allclose(got64[i], ref, rtol=0, atol=1e-9)
        # every channel but detr is copied exactly
        keep = [c for c in range(len(NAMES)) if c != K]
        assert np.array_equal(got64[i, keep], x[i, keep, off[0]:off[0] + PX, off[1]:off[1] + PX].astype(np.float64))
    # cast to float16 like the stored data: equal to the numpy crop cast the same way, up to one float16 step
    got16 = C.t_crop(torch.from_numpy(x), *off, PX, K).numpy()
    assert got16.dtype == np.float16
    ref16 = np.stack([np_crop(x[i], off[0], off[1], PX, NAMES) for i in range(len(x))]).astype(np.float16)
    diff = np.abs(got16.astype(np.float64) - ref16.astype(np.float64))
    ulp = np.spacing(np.abs(ref16)).astype(np.float64)
    assert (diff <= ulp).all() and (got16 == ref16).mean() > 0.999


def test_per_sample_offsets_match_single_crops():
    x = torch.from_numpy(stored(6, seed=2))
    r = torch.tensor([0, 3, 8, 16, 11, 8])
    c = torch.tensor([16, 0, 8, 2, 9, 7])
    got = C.t_crop(x, r, c, PX, K, torch.float64)
    for i in range(len(x)):
        one = C.t_crop(x[i:i + 1], int(r[i]), int(c[i]), PX, K, torch.float64)
        assert torch.equal(got[i], one[0])


def test_crop_outside_raises():
    x = torch.from_numpy(stored(2))
    with pytest.raises(ValueError):
        C.t_crop(x, 17, 0, PX, K)
    with pytest.raises(ValueError):
        C.t_crop(x, torch.tensor([0, -1]), torch.tensor([0, 0]), PX, K)


def test_load_crops_centre_in_requested_order(tmp_path):
    x = stored(20, seed=3)
    path = tmp_path / "p.npy"
    np.save(path, x)
    rows = np.array([7, 2, 19, 2, 0])
    got = C.load_crops(path, rows, PX, K, "cpu", chunk=2)
    assert got.dtype == torch.float16 and got.shape == (5, len(NAMES), PX, PX)
    off = (S - PX) // 2
    ref = C.t_crop(torch.from_numpy(x[rows]), off, off, PX, K)
    assert torch.equal(got, ref)


def test_load_crops_leaves_d0_sized_rows_unchanged():
    x = stored(10, seed=4)[:, :, :PX, :PX].copy()
    rows = np.array([3, 1, 4])
    got = C.load_crops(x, rows, PX, K, "cpu")
    assert torch.equal(got, rows_to_device(x, rows, torch.device("cpu")))
    assert torch.equal(got, torch.from_numpy(x[rows]))


def test_load_crops_rejects_non_finite():
    x = stored(4)
    x[2, 0, 10, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        C.load_crops(x, np.arange(4), PX, K, "cpu")


def test_load_crops_rejects_float16_overflow_after_cropping():
    x = stored(4)
    x[3, K] = -65000.0  # detr: one spike of +65000 in a flat -65000 window re-planes to about +130000 (> 65504)
    x[3, K, S // 2, S // 2] = 65000.0
    with pytest.raises(ValueError, match=r"overflow\) after cropping rows 2\.\.3"):  # checked chunk by chunk
        C.load_crops(x, np.arange(4), PX, K, "cpu", chunk=2)
