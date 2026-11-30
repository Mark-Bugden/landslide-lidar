"""Crops of stored patches on the GPU (task I-03): the torch counterpart of `landslide.improve.dataset.crop`.

D1 stores 166 px patches; a model sees 150 px crops. `t_crop` takes each sample's window at its own offset and
re-planes the window channel (detr) over it by least squares, in float64, exactly as `dataset.crop` does in numpy
(`landslide.channels.detrend`'s closed form). The result is cast to the stored dtype (float16), so a model sees
float16 values in physical units, as D0's patches are stored, whatever the dataset.

`load_crops` copies the centre crops of a set of rows to the device (the evaluation and test sets). Rows of a
dataset whose stored size equals the crop (D0) are copied unchanged, with the replication's `rows_to_device`, so a
D0 evaluation set is bit for bit what the replication's training saw.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from landslide.channels import WINDOW_CHANNEL
from landslide.train import rows_to_device

#: Rows read from the memmap per chunk when loading crops (256 x 7 x 166 x 166 float16 = 99 MB).
LOAD_CHUNK = 256


def detr_index(names: Sequence[str]) -> int:
    """Index of the window channel (detr) in the channel list."""
    return list(names).index(WINDOW_CHANNEL)


def t_detrend(z: torch.Tensor) -> torch.Tensor:
    """z minus its least-squares plane over each (..., H, W) window, in float64 (`channels.detrend`'s formula)."""
    z = z.double()
    H, W = z.shape[-2:]
    u = torch.arange(W, dtype=torch.float64, device=z.device) - (W - 1) / 2.0
    v = (torch.arange(H, dtype=torch.float64, device=z.device) - (H - 1) / 2.0)[:, None]
    zc = z - z.mean(dim=(-2, -1), keepdim=True)
    a = (zc * u).sum(dim=(-2, -1), keepdim=True) / (H * float((u * u).sum()))
    b = (zc * v).sum(dim=(-2, -1), keepdim=True) / (W * float((v * v).sum()))
    return zc - a * u - b * v


def t_crop(x: torch.Tensor, off_r: int | torch.Tensor, off_c: int | torch.Tensor, px: int, k_detr: int,
           out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """The px x px window of each sample of x (B, C, S, S) at its offset, with channel `k_detr` re-planed over it.

    Offsets are ints (the same for every sample) or (B,) integer tensors. Every other channel is copied exactly.
    The result has dtype `out_dtype` (default: x's dtype); the re-planing itself runs in float64.
    """
    if x.ndim != 4 or x.shape[-1] != x.shape[-2]:
        raise ValueError(f"expected square samples (B, C, S, S), got shape {tuple(x.shape)}")
    b, c, s, _ = x.shape
    dtype = out_dtype or x.dtype
    if isinstance(off_r, int) and isinstance(off_c, int):
        if not (0 <= off_r <= s - px and 0 <= off_c <= s - px):
            raise ValueError(f"crop ({off_r}, {off_c}) of size {px} leaves the {s} x {s} patch")
        win = x[:, :, off_r:off_r + px, off_c:off_c + px]
    else:
        r = torch.as_tensor(off_r, device=x.device).long().expand(b)
        cc = torch.as_tensor(off_c, device=x.device).long().expand(b)
        if bool(((r < 0) | (r > s - px) | (cc < 0) | (cc > s - px)).any()):
            raise ValueError(f"a crop of size {px} leaves the {s} x {s} patch")
        ar = torch.arange(px, device=x.device)
        rows = (r[:, None] + ar)[:, None, :, None].expand(b, c, px, s)
        win = x.gather(2, rows)
        cols = (cc[:, None] + ar)[:, None, None, :].expand(b, c, px, px)
        win = win.gather(3, cols)
    out = win.to(dtype=dtype, copy=True)
    out[:, k_detr] = t_detrend(win[:, k_detr]).to(dtype)
    return out


def load_crops(data: np.ndarray | Path | str, rows: np.ndarray, px: int, k_detr: int,
               device: torch.device | str, chunk: int = LOAD_CHUNK) -> torch.Tensor:
    """The centre px x px crops of `rows` (in that order) as float16 on `device`.

    `data` is the stored (N, C, S, S) array or its .npy path. If S == px the rows are copied unchanged
    (`landslide.train.rows_to_device`); otherwise each crop is re-planed (`t_crop`). Non-finite values raise.
    """
    arr = np.load(Path(data), mmap_mode="r") if isinstance(data, (str, Path)) else data
    rows = np.asarray(rows, dtype=np.int64)
    s = int(arr.shape[-1])
    dev = torch.device(device)
    if s == px:
        return rows_to_device(arr, rows, dev)
    if (s - px) % 2:
        raise ValueError(f"stored size {s} and crop {px} differ by an odd number: no centre crop")
    off = (s - px) // 2
    out = torch.empty((len(rows), arr.shape[1], px, px), dtype=torch.float16, device=dev)
    order = np.argsort(rows, kind="stable")  # read in ascending row order, write back in the requested order
    # Finiteness is checked chunk by chunk: torch.isfinite of the whole set would hold about 3.5 times its size on
    # the device at once (10-12 GiB for an outer-test fold, I-06).
    for i in range(0, len(rows), chunk):
        sel = order[i:i + chunk]
        x = torch.from_numpy(np.ascontiguousarray(arr[rows[sel]], dtype=np.float16)).to(dev)
        if not torch.isfinite(x).all():
            raise ValueError(f"non-finite values in stored rows {rows[sel][0]}..{rows[sel][-1]}")
        xc = t_crop(x, off, off, px, k_detr, torch.float16)
        if not torch.isfinite(xc).all():
            raise ValueError(f"non-finite values (or float16 overflow) after cropping rows {rows[sel][0]}.."
                             f"{rows[sel][-1]}")
        out[torch.from_numpy(sel).to(dev)] = xc
    return out
