"""The networks of the improvement phase (task I-03): ResNet-18 or ResNet-34, with optional dropout before the head.

The model is the replication's (`landslide.model.build_model`: torchvision ImageNet weights from a local file, conv1
= mean of the RGB filters replicated over the 7 channels x 3/7, a single-logit float32 head), built from an
in-memory copy of the replication config whose `model.arch` and `sources.weights` name the recipe's network
(`arch_config`). The config file itself is never changed.

**Head dropout** (W1, A2) is a forward pre-hook on the head: in training mode it applies dropout to the head's
input, in float32. The state dict is unchanged (so `landslide.model.load_checkpoint` reloads any configuration's
weights), and no hook is added when the probability is 0, so R0's network is the replication's exactly.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from landslide.model import build_model, imagenet_weights_path, load_checkpoint
from landslide.paths import Paths


def arch_config(base: Mapping[str, Any], icfg: Mapping[str, Any], arch: str) -> dict[str, Any]:
    """The replication config with `model.arch` = arch and `sources.weights` = the improve config's weights entry.

    In memory only. For the replication's own network (resnet18) the entry must equal the replication config's.
    """
    weights = icfg["weights"]
    if arch not in weights or not isinstance(weights[arch], Mapping):
        raise KeyError(f"no weights entry for arch {arch!r} in the improve config")
    entry = {"file": str(weights[arch]["file"]), "sha256": str(weights[arch]["sha256"])}
    cfg = copy.deepcopy(dict(base))
    if arch == base["model"]["arch"] and entry != {k: base["sources"]["weights"][k] for k in ("file", "sha256")}:
        raise ValueError(f"the improve config's {arch} weights differ from the replication config's")
    cfg["model"]["arch"] = arch
    cfg["sources"]["weights"] = {**cfg["sources"]["weights"], **entry}
    return cfg


def weights_path(base: Mapping[str, Any], icfg: Mapping[str, Any], arch: str, paths: Paths) -> Path:
    """Where torchvision caches the ImageNet weights of `arch` under `paths.torch_home` (checked against the file
    name torchvision gives them)."""
    return imagenet_weights_path(arch_config(base, icfg, arch), paths)


def _head_dropout(module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    x = args[0]
    return (F.dropout(x.float(), module.dropout_p, module.training),) + args[1:]


def add_head_dropout(net: nn.Module, p: float) -> nn.Module:
    """Dropout with probability p on the head's input, in training mode only. p = 0 leaves the network as it is."""
    p = float(p)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"head dropout must be in [0, 1), got {p}")
    if p > 0.0:
        net.fc.dropout_p = p
        net.fc.register_forward_pre_hook(_head_dropout)
    return net


def build(base: Mapping[str, Any], icfg: Mapping[str, Any], arch: str, weights: Path | str | None,
          head_dropout: float = 0.0) -> nn.Module:
    """The recipe's network (`build_model` on `arch_config`), with head dropout if p > 0. Random draws (the head's
    initialisation) come from torch's global generator, as in the replication."""
    return add_head_dropout(build_model(arch_config(base, icfg, arch), weights), head_dropout)


def load(path: Path | str, base: Mapping[str, Any], icfg: Mapping[str, Any],
         map_location: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Reload a `best.pt` written by `landslide.improve.train` (eval mode; dropout plays no part in evaluation)."""
    info = torch.load(Path(path), map_location="cpu", weights_only=True)
    arch = str(info["arch"])
    return load_checkpoint(path, arch_config(base, icfg, arch), map_location=map_location)
