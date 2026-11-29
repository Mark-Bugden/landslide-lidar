"""ImageNet weights for the improvement phase's networks (task I-03): torchvision's `ResNet34_Weights.IMAGENET1K_V1`.

Mark approved the ResNet-34 file on 2026-11-29 (`docs/decisions/I-00.md` M3), under torchvision's terms as for the
brief's row 8. It is fetched like the replication's ResNet-18 file (`scripts/fetch_weights.py`): torchvision's own
downloader (which checks the sha256 prefix in the file name) with `TORCH_HOME = data/cache/torch`, so it lands where
`landslide.improve.model.weights_path` expects it. A fresh process with the network blocked then builds the network
from the file and runs a forward pass.

The record goes to `results/improve/weights.json` (no timestamps); the replication's `results/sources.json` is not
touched. The full sha256 must equal `configs/improve.json` `weights.<arch>.sha256`.

    uv run python scripts/fetch_weights_improve.py                 # resnet34: download if missing, check, record
    uv run python scripts/fetch_weights_improve.py --arch resnet18 # check the replication's file the same way
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from landslide.config import load_config
from landslide.improve.config import load_improve_config
from landslide.paths import Paths

OFFLINE_FLAG = "--offline-check"
MARKER = "OFFLINE_CHECK_RESULT "


def offline_check(arch: str) -> dict[str, Any]:
    """In this process: block the network, then build the network from the cached file and run it."""
    from landslide.preflight import block_network, network_blocked

    block_network()
    import torch

    from landslide.improve import model as M
    from landslide.model import conv1_from_rgb, load_state_dict_file

    base, icfg, paths = load_config(), load_improve_config(), Paths()
    path = M.weights_path(base, icfg, arch, paths)
    net = M.build(base, icfg, arch, path).eval()
    sd = load_state_dict_file(path)
    c = int(base["model"]["in_channels"])
    with torch.no_grad():
        out = net(torch.zeros(2, c, base["patch"]["px"], base["patch"]["px"]))
    own = net.state_dict()
    same = all(torch.equal(own[k], v) for k, v in sd.items() if k not in ("conv1.weight", "fc.weight", "fc.bias"))
    return {"network_blocked": network_blocked(), "loaded": True, "n_tensors_in_file": len(sd),
            "backbone_tensors_equal_file": bool(same), "conv1_shape": list(net.conv1.weight.shape),
            "conv1_from_rgb": bool(torch.equal(net.conv1.weight, conv1_from_rgb(sd["conv1.weight"], c))),
            "output_shape": list(out.shape), "output_finite": bool(torch.isfinite(out).all())}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    paths = Paths()
    os.environ["TORCH_HOME"] = str(paths.torch_home)  # before torch is imported
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="resnet34", help="network whose weights to fetch (default resnet34)")
    ap.add_argument(OFFLINE_FLAG, action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.offline_check:
        print(MARKER + json.dumps(offline_check(args.arch)))
        return 0

    from landslide.logs import get_logger, setup_logging
    from landslide.sheets import sha256_file

    setup_logging(paths.logs / "fetch_weights_improve.log")
    log = get_logger("fetch_weights_improve")
    import torch
    import torchvision

    from landslide.model import _HUB_HASH

    icfg = load_improve_config()
    entry = icfg["weights"].get(args.arch)
    if not isinstance(entry, dict):
        log.error("configs/improve.json has no weights entry for %s", args.arch)
        return 1
    weights = torchvision.models.get_model_weights(args.arch)["IMAGENET1K_V1"]
    name = Path(urlparse(weights.url).path).name
    if name != entry["file"]:
        log.error("torchvision names the file %s, the config %s", name, entry["file"])
        return 1
    hub = Path(torch.hub.get_dir())
    if hub.resolve() != (paths.torch_home / "hub").resolve():
        log.error("torch.hub dir is %s, expected %s", hub, paths.torch_home / "hub")
        return 1
    target = hub / "checkpoints" / name
    downloaded = False
    if not target.is_file():
        log.info("downloading %s (%s) through torchvision into %s", weights, weights.url, hub)
        weights.get_state_dict(progress=False, check_hash=True)
        downloaded = True
    if not target.is_file():
        log.error("torchvision did not write %s", target)
        return 1
    sha = sha256_file(target)
    m = _HUB_HASH.search(name)
    prefix_ok = bool(m and sha.startswith(m.group(1)))
    config_ok = sha == entry["sha256"]
    log.info("%s: %d bytes, sha256 %s (file-name prefix %s; config %s)", name, target.stat().st_size, sha,
             "ok" if prefix_ok else "MISMATCH", "ok" if config_ok else f"differs ({entry['sha256']})")

    env = {**os.environ, "TORCH_HOME": str(paths.torch_home), "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), OFFLINE_FLAG, "--arch", args.arch],
                          env=env, capture_output=True, text=True, encoding="utf-8")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARKER)]
    if proc.returncode != 0 or not lines:
        log.error("offline check failed (exit %d):\n%s\n%s", proc.returncode, proc.stdout, proc.stderr)
        return 1
    check = json.loads(lines[-1][len(MARKER):])
    log.info("offline check: %s", check)

    out = paths.root / "results" / "improve" / "weights.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"task": "I-03"}
    data[args.arch] = {
        "weights": f"{type(weights).__name__}.{weights.name}", "url": weights.url,
        "terms": "torchvision's terms (as the brief's row 8); approved by Mark on 2026-11-29 (I-00 M3)"
        if args.arch != "resnet18" else "the replication's file (brief row 8)",
        "file": target.relative_to(paths.data).as_posix(), "bytes": target.stat().st_size, "sha256": sha,
        "sha256_prefix_in_name_ok": prefix_ok, "sha256_equals_config": config_ok,
        "torchvision": torchvision.__version__, "offline_check": check,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    ok = prefix_ok and config_ok and check["network_blocked"] and check["backbone_tensors_equal_file"] \
        and check["conv1_from_rgb"] and check["output_finite"]
    if not config_ok:
        log.error("record sha256 %s in configs/improve.json weights.%s.sha256", sha, args.arch)
    log.info("weights %s%s; %s written", "OK" if ok else "FAILED", " (downloaded now)" if downloaded else "",
             out.relative_to(paths.root).as_posix())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
