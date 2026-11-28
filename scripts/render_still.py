"""Render the demo stub's still: a hillshade of one 3 x 3 km square of DMR 5G (task P1-15, docs/PLAN_STUB.md).

The square is axis-aligned, on the native 2 m lattice and wholly inside one of the 20 reserved stage-2 sheets, so
the image draws no sheet outline (BRIEF.md "Constraints"). The image is DMR 5G only (ČÚZK, CC BY 4.0): no register
polygons, no sheet geometry, no geology or susceptibility. The sheet polygon is read only to check that the square
lies inside it, and the script refuses a square that doesn't, that is off the lattice or that has an invalid cell.

The defaults reproduce the committed still. The square was chosen for illustration. The PNG goes to a path outside
`demo/`; `make_stills.py` (site contract, appendix) turns it into the bundle's `static.webp`, `thumb.webp` and
`og.jpg`.

    uv run python scripts/render_still.py <out.png> [--sheet 24-44-17 --xmin X --ymax Y]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from PIL import Image

from landslide.config import load_config
from landslide.dtm import extract_block, read_dtm, xy_corner
from landslide.paths import REPO_ROOT, Paths
from landslide.splits import stage2_sheets

#: The square shown in the stub (EPSG:5514, top-left corner on the native lattice), chosen for illustration from
#: the reserved flysch sheets.
SHEET = "24-44-17"
XMIN, YMAX = -565_999.6, -1_176_000.12
SIZE_M = 3000.0

#: Light from the north-west, 45 degrees up: the usual hillshade.
AZIMUTH_DEG, ALTITUDE_DEG = 315.0, 45.0
#: The shade is stretched linearly from these percentiles to black and white, for contrast at thumbnail size.
STRETCH_PCT = (1.0, 99.0)


def hillshade(z: np.ndarray, cell: float, azimuth_deg: float = AZIMUTH_DEG,
              altitude_deg: float = ALTITUDE_DEG) -> np.ndarray:
    """Lambertian hillshade in [0, 1] of the interior of `z` (one pixel is lost on each side), with Horn's gradient.

    Rows run south and columns east; the azimuth is clockwise from north.
    """
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dz_east = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * cell)
    dz_north = ((a + 2 * b + c) - (g + 2 * h + i)) / (8 * cell)
    az, alt = math.radians(azimuth_deg), math.radians(altitude_deg)
    light = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
    shade = (-dz_east * light[0] - dz_north * light[1] + light[2]) / np.sqrt(dz_east ** 2 + dz_north ** 2 + 1)
    return np.clip(shade, 0.0, 1.0)


def render(sheet: str, xmin: float, ymax: float, size_m: float, out: Path) -> dict[str, float]:
    """Check the square, then write its hillshade to `out` as an 8-bit greyscale PNG, one pixel per DTM cell."""
    cfg = load_config()
    paths = Paths()
    reserved = {s for group in stage2_sheets(cfg).values() for s in group}
    if sheet not in reserved:
        raise SystemExit(f"{sheet} is not one of the 20 reserved stage-2 sheets")

    sheets = gpd.read_parquet(paths.sheets_parquet)
    geom = sheets.loc[sheets["sheet"] == sheet, "geometry"].item()
    square = shapely.box(xmin, ymax - size_m, xmin + size_m, ymax)
    if not geom.covers(square):
        raise SystemExit(f"the square is not wholly inside sheet {sheet}")

    dtm = read_dtm(paths.dtm(sheet), cfg)
    cell = float(cfg["dtm"]["cell_m"])
    n = round(size_m / cell)
    if not math.isclose(n * cell, size_m):
        raise SystemExit(f"{size_m} m is not a whole number of {cell} m cells")
    r0, c0 = (int(v) for v in xy_corner(dtm.transform, xmin, ymax))
    z = extract_block(dtm.z, r0 - 1, c0 - 1, r0 + n + 1, c0 + n + 1)  # one cell of margin for the gradient
    if not np.isfinite(z).all():
        raise SystemExit("the square (or its one-cell margin) has invalid DTM cells")

    shade = hillshade(z, cell)
    lo, hi = np.percentile(shade, STRETCH_PCT)
    shade = np.clip((shade - lo) / (hi - lo), 0.0, 1.0)
    Image.fromarray(np.rint(shade * 255).astype(np.uint8), mode="L").save(out, optimize=True)
    inner = z[1:-1, 1:-1]
    return {"px": n, "zmin": float(inner.min()), "zmax": float(inner.max())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="PNG to write (outside demo/)")
    ap.add_argument("--sheet", default=SHEET, help=f"a reserved stage-2 sheet (default {SHEET})")
    ap.add_argument("--xmin", type=float, default=XMIN, help="left edge of the square, EPSG:5514 m")
    ap.add_argument("--ymax", type=float, default=YMAX, help="top edge of the square, EPSG:5514 m")
    ap.add_argument("--size", type=float, default=SIZE_M, help="side of the square in m (default 3000)")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if out.is_relative_to(REPO_ROOT / "demo"):
        raise SystemExit("write the PNG outside demo/; make_stills.py makes the bundle's images from it")
    info = render(args.sheet, args.xmin, args.ymax, args.size, out)
    print(f"{out}: {info['px']}x{info['px']} px, sheet {args.sheet}, "
          f"z {info['zmin']:.0f}-{info['zmax']:.0f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
