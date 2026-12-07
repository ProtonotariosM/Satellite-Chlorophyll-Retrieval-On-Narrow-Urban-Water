"""Linear unmixing of mixed water/land pixels (RQ2, fix 2).

A mixed pixel is a blend of water and land:
    pixel = f * water + (1 - f) * land
where f is the pixel's water fraction (from src/watermask.py). Within one
matchup (one sample, one image) the pixels have different f but share the
same water and land reflectance. So for each band we fit a straight line
of reflectance against f across the pixels and read it off at f = 1: that
is the reflectance of pure water.

This needs pixels with different water fractions. If all pixels are pure
(f >= 0.95) the plain mean is kept; if the fractions are too similar, or
no pixel is at least half water, unmixing is not possible.

Input: the yearly pixel exports and the matchup table (to use the same
sample-image pairs). Output: data/processed/unmixed_l2a.csv, one row per
pair with the unmixed bands and NDCI.

Run from the root with: python -m src.mixing
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.watermask import add_water_fractions


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPOSITORY_ROOT / "data" / "processed"
DEFAULT_PATTERN = "s2_l2a_pixel_matchups_*.csv"
DEFAULT_MATCHUPS = PROCESSED_DIR / "matchups_l2a.csv"
DEFAULT_OUTPUT = PROCESSED_DIR / "unmixed_l2a.csv"

PAIR = ["sample_id", "image_id"]
# Native grid of each band: 20 m bands use the 20 m water fraction
BAND_GRID = {"B2": 10, "B3": 10, "B4": 10, "B8": 10, "B5": 20, "B8A": 20}
PURE = 0.95        # all pixels at least this much water: no unmixing needed
MIN_SPREAD = 0.2   # water fractions must differ by at least this much
MIN_WATER = 0.5    # at least one pixel must be half water (limits extrapolation)


def load_pixels(pattern: str = DEFAULT_PATTERN, folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Read the pixel exports (only the columns needed here)."""
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern} in {folder}")
    columns = PAIR + ["station", "pixel_lon", "pixel_lat"] + list(BAND_GRID)
    return pd.concat((pd.read_csv(p, usecols=columns) for p in paths), ignore_index=True)


def unmix(pixels: pd.DataFrame) -> pd.DataFrame:
    """Unmixed water reflectance per band and pair, plus NDCI and a status."""
    pixels = pixels.copy()
    result = pixels.groupby(PAIR).size().rename("n_pixels").to_frame()
    pure_all, possible_all = True, True

    for band, grid in BAND_GRID.items():
        f, v = pixels[f"water_fraction_{grid}m"], pixels[band]
        stats = (pixels.assign(f=f, v=v, ff=f * f, fv=f * v)
                 .groupby(PAIR)
                 .agg(f=("f", "mean"), v=("v", "mean"), ff=("ff", "mean"),
                      fv=("fv", "mean"), f_min=("f", "min"), f_max=("f", "max")))
        # Least-squares line v = land + f * (water - land); value at f = 1
        slope = (stats["fv"] - stats["f"] * stats["v"]) / (stats["ff"] - stats["f"] ** 2)
        water = stats["v"] + slope * (1 - stats["f"])

        pure = stats["f_min"] >= PURE
        possible = (stats["f_max"] - stats["f_min"] >= MIN_SPREAD) & (stats["f_max"] >= MIN_WATER)
        result[f"{band}_water"] = np.where(pure, stats["v"], np.where(possible, water, np.nan))
        pure_all = pure_all & pure
        possible_all = possible_all & (pure | possible)

    result["unmix_status"] = np.select([pure_all, possible_all], ["pure", "unmixed"], "not possible")
    b4, b5 = result["B4_water"], result["B5_water"]
    result["NDCI_unmixed"] = (b5 - b4) / (b5 + b4)
    return result.reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--matchups", type=Path, default=DEFAULT_MATCHUPS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    pairs = pd.read_csv(args.matchups, usecols=PAIR)
    pixels = load_pixels(args.pattern).merge(pairs, on=PAIR)
    pixels = add_water_fractions(pixels)
    unmixed = unmix(pixels)

    unmixed.to_csv(args.output, index=False)
    print(f"Pairs: {len(unmixed):,}")
    print(unmixed["unmix_status"].value_counts().to_string())
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
