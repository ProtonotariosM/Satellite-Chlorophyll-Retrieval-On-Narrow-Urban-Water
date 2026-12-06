"""Water map of the harbor from OpenStreetMap.

Builds one water polygon for the study area from two OpenStreetMap files:
- sea polygons derived from the OSM coastline (osmdata.openstreetmap.de);
  most of the harbor and its tidal creeks are "sea" in OSM;
- the Geofabrik extract of New York State, for inland water (rivers, ponds)
  and for piers and bridges, which cover the water but look like land
  from above.

Water = sea + inland water - piers - bridges.

The result is saved in UTM zone 18N (metres), the projection of the
Sentinel-2 tiles over New York, so later steps can compare it with the
10 m and 20 m pixel grids.

Before running, download into data/raw/:
1. water-polygons-split-4326.zip from
   https://osmdata.openstreetmap.de/data/water-polygons.html (and unzip it)
2. new-york-latest.osm.pbf from
   https://download.geofabrik.de/north-america/us/new-york.html
Only the harbor area is read from both.

Run from the root with: python -m src.watermask
"""

from __future__ import annotations
import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
import numpy as np 


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPOSITORY_ROOT / "data" / "raw"
DEFAULT_SEA_SHAPEFILE = RAW_DIR / "water-polygons-split-4326" / "water_polygons.shp"
DEFAULT_OSM_EXTRACT = RAW_DIR / "new-york-latest.osm.pbf"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "data" / "processed" / "water_map.gpkg"

# (west, south, east, north) in degrees: all stations plus about 2 km margin
HARBOR_BBOX = (-74.30, 40.46, -73.70, 40.94)
# Sentinel-2 tiles over New York (T18TWL, T18TXL) are in UTM zone 18N
UTM_CRS = "EPSG:32618"

# GDAL reads an OSM file as layers; we need two of them. "multipolygons"
# holds areas. Closed ways with tags GDAL does not see as areas
# (man_made=pier, man_made=bridge, waterway=riverbank) are in "lines" and
# are turned into polygons below. Tags without their own column are in
# "other_tags", e.g. "bridge"=>"yes".
AREA_FILTER = (
    "natural = 'water' OR man_made IN ('pier', 'bridge') "
    "OR other_tags LIKE '%\"waterway\"=>\"riverbank\"%'"
)
LINE_FILTER = (
    "waterway = 'riverbank' OR man_made IN ('pier', 'bridge') "
    "OR (other_tags LIKE '%\"bridge\"=>%' AND other_tags NOT LIKE '%\"bridge\"=>\"no\"%')"
)
# Most bridges are mapped only as a road or rail line, which we widen
# to a 10 m deck.
BRIDGE_HALF_WIDTH_M = 5


def load_sea(shapefile: str | Path, bbox: tuple = HARBOR_BBOX) -> gpd.GeoSeries:
    """Read only the OSM sea polygons that intersect the harbor box."""
    sea = gpd.read_file(shapefile, bbox=bbox)
    return sea.geometry.clip(shapely.box(*bbox))


def read_osm_layer(extract: str | Path, layer: str, where: str,
                   bbox: tuple = HARBOR_BBOX) -> gpd.GeoDataFrame:
    """Read the matching features of one layer inside the harbor box, in UTM."""
    features = gpd.read_file(extract, layer=layer, where=where, bbox=bbox)
    return features.to_crs(UTM_CRS)


def closed_lines_to_polygons(lines: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """Turn closed ways (rings) into polygons; open lines are dropped."""
    rings = [g for g in lines.geometry
             if g is not None and g.is_closed and len(g.coords) >= 4]
    return gpd.GeoSeries([shapely.Polygon(g.coords) for g in rings],
                         crs=lines.crs).make_valid()


def split_osm_features(areas: gpd.GeoDataFrame, lines: gpd.GeoDataFrame
                       ) -> tuple[gpd.GeoSeries, gpd.GeoSeries, gpd.GeoSeries]:
    """Sort the OSM features into inland water, piers and bridges (polygons)."""
    area_tags = areas["other_tags"].fillna("")
    line_tags = lines["other_tags"].fillna("")

    is_water_area = (areas["natural"] == "water") | area_tags.str.contains(
        '"waterway"=>"riverbank"', regex=False)
    inland = pd.concat([
        areas.loc[is_water_area].geometry,
        closed_lines_to_polygons(lines[lines["waterway"] == "riverbank"]),
    ])

    piers = pd.concat([
        areas.loc[areas["man_made"] == "pier"].geometry,
        closed_lines_to_polygons(lines[lines["man_made"] == "pier"]),
    ])

    is_bridge_line = (
        (lines["man_made"] != "bridge")
        & line_tags.str.contains('"bridge"=>', regex=False)
        & ~line_tags.str.contains('"bridge"=>"no"', regex=False)
    )
    bridges = pd.concat([
        areas.loc[areas["man_made"] == "bridge"].geometry,
        closed_lines_to_polygons(lines[lines["man_made"] == "bridge"]),
        lines.loc[is_bridge_line].geometry.buffer(BRIDGE_HALF_WIDTH_M),
    ])

    as_series = lambda parts: gpd.GeoSeries(parts, crs=UTM_CRS).make_valid()
    return as_series(inland), as_series(piers), as_series(bridges)


def build_water_map(sea: gpd.GeoSeries, inland: gpd.GeoSeries, piers: gpd.GeoSeries,
                    bridges: gpd.GeoSeries) -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    """Water = (sea + inland water) - piers - bridges, as one geometry in UTM metres."""
    sea, inland, piers, bridges = (s.to_crs(UTM_CRS) for s in (sea, inland, piers, bridges))
    harbor_box = gpd.GeoSeries([shapely.box(*HARBOR_BBOX)], crs="EPSG:4326").to_crs(UTM_CRS).iloc[0]

    sea_area = shapely.union_all(sea.make_valid().to_numpy())
    inland_area = shapely.union_all(inland.to_numpy()).intersection(harbor_box)
    pier_area = shapely.union_all(piers.to_numpy())
    bridge_area = shapely.union_all(bridges.to_numpy())

    water = shapely.union_all([sea_area, inland_area])
    removed_piers = water.intersection(pier_area)
    water = water.difference(pier_area)
    removed_bridges = water.intersection(bridge_area)
    water = water.difference(bridge_area)

    km2 = 1e6
    diagnostics = {
        "sea_km2": sea_area.area / km2,
        "inland_water_km2": inland_area.area / km2,
        "inland_water_outside_sea_km2": inland_area.difference(sea_area).area / km2,
        "piers_removed_km2": removed_piers.area / km2,
        "bridges_removed_km2": removed_bridges.area / km2,
        "water_km2": water.area / km2,
    }
    water_map = gpd.GeoDataFrame({"name": ["water"]}, geometry=[water], crs=UTM_CRS)
    return water_map, diagnostics


# ---------------------------------------------------------------------------
# Water fraction of each Sentinel-2 pixel
# ---------------------------------------------------------------------------

# Earth Engine sampled every band on the 10 m grid of the Sentinel-2 tile
# (pixel centres at ...5 m in UTM). The 20 m bands (B5, B8A) were copied
# from the 20 m pixel that contains the 10 m pixel, so for indices that use
# them (NDCI) the 20 m pixel is what the satellite really saw.
PIXEL_SIZES_M = (10, 20)


def load_water(path: str | Path = DEFAULT_OUTPUT):
    """Read the saved water map as one shapely geometry in UTM metres."""
    return gpd.read_file(path).to_crs(UTM_CRS).geometry.iloc[0]


def pixel_water_fractions(pixel_lon, pixel_lat, water) -> pd.DataFrame:
    """Share of water (0-1) in the 10 m and 20 m pixel at each pixel centre."""
    centres = gpd.GeoSeries(gpd.points_from_xy(pixel_lon, pixel_lat), crs="EPSG:4326").to_crs(UTM_CRS)
    result = pd.DataFrame({"pixel_lon": pixel_lon, "pixel_lat": pixel_lat,
                           "x": centres.x.round(1).to_numpy(), "y": centres.y.round(1).to_numpy()})
    for size in PIXEL_SIZES_M:
        x0 = np.floor(result["x"] / size) * size
        y0 = np.floor(result["y"] / size) * size
        squares = shapely.box(x0, y0, x0 + size, y0 + size)
        # Cut the water map to the area around the pixels first: much faster
        # than intersecting every square with the whole harbor
        local_water = shapely.clip_by_rect(water, x0.min() - size, y0.min() - size,
                                           x0.max() + 2 * size, y0.max() + 2 * size)
        water_area = shapely.area(shapely.intersection(squares, local_water))
        result[f"water_fraction_{size}m"] = (water_area / size**2).clip(0, 1)
    return result


def add_water_fractions(pixels: pd.DataFrame,
                        water_map: str | Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Add water_fraction_10m and water_fraction_20m to a pixel table."""
    water = load_water(water_map)
    unique = pixels[["station", "pixel_lon", "pixel_lat"]].drop_duplicates()
    fractions = pd.concat(
        pixel_water_fractions(group["pixel_lon"].to_numpy(), group["pixel_lat"].to_numpy(), water)
        for _, group in unique.groupby("station")
    )
    columns = ["pixel_lon", "pixel_lat"] + [f"water_fraction_{s}m" for s in PIXEL_SIZES_M]
    return pixels.merge(fractions[columns].drop_duplicates(["pixel_lon", "pixel_lat"]),
                        on=["pixel_lon", "pixel_lat"], how="left")



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sea-shapefile", type=Path, default=DEFAULT_SEA_SHAPEFILE)
    parser.add_argument("--osm-extract", type=Path, default=DEFAULT_OSM_EXTRACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    for path in (args.sea_shapefile, args.osm_extract):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. See the download steps at the top of src/watermask.py.")

    print("Reading sea polygons...")
    sea = load_sea(args.sea_shapefile)
    print("Reading water, piers and bridges from the OSM extract (each step takes a few minutes)...")
    areas = read_osm_layer(args.osm_extract, "multipolygons", AREA_FILTER)
    print(f"  areas: {len(areas):,}")
    lines = read_osm_layer(args.osm_extract, "lines", LINE_FILTER)
    print(f"  lines: {len(lines):,}")
    inland, piers, bridges = split_osm_features(areas, lines)

    water_map, diagnostics = build_water_map(sea, inland, piers, bridges)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    water_map.to_file(args.output, driver="GPKG")

    for label, value in diagnostics.items():
        print(f"{label}: {value:,.2f}")
    print(f"Saved: {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
