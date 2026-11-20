"""Taxi zone geometry, the Manhattan CBD zone set, and the zone GeoJSON.

Week 3, Step 2. Builds the zone reference used by every later aggregate,
figure and the Streamlit/Pydeck app:

* reads ``data/raw/zones/taxi_zones.zip`` (EPSG:2263) and dissolves it to one
  polygon per LocationID (the TLC file splits zones 56 and 103 into several
  rows, so LocationIDs 57, 104 and 105 have no polygon of their own);
* derives candidate Congestion Relief Zone (CBD) zones geometrically: a
  Manhattan zone is a candidate when at least half of its area lies at or
  south of a line along 60th Street;
* cross-checks every zone against trip data from 2025-01-05 on: the share of
  trips starting and ending in the zone that paid ``cbd_congestion_fee``.
  Zones where geometry and fees disagree are reported, never silently fixed;
* writes ``data/aggregates/zones.parquet`` (all 265 lookup zones with
  borough, centroid, area, CBD flags and fee shares),
  ``data/aggregates/taxi_zones.geojson`` (EPSG:4326, simplified),
  ``reports/cbd_zone_check.md`` and ``reports/figures/cbd_zone_check.png``.

Run from the repo root:
    python -m src.eda.zones
    python -m src.eda.zones --skip-fees
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from datetime import date
from pathlib import Path

import duckdb
import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString, Polygon

from src.processing.clean import (
    DEFAULT_DB_PATH,
    DEFAULT_RAW_DIR,
    REPO_ROOT,
    sql_literal,
)

log = logging.getLogger("urbanpulse.zones")

SOURCE_CRS = "EPSG:2263"
WEB_CRS = "EPSG:4326"
SQ_FT_PER_SQ_MI = 5280.0**2

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "aggregates"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports"
ZONES_NAME = "zones.parquet"
GEOJSON_NAME = "taxi_zones.geojson"
REPORT_NAME = "cbd_zone_check"

# 60th Street extended across Manhattan, as (lon, lat): where W 60th St meets
# the Hudson shoreline and where E 60th St meets the East River. The MTA
# Congestion Relief Zone is Manhattan at or south of 60th Street.
SIXTIETH_ST_WEST = (-73.9935, 40.7740)
SIXTIETH_ST_EAST = (-73.9565, 40.7585)
MIN_SHARE_SOUTH = 0.5

# Manhattan-borough zones south of 60th St that are not on the street grid
# the fee applies to (islands reached by ferry only).
EXCLUDED_ZONES: dict[int, str] = {
    103: "Governor's/Ellis/Liberty Islands: ferry access only",
    104: "Governor's/Ellis/Liberty Islands: ferry access only",
    105: "Governor's/Ellis/Liberty Islands: ferry access only",
}

# Manual decisions after reviewing the cross-check: {LocationID: is_cbd}.
CBD_OVERRIDES: dict[int, bool] = {}

CBD_FEE_START = date(2025, 1, 5)
FEE_SHARE_THRESHOLD = 0.90
MIN_TRIPS = 500
SIMPLIFY_TOLERANCE_FT = 30.0

CHECK_AGREE = "agree"
CHECK_GEOMETRY_ONLY = "geometry only"
CHECK_FEES_ONLY = "fees only"
CHECK_FEW_TRIPS = "too few trips"
CHECK_NOT_RUN = "fees not checked"
DISAGREEMENTS = (CHECK_GEOMETRY_ONLY, CHECK_FEES_ONLY)

# Chart colours (dataviz reference palette, light surface).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
CBD_FILL = "#2a78d6"
OTHER_FILL = "#e4e3df"
FLAG_EDGE = "#d03b3b"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_lookup(raw_dir: Path) -> pd.DataFrame:
    """Read taxi_zone_lookup.csv (265 rows, including 264/265)."""
    path = raw_dir / "zones" / "taxi_zone_lookup.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run ingest first")
    query = (
        "SELECT CAST(LocationID AS INTEGER) AS LocationID, Borough AS borough,"
        " Zone AS zone, service_zone FROM read_csv("
        f"{sql_literal(path)}, header = true, all_varchar = true) "
        "ORDER BY LocationID"
    )
    with duckdb.connect(":memory:") as con:
        return con.sql(query).df()


def shapefile_member(zip_path: Path) -> str:
    """Return the single .shp member inside the zip (any folder depth)."""
    with zipfile.ZipFile(zip_path) as zf:
        members = [
            n
            for n in zf.namelist()
            if n.lower().endswith(".shp") and not n.startswith("__MACOSX")
        ]
    if len(members) != 1:
        raise ValueError(f"{zip_path}: expected one .shp, found {members}")
    return members[0]


def load_shapes(zip_path: Path) -> gpd.GeoDataFrame:
    """Read the zone shapefile and dissolve it to one row per LocationID."""
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} not found; run ingest first")
    member = shapefile_member(zip_path)
    raw = gpd.read_file(f"/vsizip/{zip_path.resolve()}/{member}")
    if raw.crs is None:
        raw = raw.set_crs(SOURCE_CRS)
    elif raw.crs.to_epsg() != 2263:
        raw = raw.to_crs(SOURCE_CRS)
    raw["LocationID"] = raw["LocationID"].astype(int)
    shapes = raw[["LocationID", "geometry"]].dissolve(
        by="LocationID", as_index=False
    )
    shapes["geometry"] = shapes.geometry.make_valid()
    return shapes.sort_values("LocationID").reset_index(drop=True)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def sixtieth_street_line() -> LineString:
    """The 60th Street line in EPSG:2263, extended well past both shores."""
    tf = Transformer.from_crs(WEB_CRS, SOURCE_CRS, always_xy=True)
    (x1, y1), (x2, y2) = (
        tf.transform(*SIXTIETH_ST_WEST),
        tf.transform(*SIXTIETH_ST_EAST),
    )
    length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    reach = 200_000.0
    return LineString(
        [
            (x1 - ux * reach, y1 - uy * reach),
            (x2 + ux * reach, y2 + uy * reach),
        ]
    )


def south_of_sixtieth() -> Polygon:
    """Half-plane (as a large polygon) at or south of the 60th St line."""
    (x1, y1), (x2, y2) = sixtieth_street_line().coords
    drop = 400_000.0
    return Polygon([(x1, y1), (x2, y2), (x2, y2 - drop), (x1, y1 - drop)])


def geometric_cbd(
    shapes: gpd.GeoDataFrame, lookup: pd.DataFrame
) -> pd.DataFrame:
    """Share of each zone's area south of 60th St and the geometric flag."""
    south = south_of_sixtieth()
    out = shapes[["LocationID"]].copy()
    area = shapes.geometry.area
    out["area_sq_mi"] = area / SQ_FT_PER_SQ_MI
    out["share_south_of_60th"] = (
        shapes.geometry.intersection(south).area / area
    ).round(4)
    centroids = gpd.GeoSeries(shapes.geometry.centroid, crs=SOURCE_CRS)
    centroids = centroids.to_crs(WEB_CRS)
    out["centroid_lon"] = centroids.x.round(6)
    out["centroid_lat"] = centroids.y.round(6)
    boroughs = lookup.set_index("LocationID")["borough"]
    is_manhattan = out["LocationID"].map(boroughs).eq("Manhattan")
    out["is_cbd_geometric"] = (
        is_manhattan
        & out["share_south_of_60th"].ge(MIN_SHARE_SOUTH)
        & ~out["LocationID"].isin(list(EXCLUDED_ZONES))
    )
    return out


# --------------------------------------------------------------------------
# Trip-data cross-check
# --------------------------------------------------------------------------
def fee_shares(
    con: duckdb.DuckDBPyConnection,
    view: str = "trips",
    start: date = CBD_FEE_START,
) -> pd.DataFrame:
    """Per zone: trips starting and ending there, and the share that paid."""
    where = f"pickup_datetime >= TIMESTAMP '{start}'"
    paid = "count_if(coalesce(cbd_congestion_fee, 0) > 0)"
    sql = f"""
        WITH p AS (
            SELECT pickup_zone_id AS zone_id, count(*) AS n, {paid} AS n_paid
            FROM {view} WHERE {where} GROUP BY pickup_zone_id
        ),
        d AS (
            SELECT dropoff_zone_id AS zone_id, count(*) AS n, {paid} AS n_paid
            FROM {view} WHERE {where} GROUP BY dropoff_zone_id
        )
        SELECT CAST(coalesce(p.zone_id, d.zone_id) AS INTEGER) AS LocationID,
               coalesce(p.n, 0) AS pickup_trips,
               coalesce(p.n_paid, 0) AS pickup_fee_trips,
               coalesce(d.n, 0) AS dropoff_trips,
               coalesce(d.n_paid, 0) AS dropoff_fee_trips
        FROM p FULL JOIN d ON p.zone_id = d.zone_id
        ORDER BY LocationID
    """
    df = con.sql(sql).df()
    for leg in ("pickup", "dropoff"):
        trips = df[f"{leg}_trips"]
        df[f"{leg}_fee_share"] = (
            df[f"{leg}_fee_trips"] / trips.where(trips > 0)
        ).round(4)
    return df


def classify_check(
    row: pd.Series,
    threshold: float = FEE_SHARE_THRESHOLD,
    min_trips: int = MIN_TRIPS,
) -> str:
    """Compare the geometric flag with what the fees say."""
    if pd.isna(row.get("pickup_trips")):
        return CHECK_NOT_RUN
    if row["pickup_trips"] + row["dropoff_trips"] < min_trips:
        return CHECK_FEW_TRIPS
    by_fees = bool(
        row["pickup_fee_share"] >= threshold
        and row["dropoff_fee_share"] >= threshold
    )
    if by_fees == bool(row["is_cbd_geometric"]):
        return CHECK_AGREE
    return CHECK_GEOMETRY_ONLY if row["is_cbd_geometric"] else CHECK_FEES_ONLY


def build_zone_table(
    lookup: pd.DataFrame,
    geometry: pd.DataFrame,
    fees: pd.DataFrame | None,
    threshold: float = FEE_SHARE_THRESHOLD,
    min_trips: int = MIN_TRIPS,
) -> pd.DataFrame:
    """One row per lookup zone, geometry metrics and fee shares merged."""
    table = lookup.merge(geometry, on="LocationID", how="left")
    table["has_geometry"] = table["area_sq_mi"].notna()
    table["is_cbd_geometric"] = (
        table["is_cbd_geometric"].astype("boolean").fillna(False).astype(bool)
    )
    if fees is not None:
        table = table.merge(fees, on="LocationID", how="left")
        for col in (
            "pickup_trips",
            "pickup_fee_trips",
            "dropoff_trips",
            "dropoff_fee_trips",
        ):
            table[col] = table[col].fillna(0).astype("int64")
    table["cbd_check"] = table.apply(
        classify_check, axis=1, threshold=threshold, min_trips=min_trips
    )
    table["is_cbd"] = table["is_cbd_geometric"]
    for zone_id, flag in CBD_OVERRIDES.items():
        table.loc[table["LocationID"] == zone_id, "is_cbd"] = flag
    table["excluded_reason"] = table["LocationID"].map(EXCLUDED_ZONES)
    return table


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def write_geojson(
    shapes: gpd.GeoDataFrame,
    table: pd.DataFrame,
    path: Path,
    tolerance_ft: float = SIMPLIFY_TOLERANCE_FT,
) -> Path:
    """Simplified EPSG:4326 GeoJSON with zone attributes (maps, Pydeck)."""
    keep = ["LocationID", "borough", "zone", "service_zone", "is_cbd"]
    geo = shapes.copy()
    geo["geometry"] = geo.geometry.simplify(
        tolerance_ft, preserve_topology=True
    )
    geo = geo.merge(table[keep], on="LocationID", how="left").to_crs(WEB_CRS)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.unlink(missing_ok=True)
    geo[keep + ["geometry"]].to_file(
        tmp,
        driver="GeoJSON",
        engine="pyogrio",
        layer_options={"RFC7946": "YES", "COORDINATE_PRECISION": "6"},
    )
    tmp.replace(path)
    return path


def write_zone_table(table: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(":memory:") as con:
        con.register("zone_table", table)
        con.sql(
            f"COPY (SELECT * FROM zone_table ORDER BY LocationID) TO "
            f"{sql_literal(path)} (FORMAT parquet, COMPRESSION zstd)"
        )
    return path


def plot_cbd_check(
    shapes: gpd.GeoDataFrame, table: pd.DataFrame, path: Path, dpi: int = 200
) -> Path:
    """Manhattan map: CBD zones filled, disagreements outlined and labelled."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    attrs = table[["LocationID", "borough", "is_cbd", "cbd_check"]]
    geo = shapes.merge(attrs, on="LocationID", how="left")
    man = geo[geo["borough"] == "Manhattan"].to_crs(WEB_CRS)
    flagged = man[man["cbd_check"].isin(DISAGREEMENTS)]

    fig, ax = plt.subplots(figsize=(6, 9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    man[~man["is_cbd"]].plot(
        ax=ax, color=OTHER_FILL, edgecolor=SURFACE, linewidth=0.8
    )
    man[man["is_cbd"]].plot(
        ax=ax, color=CBD_FILL, edgecolor=SURFACE, linewidth=0.8
    )
    if len(flagged):
        flagged.plot(
            ax=ax, facecolor="none", edgecolor=FLAG_EDGE, linewidth=2.0
        )
        for _, row in flagged.iterrows():
            point = row.geometry.representative_point()
            ax.annotate(
                str(row["LocationID"]),
                (point.x, point.y),
                ha="center",
                va="center",
                fontsize=7,
                color=INK,
            )
    line = gpd.GeoSeries([sixtieth_street_line()], crs=SOURCE_CRS)
    xmin, ymin, xmax, ymax = man.total_bounds
    line.to_crs(WEB_CRS).plot(
        ax=ax, color=INK_SECONDARY, linewidth=1.0, linestyle="--"
    )
    ax.set_xlim(xmin - 0.005, xmax + 0.005)
    ax.set_ylim(ymin - 0.005, ymax + 0.005)
    ax.set_axis_off()
    n_cbd = int(man["is_cbd"].sum())
    ax.set_title(
        f"Manhattan CBD taxi zones ({n_cbd}) vs. 60th St line",
        fontsize=11,
        color=INK,
        loc="left",
    )
    checked = not man["cbd_check"].eq(CHECK_NOT_RUN).all()
    flag_label = (
        f"Fee check disagrees ({len(flagged)}, labelled by ID)"
        if checked
        else "Fee check not run"
    )
    handles = [
        Patch(facecolor=CBD_FILL, label="CBD zone"),
        Patch(facecolor=OTHER_FILL, label="Other Manhattan zone"),
        Patch(
            facecolor="none",
            edgecolor=FLAG_EDGE,
            linewidth=2,
            label=flag_label,
        ),
        Line2D(
            [], [], color=INK_SECONDARY, linestyle="--", label="60th St line"
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=8,
        labelcolor=INK_SECONDARY,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:,.4g}")
            elif isinstance(v, (int,)) and not isinstance(v, bool):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(
    table: pd.DataFrame,
    threshold: float = FEE_SHARE_THRESHOLD,
    min_trips: int = MIN_TRIPS,
) -> str:
    cbd = table[table["is_cbd"]]
    cols = ["LocationID", "zone", "share_south_of_60th"]
    fee_cols = ["pickup_trips", "pickup_fee_share", "dropoff_fee_share"]
    has_fees = "pickup_fee_share" in table.columns
    if has_fees:
        cols += fee_cols
    border = table[
        table["borough"].eq("Manhattan")
        & table["share_south_of_60th"].between(0.0001, 0.9999)
    ]
    flagged = table[table["cbd_check"].isin(DISAGREEMENTS)]
    unjudged = table[table["cbd_check"].eq(CHECK_FEW_TRIPS)]
    no_geom = table[~table["has_geometry"]]
    w, e = SIXTIETH_ST_WEST, SIXTIETH_ST_EAST
    parts = [
        "# Manhattan CBD zone check",
        "",
        "Generated by `python -m src.eda.zones`.",
        "",
        "## Method",
        "",
        f"- Geometric rule: Manhattan zone with at least {MIN_SHARE_SOUTH:.0%}"
        " of its area at or south of a 60th Street line from "
        f"({w[1]}, {w[0]}) to ({e[1]}, {e[0]}), computed in EPSG:2263.",
        "- Excluded: "
        + (
            "; ".join(f"{k} ({v})" for k, v in EXCLUDED_ZONES.items())
            or "none"
        )
        + ".",
        "- Overrides: "
        + (
            ", ".join(f"{k} -> {v}" for k, v in CBD_OVERRIDES.items())
            or "none"
        )
        + ".",
    ]
    if has_fees:
        parts.append(
            f"- Fee check (trips from {CBD_FEE_START}): a zone looks like CBD"
            f" when at least {threshold:.0%} of trips starting there and of "
            "trips ending there paid cbd_congestion_fee. Zones with fewer than"
            f" {min_trips:,} trips are not judged."
        )
    parts += [
        "",
        f"## Result: {len(cbd)} CBD zones",
        "",
        _md_table(cbd[cols]),
        "",
        "## Disagreements between geometry and fees",
        "",
        (
            _md_table(flagged[cols + ["cbd_check"]])
            if len(flagged)
            else "None."
        ),
        "",
        f"## Not judged (fewer than {min_trips:,} trips)",
        "",
        (_md_table(unjudged[cols]) if len(unjudged) else "None."),
        "",
        "## Manhattan zones crossed by the 60th St line",
        "",
        _md_table(border[cols]) if len(border) else "None.",
        "",
        "## Lookup zones without a polygon",
        "",
        _md_table(no_geom[["LocationID", "borough", "zone"]]),
        "",
    ]
    if has_fees:
        summary = (
            table.groupby("cbd_check", dropna=False)["LocationID"]
            .count()
            .reset_index(name="zones")
        )
        parts += ["## Check summary (all zones)", "", _md_table(summary), ""]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.eda.zones",
        description="Build the zone table, CBD zone set and zone GeoJSON.",
    )
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    p.add_argument("--threshold", type=float, default=FEE_SHARE_THRESHOLD)
    p.add_argument("--min-trips", type=int, default=MIN_TRIPS)
    p.add_argument("--memory-limit", default="4GB")
    p.add_argument(
        "--skip-fees",
        action="store_true",
        help="geometry only; do not scan trips for the fee cross-check",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args(argv)
    lookup = load_lookup(args.raw_dir)
    shapes = load_shapes(args.raw_dir / "zones" / "taxi_zones.zip")
    geometry = geometric_cbd(shapes, lookup)
    log.info(
        "Zones: %d in lookup, %d polygons, %d geometric CBD candidates",
        len(lookup),
        len(shapes),
        int(geometry["is_cbd_geometric"].sum()),
    )

    fees = None
    if not args.skip_fees:
        if not args.db_path.exists():
            raise FileNotFoundError(f"{args.db_path} not found")
        with duckdb.connect(str(args.db_path), read_only=True) as con:
            con.sql(f"SET memory_limit = {sql_literal(args.memory_limit)}")
            fees = fee_shares(con)
        log.info("Fee shares computed for %d zones", len(fees))

    table = build_zone_table(
        lookup, geometry, fees, args.threshold, args.min_trips
    )
    zones_path = write_zone_table(table, args.out_dir / ZONES_NAME)
    geojson_path = write_geojson(shapes, table, args.out_dir / GEOJSON_NAME)
    report = render_report(table, args.threshold, args.min_trips)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"{REPORT_NAME}.md"
    report_path.write_text(report, encoding="utf-8")
    figure = plot_cbd_check(
        shapes, table, args.report_dir / "figures" / f"{REPORT_NAME}.png"
    )
    print(report)
    for path in (zones_path, geojson_path, report_path, figure):
        log.info("wrote %s (%.1f KiB)", path, path.stat().st_size / 1024)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
