"""Tests for src/eda/zones.py on small synthetic zones in EPSG:2263."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path

import duckdb
import geopandas as gpd
import pandas as pd
import pytest
from pyproj import Transformer
from shapely.geometry import box

from src.eda import zones as z

TO_FT = Transformer.from_crs(z.WEB_CRS, z.SOURCE_CRS, always_xy=True)

LOOKUP = [
    (1, "Manhattan", "Midtown Test", "Yellow Zone"),
    (2, "Manhattan", "Upper West Test", "Yellow Zone"),
    (3, "Manhattan", "Border Test", "Yellow Zone"),
    (4, "Queens", "Queens Test", "Boro Zone"),
    (5, "Manhattan", "Two Part Test", "Yellow Zone"),
    (6, "Manhattan", "No Polygon Test", "Yellow Zone"),
    (103, "Manhattan", "Island Test", "Yellow Zone"),
    (264, "Unknown", "N/A", "N/A"),
    (265, "N/A", "Outside of NYC", "N/A"),
]


def square(lon: float, lat: float, half_ft: float = 1500.0):
    x, y = TO_FT.transform(lon, lat)
    return box(x - half_ft, y - half_ft, x + half_ft, y + half_ft)


def border_square():
    """A box around the middle of the 60th St line, mostly north of it."""
    wx, wy = TO_FT.transform(*z.SIXTIETH_ST_WEST)
    ex, ey = TO_FT.transform(*z.SIXTIETH_ST_EAST)
    cx, cy = (wx + ex) / 2, (wy + ey) / 2
    return box(cx - 3000, cy - 1500, cx + 3000, cy + 4500)


def shape_rows():
    return [
        (1, square(-73.985, 40.750)),
        (2, square(-73.975, 40.787)),
        (3, border_square()),
        (4, square(-73.900, 40.700)),
        (5, square(-74.005, 40.720, 800)),
        (5, square(-74.000, 40.715, 800)),
        (103, square(-74.016, 40.690)),
    ]


def write_inputs(raw_dir: Path, nested: bool = True) -> Path:
    zones_dir = raw_dir / "zones"
    zones_dir.mkdir(parents=True, exist_ok=True)
    lookup = zones_dir / "taxi_zone_lookup.csv"
    rows = ['"LocationID","Borough","Zone","service_zone"']
    rows += [f'{i},"{b}","{n}","{s}"' for i, b, n, s in LOOKUP]
    lookup.write_text("\n".join(rows) + "\n")

    shp_dir = raw_dir / "_shp"
    shp_dir.mkdir(exist_ok=True)
    ids, geoms = zip(*shape_rows())
    gdf = gpd.GeoDataFrame(
        {
            "OBJECTID": range(1, len(ids) + 1),
            "LocationID": ids,
            "zone": "x",
            "borough": "x",
        },
        geometry=list(geoms),
        crs=z.SOURCE_CRS,
    )
    gdf.to_file(shp_dir / "taxi_zones.shp")
    zip_path = zones_dir / "taxi_zones.zip"
    prefix = "taxi_zones/" if nested else ""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for part in shp_dir.iterdir():
            zf.write(part, prefix + part.name)
    return zip_path


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "data" / "raw"
    write_inputs(raw)
    return raw


@pytest.fixture
def shapes(raw_dir):
    return z.load_shapes(raw_dir / "zones" / "taxi_zones.zip")


@pytest.fixture
def lookup(raw_dir):
    return z.load_lookup(raw_dir)


def test_load_lookup(lookup):
    assert len(lookup) == 9
    assert lookup.loc[lookup.LocationID == 4, "borough"].item() == "Queens"


@pytest.mark.parametrize("nested", [True, False])
def test_load_shapes_dissolves_duplicates(tmp_path, nested):
    zip_path = write_inputs(tmp_path / "raw", nested=nested)
    shapes = z.load_shapes(zip_path)
    assert shapes.crs.to_epsg() == 2263
    assert shapes.LocationID.tolist() == [1, 2, 3, 4, 5, 103]


def test_shapefile_member_requires_exactly_one(tmp_path):
    path = tmp_path / "two.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("a.shp", b"")
        zf.writestr("b/c.shp", b"")
    with pytest.raises(ValueError):
        z.shapefile_member(path)


def test_missing_inputs_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        z.load_lookup(tmp_path)
    with pytest.raises(FileNotFoundError):
        z.load_shapes(tmp_path / "taxi_zones.zip")


def test_geometric_cbd(shapes, lookup):
    geo = z.geometric_cbd(shapes, lookup).set_index("LocationID")
    assert geo.loc[1, "share_south_of_60th"] == pytest.approx(1.0)
    assert geo.loc[2, "share_south_of_60th"] == pytest.approx(0.0)
    assert 0.1 < geo.loc[3, "share_south_of_60th"] < 0.5
    flags = geo["is_cbd_geometric"].to_dict()
    assert flags == {
        1: True,
        2: False,
        3: False,
        4: False,
        5: True,
        103: False,
    }
    assert geo.loc[1, "centroid_lat"] == pytest.approx(40.750, abs=1e-3)
    assert geo.loc[5, "area_sq_mi"] > 0


def trips_table(con):
    con.sql(
        "CREATE TABLE trips (pickup_datetime TIMESTAMP, "
        "pickup_zone_id INTEGER, dropoff_zone_id INTEGER, "
        "cbd_congestion_fee DOUBLE)"
    )
    rows = []
    jan2 = datetime(2025, 1, 2, 9)
    feb = datetime(2025, 2, 3, 9)
    rows += [(jan2, 1, 2, 0.0)] * 50
    rows += [(feb, 1, 2, 0.75)] * 600
    rows += [(feb, 2, 1, 1.5)] * 590
    rows += [(feb, 2, 1, None)] * 10
    rows += [(feb, 2, 2, 0.0)] * 400
    rows += [(feb, 4, 4, 0.0)] * 5
    con.executemany("INSERT INTO trips VALUES (?, ?, ?, ?)", rows)


def test_fee_shares_ignore_pre_fee_days():
    with duckdb.connect() as con:
        trips_table(con)
        fees = z.fee_shares(con).set_index("LocationID")
    assert fees.loc[1, "pickup_trips"] == 600
    assert fees.loc[1, "pickup_fee_share"] == 1.0
    assert fees.loc[1, "dropoff_trips"] == 600
    assert fees.loc[1, "dropoff_fee_share"] == pytest.approx(590 / 600, 1e-3)
    assert fees.loc[2, "pickup_fee_share"] == pytest.approx(590 / 1000)
    assert fees.loc[4, "pickup_trips"] == 5


def test_build_zone_table_checks(shapes, lookup):
    geo = z.geometric_cbd(shapes, lookup)
    fees = pd.DataFrame(
        {
            "LocationID": [1, 2, 3, 4, 5],
            "pickup_trips": [5000, 5000, 5000, 10, 5000],
            "pickup_fee_trips": [4950, 4800, 100, 0, 2500],
            "dropoff_trips": [5000, 5000, 5000, 10, 5000],
            "dropoff_fee_trips": [4900, 4750, 100, 0, 2500],
        }
    )
    for leg in ("pickup", "dropoff"):
        fees[f"{leg}_fee_share"] = (
            fees[f"{leg}_fee_trips"] / fees[f"{leg}_trips"]
        )
    table = z.build_zone_table(lookup, geo, fees).set_index("LocationID")
    assert len(table) == 9
    assert table.loc[1, "cbd_check"] == z.CHECK_AGREE
    assert table.loc[2, "cbd_check"] == z.CHECK_FEES_ONLY
    assert table.loc[3, "cbd_check"] == z.CHECK_AGREE
    assert table.loc[4, "cbd_check"] == z.CHECK_FEW_TRIPS
    assert table.loc[5, "cbd_check"] == z.CHECK_GEOMETRY_ONLY
    assert table.loc[6, "cbd_check"] == z.CHECK_FEW_TRIPS
    assert not table.loc[6, "has_geometry"]
    assert table.loc[103, "excluded_reason"].startswith("Governor")
    assert table["is_cbd"].tolist() == table["is_cbd_geometric"].tolist()


def test_overrides_change_only_final_flag(shapes, lookup, monkeypatch):
    monkeypatch.setattr(z, "CBD_OVERRIDES", {2: True})
    table = z.build_zone_table(
        lookup, z.geometric_cbd(shapes, lookup), None
    ).set_index("LocationID")
    assert table.loc[2, "is_cbd"]
    assert not table.loc[2, "is_cbd_geometric"]
    assert table.loc[1, "cbd_check"] == z.CHECK_NOT_RUN


def test_outputs(shapes, lookup, tmp_path):
    table = z.build_zone_table(lookup, z.geometric_cbd(shapes, lookup), None)
    gj = z.write_geojson(shapes, table, tmp_path / "agg" / z.GEOJSON_NAME)
    data = json.loads(gj.read_text())
    assert len(data["features"]) == 6
    props = {
        f["properties"]["LocationID"]: f["properties"]
        for f in data["features"]
    }
    assert props[1]["is_cbd"] is True
    ring = data["features"][0]["geometry"]["coordinates"][0]
    lon, lat = ring[0] if isinstance(ring[0][0], float) else ring[0][0]
    assert -75 < lon < -73 and 40 < lat < 41.5

    pq = z.write_zone_table(table, tmp_path / "agg" / z.ZONES_NAME)
    with duckdb.connect() as con:
        n = con.sql(f"SELECT count(*) FROM '{pq}'").fetchall()[0][0]
    assert n == 9

    png = z.plot_cbd_check(shapes, table, tmp_path / "fig" / "check.png")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    md = z.render_report(table)
    assert "## Result: 2 CBD zones" in md
    assert "| 3 | Border Test |" in md


def test_report_separates_unjudged_from_disagreements(shapes, lookup):
    geo = z.geometric_cbd(shapes, lookup)
    fees = pd.DataFrame(
        {
            "LocationID": [1, 2, 103],
            "pickup_trips": [5000, 5000, 40],
            "pickup_fee_trips": [4950, 1000, 30],
            "dropoff_trips": [5000, 5000, 40],
            "dropoff_fee_trips": [4950, 1000, 30],
        }
    )
    for leg in ("pickup", "dropoff"):
        fees[f"{leg}_fee_share"] = (
            fees[f"{leg}_fee_trips"] / fees[f"{leg}_trips"]
        )
    table = z.build_zone_table(lookup, geo, fees)
    md = z.render_report(table)
    disagreements = md.split("## Disagreements")[1].split("## Not judged")[0]
    assert "None." in disagreements
    unjudged = md.split("## Not judged")[1].split("## Manhattan zones")[0]
    assert "| 103 |" in unjudged


def test_main_end_to_end(raw_dir, tmp_path, capsys):
    db = tmp_path / "u.duckdb"
    with duckdb.connect(str(db)) as con:
        trips_table(con)
    out = tmp_path / "agg"
    reports = tmp_path / "reports"
    code = z.main(
        [
            "--raw-dir",
            str(raw_dir),
            "--db-path",
            str(db),
            "--out-dir",
            str(out),
            "--report-dir",
            str(reports),
            "--min-trips",
            "100",
        ]
    )
    assert code == 0
    assert (out / z.ZONES_NAME).exists()
    assert (out / z.GEOJSON_NAME).exists()
    assert (reports / "figures" / "cbd_zone_check.png").exists()
    text = (reports / "cbd_zone_check.md").read_text()
    assert "Disagreements between geometry and fees" in text
    assert "Manhattan CBD zone check" in capsys.readouterr().out
