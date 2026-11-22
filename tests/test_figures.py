"""Tests for src/eda/figures.py on aggregates built from nine trips."""

from __future__ import annotations

import duckdb
import geopandas as gpd
import pandas as pd
import pytest
from PIL import Image
from shapely.geometry import box

from src.eda import build_aggregates as ba
from src.eda import figures as fg
from tests.test_build_aggregates import ZONES, write_catalog, write_zones


def write_zone_extras(out_dir):
    """Add the fee-check columns zones.py writes, and a 4-zone GeoJSON."""
    zones = pd.DataFrame(
        ZONES,
        columns=["LocationID", "borough", "zone", "service_zone", "is_cbd"],
    )
    zones["pickup_trips"] = [1200, 900, 800, 50]
    zones["pickup_fee_share"] = [0.99, 0.97, 0.4, None]
    with duckdb.connect() as con:
        con.register("z", zones)
        con.sql(f"COPY z TO '{out_dir / 'zones.parquet'}' (FORMAT parquet)")
    squares = [
        box(-74.01, 40.70, -74.00, 40.71),
        box(-74.00, 40.70, -73.99, 40.71),
        box(-73.99, 40.78, -73.98, 40.79),
        box(-73.85, 40.70, -73.84, 40.71),
    ]
    geo = gpd.GeoDataFrame(
        zones[["LocationID", "borough", "zone", "service_zone", "is_cbd"]],
        geometry=squares,
        crs="EPSG:4326",
    )
    geo.to_file(out_dir / "taxi_zones.geojson", driver="GeoJSON")


@pytest.fixture(scope="module")
def agg_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("fig")
    db = write_catalog(root)
    out = root / "data" / "aggregates"
    write_zones(out)
    ba.run(db, out, memory_limit="512MB")
    write_zone_extras(out)
    return out


def test_make_all_writes_every_figure_at_300_dpi(agg_dir, tmp_path):
    written = fg.make_all(agg_dir, tmp_path / "figs")
    assert [w["name"] for w in written] == [f.name for f in fg.FIGURES]
    for item in written:
        with Image.open(item["path"]) as img:
            assert img.info["dpi"][0] == pytest.approx(300, abs=1)
            assert img.width > 500
    captions = (tmp_path / "figs" / fg.CAPTIONS_NAME).read_text()
    assert captions.count("**Figure 3.") == len(fg.FIGURES)


def test_make_all_only_skips_captions(agg_dir, tmp_path):
    written = fg.make_all(
        agg_dir, tmp_path / "one", names=["fig3_12_cbd_launch"], dpi=100
    )
    assert len(written) == 1
    assert not (tmp_path / "one" / fg.CAPTIONS_NAME).exists()


def test_missing_table_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="build the aggregates"):
        fg.load_table(tmp_path, "volume_daily")


def test_cbd_launch_summary(agg_dir):
    launch = fg.load_table(agg_dir, "cbd_launch")
    wide = fg.cbd_launch_summary(launch).set_index(
        ["service_type", "cbd_segment"]
    )
    row = wide.loc[("hvfhv", "cbd_inbound")]
    assert row["trips_per_day_pre"] == pytest.approx(1.0)
    assert row["trips_per_day_post"] == pytest.approx(1 / 3)
    assert row["trips_per_day_change_pct"] == pytest.approx(-66.667, 1e-3)
    assert row["cbd_fee_share_post"] == pytest.approx(1.0)


def test_days_per_weekday_2025():
    days = fg.days_per_weekday(2025)
    assert days.sum() == 365
    assert days[3] == 53
    assert set(days.drop(3)) == {52}


@pytest.mark.parametrize(
    "value, text",
    [(0.05, "0.05"), (1, "1"), (250, "250"), (1000, "1k"), (25000, "25k")],
)
def test_plain_number(value, text):
    assert fg._plain_number(value) == text


def test_share_text():
    assert fg._share_text(0.0004) == "<0.1%"
    assert fg._share_text(0.0) == "0.0%"
    assert fg._share_text(0.0071) == "0.7%"


def test_spread_keeps_order_and_gap():
    placed = fg._spread([11.8, 11.7, 8.7, 6.9], min_gap=1.1)
    assert placed[3] == 6.9 and placed[2] == 8.7
    assert placed[0] - placed[1] >= 1.1 - 1e-9
    assert placed[1] - placed[2] >= 1.1 - 1e-9
