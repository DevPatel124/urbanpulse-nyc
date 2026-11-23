"""Tests for src/features/build_features.py on a dense synthetic panel.

The panel is written with build_panel.PANEL_SQL (same schema, order and
DST flag as the real build) from random counts; zones.parquet mimics the
real lookup (LocationID 1-265, 38 CBD zones).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.eda.build_aggregates import sha256
from src.features import build_features as bf
from src.features import build_panel as bp
from src.models import metrics as mt

BOROUGHS = ["Queens", "Bronx", "Manhattan", "Staten Island", "Brooklyn"]


def write_panel_manifest(panel_dir):
    path = panel_dir / bp.PANEL_FILENAME
    manifest = {
        "reconciliation": {"status": "PASS"},
        "panel": {"rows": bp.N_ROWS, "sha256": sha256(path)},
    }
    (panel_dir / bp.MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return path


def make_panel(panel_dir, seed=0.5):
    """Dense random panel + PASS manifest."""
    panel_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.sql(f"SELECT setseed({seed})")
    con.sql(
        f"CREATE TEMP TABLE {bp.COUNTS_TABLE} AS SELECT "
        "CAST(z AS INTEGER) AS zone_id, h AS pickup_hour, "
        "CAST(floor(random() * 20) AS BIGINT) AS yellow_trips, "
        "CAST(floor(random() * 3) AS BIGINT) AS green_trips, "
        "CAST(floor(random() * 60) AS BIGINT) AS hvfhv_trips, "
        "CAST(0 AS BIGINT) AS all_trips "
        "FROM range(1, 264) AS t(z), range(TIMESTAMP '2025-01-01', "
        "TIMESTAMP '2026-01-01', INTERVAL 1 HOUR) AS s(h)"
    )
    con.sql(
        f"UPDATE {bp.COUNTS_TABLE} "
        "SET all_trips = yellow_trips + green_trips + hvfhv_trips"
    )
    path = panel_dir / bp.PANEL_FILENAME
    con.sql(bp.PANEL_SQL.format(path=bp.sql_literal(str(path))))
    con.close()
    return write_panel_manifest(panel_dir)


def spike_panel(src_dir, dest_dir, zone, ts, n):
    """Copy a panel, setting one zone-hour's HVFHV and total trips."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    hit = f"zone_id = {zone} AND pickup_hour = TIMESTAMP '{ts}'"
    con = duckdb.connect()
    con.sql(
        "COPY (SELECT * REPLACE ("
        f"CASE WHEN {hit} THEN {n} ELSE hvfhv_trips END AS hvfhv_trips, "
        f"CASE WHEN {hit} THEN {n} + yellow_trips + green_trips "
        "ELSE total_trips END AS total_trips) "
        "FROM read_parquet("
        f"{bp.sql_literal(str(src_dir / bp.PANEL_FILENAME))}) "
        "ORDER BY zone_id, pickup_hour) "
        f"TO {bp.sql_literal(str(dest_dir / bp.PANEL_FILENAME))} "
        "(FORMAT parquet, COMPRESSION zstd)"
    )
    con.close()
    return write_panel_manifest(dest_dir)


def make_zones(path, cbd_limit=190, null_borough_zone=None):
    """Lookup-like zones: 38 CBD zones when cbd_limit = 190."""
    con = duckdb.connect()
    boroughs = "[" + ", ".join(f"'{b}'" for b in BOROUGHS) + "]"
    con.sql(
        "COPY (SELECT CAST(i AS INTEGER) AS LocationID, "
        f"CASE WHEN i = {null_borough_zone or -1} THEN NULL "
        "WHEN i = 1 THEN 'EWR' WHEN i = 264 THEN 'Unknown' "
        "WHEN i = 265 THEN 'N/A' "
        f"ELSE {boroughs}[1 + i % 5] END AS borough, "
        "'zone ' || i AS zone, "
        "CASE WHEN i = 1 THEN 'EWR' WHEN i IN (132, 138) THEN 'Airports' "
        "WHEN i % 5 = 2 THEN 'Yellow Zone' ELSE 'Boro Zone' END "
        "AS service_zone, "
        f"(i % 5 = 2 AND i < {cbd_limit}) AS is_cbd "
        "FROM range(1, 266) AS t(i)) "
        f"TO {bp.sql_literal(str(path))} (FORMAT parquet)"
    )
    con.close()
    return path


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("store")
    make_panel(root / "panel")
    zones = make_zones(root / "zones.parquet")
    manifest = bf.build_features(root / "panel", zones, root / "features")
    frames = {
        s: mt.load_split(s, features_dir=root / "features")
        for s in mt.SPLITS
    }
    return root, manifest, frames


def panel_frame(panel_path):
    con = duckdb.connect()
    df = con.sql(
        "SELECT zone_id, pickup_hour, total_trips FROM "
        f"read_parquet({bp.sql_literal(str(panel_path))}) "
        "ORDER BY zone_id, pickup_hour"
    ).df()
    con.close()
    return df


def test_split_constants_cover_year_after_warmup():
    start = datetime(2025, 1, 1) + timedelta(hours=mt.WARMUP_HOURS)
    assert mt.SPLITS["train"][0] == start
    assert mt.SPLITS["train"][1] == mt.SPLITS["validation"][0]
    assert mt.SPLITS["validation"][1] == mt.SPLITS["test"][0]
    assert mt.SPLITS["test"][1] == datetime(2026, 1, 1)
    hours = {s: mt.split_hours(s) for s in mt.SPLITS}
    assert hours == {"train": 5_664, "validation": 1_464, "test": 1_464}
    assert sum(hours.values()) == bp.N_HOURS - mt.WARMUP_HOURS


def test_feature_list_contract():
    assert len(bf.FEATURE_COLUMNS) == 21
    assert len(set(bf.FEATURE_COLUMNS)) == 21
    assert bf.LAG_FEATURES == [
        "lag_1h", "lag_2h", "lag_3h", "lag_24h", "lag_48h", "lag_168h",
    ]
    assert "cbd_fee_period" not in bf.FEATURE_COLUMNS
    assert set(bf.CATEGORICAL_FEATURES) <= set(bf.FEATURE_COLUMNS)
    assert set(bf.STORE_COLUMNS) == (
        set(bf.FEATURE_COLUMNS) | {"pickup_hour", mt.TARGET, mt.DST_FLAG}
    )


def test_split_rows_and_boundaries(store):
    _, manifest, frames = store
    for split, (start, end) in mt.SPLITS.items():
        df = frames[split]
        assert len(df) == mt.split_hours(split) * 263
        assert df["pickup_hour"].min() == start
        assert df["pickup_hour"].max() == end - timedelta(hours=1)
        assert df["zone_id"].nunique() == 263
        entry = manifest["splits"][split]
        assert entry["rows"] == len(df)
        assert entry["start"] == f"{start:%Y-%m-%d %H:%M:%S}"
        assert entry["end_exclusive"] == f"{end:%Y-%m-%d %H:%M:%S}"
    total = sum(len(f) for f in frames.values())
    assert total == 2_259_696


def test_files_sorted_by_hour_then_zone(store):
    _, _, frames = store
    for df in frames.values():
        keys = df[["pickup_hour", "zone_id"]]
        assert keys.equals(
            keys.sort_values(["pickup_hour", "zone_id"]).reset_index(
                drop=True
            )
        )


def test_dtypes_and_column_order(store):
    _, manifest, frames = store
    for df in frames.values():
        assert list(df.columns) == bf.STORE_COLUMNS
        for col in bf.LAG_FEATURES + bf.CALENDAR_FEATURES:
            assert df[col].dtype == np.int32, col
        for col in bf.ZONE_FEATURES + [mt.TARGET]:
            assert df[col].dtype == np.int32, col
        for col in bf.ROLLING_FEATURES:
            assert df[col].dtype == np.float32, col
        assert df[mt.DST_FLAG].dtype == bool
        assert not df.isna().any().any()
    assert manifest["feature_columns"] == bf.FEATURE_COLUMNS
    assert manifest["store_columns"] == bf.STORE_COLUMNS


@pytest.mark.parametrize("zone", [1, 132, 263])
def test_lags_and_rolling_match_pandas_oracle(store, zone):
    root, _, frames = store
    panel = panel_frame(root / "panel" / bp.PANEL_FILENAME)
    y = panel.loc[panel["zone_id"] == zone].set_index("pickup_hour")[
        mt.TARGET
    ].astype("float64")
    expected = pd.DataFrame(index=y.index)
    for h in bf.LAGS:
        expected[f"lag_{h}h"] = y.shift(h)
    past = y.shift(1)
    for w in bf.WINDOWS:
        expected[f"roll_mean_{w}h"] = past.rolling(w).mean()
        expected[f"roll_std_{w}h"] = past.rolling(w).std()
    got = pd.concat(frames.values())
    got = got.loc[got["zone_id"] == zone].set_index("pickup_hour")
    expected = expected.loc[got.index]
    for col in bf.LAG_FEATURES:
        np.testing.assert_array_equal(got[col], expected[col])
    for col in bf.ROLLING_FEATURES:
        np.testing.assert_allclose(
            got[col], expected[col], rtol=1e-6, atol=1e-4
        )


def test_no_future_leakage(store, tmp_path):
    """A spike at hour T changes no feature at hours <= T, only later."""
    root, _, frames = store
    spike_at = "2025-09-10 12:00:00"
    spike_panel(root / "panel", tmp_path / "panel", 132, spike_at, 5_000)
    bf.build_features(
        tmp_path / "panel", root / "zones.parquet", tmp_path / "features"
    )
    before = frames["validation"].set_index(["pickup_hour", "zone_id"])
    after = mt.load_split(
        "validation", features_dir=tmp_path / "features"
    ).set_index(["pickup_hour", "zone_id"])
    t = pd.Timestamp(spike_at)
    feats = bf.FEATURE_COLUMNS[:-4]
    upto = before.index.get_level_values("pickup_hour") <= t
    pd.testing.assert_frame_equal(before.loc[upto, feats],
                                  after.loc[upto, feats])
    nxt = (t + pd.Timedelta(hours=1), 132)
    panel = panel_frame(tmp_path / "panel" / bp.PANEL_FILENAME)
    spiked = panel.loc[
        (panel["zone_id"] == 132) & (panel["pickup_hour"] == t),
        mt.TARGET,
    ].item()
    assert spiked >= 5_000
    assert after.loc[nxt, "lag_1h"] == spiked
    assert after.loc[nxt, "lag_1h"] != before.loc[nxt, "lag_1h"]
    later = (t + pd.Timedelta(hours=168), 132)
    assert after.loc[later, "lag_168h"] == spiked
    other = (t + pd.Timedelta(hours=1), 133)
    assert after.loc[other, "lag_1h"] == before.loc[other, "lag_1h"]


@pytest.mark.parametrize(
    ("split", "ts", "column", "value"),
    [
        ("train", "2025-01-08 00:00:00", "day_of_week", 2),
        ("train", "2025-01-08 17:00:00", "hour", 17),
        ("train", "2025-07-04 09:00:00", "is_holiday", 1),
        ("train", "2025-07-05 09:00:00", "is_holiday", 0),
        ("train", "2025-07-05 09:00:00", "is_weekend", 1),
        ("validation", "2025-09-01 08:00:00", "is_holiday", 1),
        ("validation", "2025-09-01 08:00:00", "day_of_week", 0),
        ("validation", "2025-10-31 23:00:00", "month", 10),
        ("test", "2025-11-27 18:00:00", "is_holiday", 1),
        ("test", "2025-11-28 18:00:00", "is_holiday", 0),
        ("test", "2025-12-28 10:00:00", "day_of_week", 6),
        ("test", "2025-12-29 10:00:00", "is_weekend", 0),
    ],
)
def test_calendar_features(store, split, ts, column, value):
    _, _, frames = store
    df = frames[split]
    rows = df.loc[df["pickup_hour"] == pd.Timestamp(ts), column]
    assert len(rows) == 263
    assert (rows == value).all()


def test_holiday_hours_count(store):
    _, _, frames = store
    df = pd.concat(frames.values())
    holiday_days = df.loc[df["is_holiday"] == 1, "pickup_hour"].dt.date
    assert holiday_days.nunique() == 10
    assert (df["is_holiday"] == 1).sum() == 10 * 24 * 263


def test_zone_attributes(store):
    _, manifest, frames = store
    df = frames["test"]
    per_zone = df.groupby("zone_id")[
        ["borough_code", "service_zone_code", "is_cbd"]
    ].nunique()
    assert (per_zone == 1).all().all()
    zones = df.drop_duplicates("zone_id").set_index("zone_id")
    assert zones["is_cbd"].sum() == 38
    codes = manifest["category_codes"]
    assert codes["borough_code"] == {
        "Bronx": 0, "Brooklyn": 1, "EWR": 2, "Manhattan": 3,
        "Queens": 4, "Staten Island": 5,
    }
    assert zones.loc[1, "borough_code"] == codes["borough_code"]["EWR"]
    assert zones.loc[132, "service_zone_code"] == (
        codes["service_zone_code"]["Airports"]
    )


def test_dst_rows_by_split(store):
    _, manifest, frames = store
    assert {s: int(f[mt.DST_FLAG].sum()) for s, f in frames.items()} == {
        "train": 263, "validation": 0, "test": 263,
    }
    assert manifest["splits"]["test"]["dst_rows"] == 263


def test_manifest_contents(store):
    root, manifest, _ = store
    on_disk = json.loads(
        (root / "features" / bf.MANIFEST_FILENAME).read_text()
    )
    assert on_disk == manifest
    assert manifest["target"] == "total_trips"
    assert manifest["horizon_hours"] == 1
    assert manifest["warmup_hours"] == 168
    assert manifest["protocol"] == mt.PROTOCOL
    assert manifest["inputs"]["panel_sha256"] == sha256(
        root / "panel" / bp.PANEL_FILENAME
    )
    for split, entry in manifest["splits"].items():
        path = mt.split_path(split, root / "features")
        assert entry["sha256"] == sha256(path)
    assert sorted(p.name for p in (root / "features").iterdir()) == [
        "_manifest.json", "test.parquet", "train.parquet",
        "validation.parquet",
    ]


def test_panel_must_exist(tmp_path):
    zones = make_zones(tmp_path / "zones.parquet")
    with pytest.raises(bf.FeatureBuildError, match="no panel"):
        bf.build_features(tmp_path / "panel", zones, tmp_path / "out")


def test_panel_status_must_pass(tmp_path):
    make_panel(tmp_path / "panel")
    path = tmp_path / "panel" / bp.MANIFEST_FILENAME
    manifest = json.loads(path.read_text())
    manifest["reconciliation"]["status"] = "FAIL"
    path.write_text(json.dumps(manifest))
    zones = make_zones(tmp_path / "zones.parquet")
    with pytest.raises(bf.FeatureBuildError, match="not PASS"):
        bf.build_features(tmp_path / "panel", zones, tmp_path / "out")


def test_changed_panel_rejected(tmp_path):
    panel = make_panel(tmp_path / "panel")
    with panel.open("ab") as fh:
        fh.write(b"x")
    zones = make_zones(tmp_path / "zones.parquet")
    with pytest.raises(bf.FeatureBuildError, match="changed"):
        bf.build_features(tmp_path / "panel", zones, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cbd_limit": 200}, "40 CBD zones"),
        ({"null_borough_zone": 50}, "borough and service_zone"),
    ],
)
def test_bad_zones_keep_previous_store(store, tmp_path, kwargs, message):
    root, manifest, _ = store
    out = tmp_path / "features"
    good = bf.build_features(root / "panel", root / "zones.parquet", out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    bad = make_zones(tmp_path / "bad_zones.parquet", **kwargs)
    with pytest.raises(bf.FeatureBuildError, match=message):
        bf.build_features(root / "panel", bad, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert good["splits"]["train"]["sha256"] == (
        manifest["splits"]["train"]["sha256"]
    )


def test_missing_zone_rejected(tmp_path):
    make_panel(tmp_path / "panel")
    zones = make_zones(tmp_path / "zones.parquet")
    con = duckdb.connect()
    src = bp.sql_literal(str(zones))
    dest = bp.sql_literal(str(tmp_path / "zones_missing.parquet"))
    con.sql(
        f"COPY (SELECT * FROM read_parquet({src}) WHERE LocationID <> 7) "
        f"TO {dest} (FORMAT parquet)"
    )
    con.close()
    with pytest.raises(bf.FeatureBuildError, match="expected 263"):
        bf.build_features(
            tmp_path / "panel", tmp_path / "zones_missing.parquet",
            tmp_path / "out",
        )


def test_format_summary(store):
    _, manifest, _ = store
    text = bf.format_summary(manifest)
    assert "21 features" in text
    assert "1,489,632" in text
    assert "385,032" in text


def test_main_success_and_failure(store, tmp_path, capsys):
    root, _, _ = store
    args = [
        "--panel-dir", str(root / "panel"),
        "--zones-path", str(root / "zones.parquet"),
    ]
    assert bf.main(args + ["--output-dir", str(tmp_path / "ok")]) == 0
    assert "Feature store" in capsys.readouterr().out
    bad = ["--panel-dir", str(tmp_path / "missing"),
           "--zones-path", str(root / "zones.parquet"),
           "--output-dir", str(tmp_path / "bad")]
    assert bf.main(bad) == 1
    assert "[FAIL]" in capsys.readouterr().err
