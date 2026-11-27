"""Tests for src/models/trip_duration.py.

Zones: make_zones (zones.parquet, LocationID 1-265) plus a synthetic
taxi_zones.geojson grid of 263 small squares (zones 264/265 have no
polygon, like the real file). Trips: a DuckDB catalog with a ``trips``
view (canonical columns) whose durations depend on centroid distance and
rush hour, so a model has signal to find.
"""

from __future__ import annotations

import json

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.models import metrics as mt
from src.models import train_demand as td
from src.models import trip_duration as dur
from tests.test_anomalies import CANONICAL
from tests.test_build_features import make_zones

STEP = 0.01
QUICK = [("l2", "shallow"), ("l1", "deep")]


def grid_center(zone):
    i = zone - 1
    lat = 40.60 + (i // 20) * STEP + STEP / 2
    lon = -74.10 + (i % 20) * STEP + STEP / 2
    return lat, lon


def make_agg(agg_dir):
    agg_dir.mkdir(parents=True, exist_ok=True)
    make_zones(agg_dir / dur.ZONES_FILE)
    rows = []
    for z in range(1, 264):
        i = z - 1
        lon, lat = -74.10 + (i % 20) * STEP, 40.60 + (i // 20) * STEP
        rows.append({"LocationID": z,
                     "geometry": box(lon, lat, lon + STEP, lat + STEP)})
    gpd.GeoDataFrame(rows, crs="EPSG:4326").to_file(
        agg_dir / dur.GEOJSON_FILE, driver="GeoJSON"
    )
    return agg_dir


def make_trips(root, n=24_000, seed=5, test_scale=1.0):
    """test_scale multiplies test-period durations only (the hash key,
    and so the sample, is unchanged)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2025-01-01")
    pickup = start + pd.to_timedelta(rng.integers(0, 365 * 86_400, n),
                                     unit="s")
    pu = rng.integers(1, 266, n)
    do = np.where(rng.random(n) < 0.1, pu, rng.integers(1, 264, n))
    lat1, lon1 = zip(*(grid_center(min(z, 263)) for z in pu))
    lat2, lon2 = zip(*(grid_center(min(z, 263)) for z in do))
    dist = dur.haversine_mi(lat1, lon1, lat2, lon2)
    rush = np.isin(pickup.hour, [7, 8, 17, 18])
    minutes = 3 + 3.0 * dist * np.where(rush, 1.6, 1.0)
    minutes = minutes * np.exp(rng.normal(0, 0.15, n))
    target = np.where(pickup >= mt.SPLITS["test"][0],
                      minutes * test_scale, minutes)
    services = rng.choice(["yellow", "green", "hvfhv"], n, p=[.3, .1, .6])
    df = pd.DataFrame({
        "service_type": services, "provider_id": "1",
        "pickup_datetime": pickup,
        "dropoff_datetime": pickup + pd.to_timedelta(minutes, unit="m"),
        "pickup_zone_id": pu, "dropoff_zone_id": do,
        "trip_distance": np.round(dist * 1.3, 2),
        "trip_duration_minutes": target, "fare_amount": 10.0,
    })
    for col, _ in CANONICAL:
        if col not in df:
            df[col] = np.nan
    cols = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in CANONICAL)
    path = root / "trips.parquet"
    con = duckdb.connect()
    con.register("df", df)
    con.sql(f"COPY (SELECT {cols} FROM df) TO '{path.as_posix()}' "
            "(FORMAT parquet)")
    con.close()
    db = root / "catalog.duckdb"
    with duckdb.connect(str(db)) as con:
        con.sql("CREATE VIEW trips AS SELECT * FROM "
                f"read_parquet('{path.as_posix()}')")
    return db


def train_run(root, db, agg, **kwargs):
    kwargs.setdefault("sample_size", 15_000)
    kwargs.setdefault("max_rounds", 60)
    kwargs.setdefault("grid", QUICK)
    kwargs.setdefault("log", lambda *a, **k: None)
    return dur.run(db, agg, root / "models", root / "tables", **kwargs)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("dur")
    agg = make_agg(root / "agg")
    db = make_trips(root / "trips")
    (root / "models").mkdir()
    (root / "models" / td.MODELS_MANIFEST).write_text(json.dumps({
        "models": {"demand_lightgbm": {"task": "demand_forecast"}},
        "demand_winner": {"model": "lightgbm", "complete": True},
    }))
    return root, agg, db, train_run(root, db, agg, grid=None)


# -------------------------------------------------------------- contract
def test_features_are_pre_trip_only():
    banned = {"trip_distance", "fare_amount", "dropoff_datetime", "month",
              "total_amount", "tip_amount", dur.TARGET}
    assert not banned & set(dur.FEATURES)
    assert set(dur.CATEGORICAL) <= set(dur.FEATURES)
    assert "trip_distance" not in dur.sample_sql(10, 10).split("hash(")[0]
    assert len(dur.configs()) == 6


def test_haversine():
    assert dur.haversine_mi(40.0, -74.0, 41.0, -74.0) == pytest.approx(
        69.09, abs=0.05
    )
    assert dur.haversine_mi(40.7, -73.9, 40.7, -73.9) == 0.0


def test_zone_table_centroids(setup):
    _, agg, _, _ = setup
    zones, meta = dur.zone_table(agg)
    z = zones.set_index("zone_id")
    assert meta["zones_with_centroid"] == 263
    assert np.isnan(z.loc[265, "lat"])
    lat, lon = grid_center(57)
    assert z.loc[57, "lat"] == pytest.approx(lat, abs=1e-4)
    assert z.loc[57, "lon"] == pytest.approx(lon, abs=1e-4)
    assert set(meta["borough_codes"]) >= {"EWR", "Manhattan"}


def test_features_built_correctly(setup):
    _, agg, _, result = setup
    zones, _ = dur.zone_table(agg)
    test = result["frames"]["test"]
    same = test[test["same_zone"] == 1]
    assert (same["pickup_zone_id"] == same["dropoff_zone_id"]).all()
    assert (same.loc[same["pickup_zone_id"] < 264,
                     "centroid_distance_mi"] == 0).all()
    outside = test[(test["pickup_zone_id"] == 265)
                   | (test["dropoff_zone_id"] == 265)]
    assert len(outside) and outside["centroid_distance_mi"].isna().all()
    assert set(test["service"]) <= set(dur.SERVICE_CODES.values())
    thanks = pd.DataFrame({
        "service_type": ["yellow"],
        "pickup_datetime": [pd.Timestamp("2025-11-27 09:30")],
        "pickup_zone_id": [161], "dropoff_zone_id": [161],
        dur.TARGET: [10.0], "trip_hash": [1],
    })
    row = dur.add_features(thanks, zones).iloc[0]
    assert row["is_holiday"] == 1 and row["day_of_week"] == 3
    assert row["hour"] == 9 and row["split"] == "test"


# --------------------------------------------------------------- sample
def test_sample_size_window_and_determinism(setup):
    _, _, db, result = setup
    with duckdb.connect(str(db), read_only=True) as con:
        a, meta = dur.sample_trips(con, 15_000)
        b, _ = dur.sample_trips(con, 15_000)
    assert len(a) == 15_000
    pd.testing.assert_frame_equal(a, b)
    assert a["pickup_datetime"].min() >= mt.SPLITS["train"][0]
    assert a["pickup_datetime"].max() < mt.SPLITS["test"][1]
    kept = a["trip_hash"] % dur.an.HASH_BUCKETS < meta["buckets"]
    assert kept.all() and a["trip_hash"].is_monotonic_increasing
    sql = dur.sample_sql(meta["buckets"], 15_000).lower()
    assert sql.count("from trips") == 1
    assert "random(" not in sql and "setseed" not in sql
    assert sum(result["entry"]["sample"]["rows_by_split"].values()) == 15_000


def test_assign_split_boundaries():
    ts = pd.Series(pd.to_datetime([
        "2025-01-08 00:00", "2025-08-31 23:59", "2025-09-01 00:00",
        "2025-10-31 23:59", "2025-11-01 00:00", "2025-12-31 23:59",
    ]))
    assert dur.assign_split(ts).tolist() == [
        "train", "train", "validation", "validation", "test", "test",
    ]
    with pytest.raises(dur.DurationError):
        dur.assign_split(pd.Series(pd.to_datetime(["2025-01-03"])))


# -------------------------------------------------------------- baseline
def test_od_median_and_fallback():
    fit = pd.DataFrame({"pickup_zone_id": [1, 1, 1, 2],
                        "dropoff_zone_id": [2, 2, 2, 3],
                        dur.TARGET: [10.0, 12.0, 30.0, 5.0]})
    frame = pd.DataFrame({"pickup_zone_id": [1, 2, 9],
                          "dropoff_zone_id": [2, 3, 9]})
    assert dur.od_median(fit, frame).tolist() == [12.0, 5.0, 11.0]


def test_baseline_rows_follow_protocol(setup):
    _, _, _, result = setup
    f = result["frames"]
    rows = {(r["model"], r["split"]): r for r in result["rows"]}
    val = dur.score(f["validation"], dur.od_median(f["train"],
                                                   f["validation"]))
    both = pd.concat([f["train"], f["validation"]])
    test = dur.score(f["test"], dur.od_median(both, f["test"]))
    assert rows[("od_median", "validation")]["MAE"] == pytest.approx(
        val["MAE"])
    assert rows[("od_median", "test")]["MAE"] == pytest.approx(test["MAE"])
    assert rows[("od_median", "test")]["fit_on"] == "train+validation"


# -------------------------------------------------------------- LightGBM
def test_search_and_winner(setup):
    _, _, _, result = setup
    search = result["search"]
    assert len(search) == 6
    best = min(search, key=lambda r: r["MAE"])
    assert best["selected"] and sum(r["selected"] for r in search) == 1
    rows = {(r["model"], r["split"]): r for r in result["rows"]}
    assert rows[("lightgbm", "validation")]["MAE"] == pytest.approx(
        best["MAE"])
    assert result["entry"]["best_iteration"] == best["n_trees"]
    for split in dur.EVAL_SPLITS:
        assert rows[("lightgbm", split)]["MAE"] < rows[
            ("od_median", split)]["MAE"]


def test_refit_uses_fixed_trees(tmp_path, monkeypatch, setup):
    _, agg, db, _ = setup
    calls = []
    original = dur.fit

    def spy(objective, profile, train, validation=None, n_trees=None,
            **kwargs):
        out = original(objective, profile, train, validation, n_trees,
                       **kwargs)
        calls.append((len(train), validation is not None, n_trees, out[1]))
        return out

    monkeypatch.setattr(dur, "fit", spy)
    result = train_run(tmp_path, db, agg)
    sizes = result["entry"]["sample"]["rows_by_split"]
    assert [c[:2] for c in calls] == [
        (sizes["train"], True), (sizes["train"], True),
        (sizes["train"] + sizes["validation"], False),
    ]
    assert calls[-1][2] == result["entry"]["best_iteration"]


def test_tuning_never_sees_test(tmp_path, setup):
    _, agg, db, _ = setup
    a = train_run(tmp_path / "a", db, agg)
    shifted = make_trips(tmp_path / "s", test_scale=2.0)
    b = train_run(tmp_path / "b", shifted, agg)
    strip = [[{k: v for k, v in r.items() if k != "seconds"}
              for r in x["search"]] for x in (a, b)]
    assert strip[0] == strip[1]
    ra = {(r["model"], r["split"]): r for r in a["rows"]}
    rb = {(r["model"], r["split"]): r for r in b["rows"]}
    for model in ("lightgbm", "od_median"):
        assert ra[(model, "validation")] == rb[(model, "validation")]
        assert rb[(model, "test")]["MAE"] > ra[(model, "test")]["MAE"]


def test_model_saved_reloaded_and_registered(setup):
    root, _, _, result = setup
    path = root / "models" / dur.MODEL_FILE
    booster = td.load_model("lightgbm", path)
    test = result["frames"]["test"]
    again = dur.predict(booster, test, result["entry"]["best_iteration"])
    np.testing.assert_allclose(again, result["test_pred"], rtol=1e-6)
    manifest = json.loads((root / "models" / td.MODELS_MANIFEST)
                          .read_text())
    entry = manifest["models"][dur.MODEL_NAME]
    assert entry == result["entry"]
    assert entry["task"] == "trip_duration"
    assert entry["sha256"] == dur.sha256(path)
    assert entry["features"] == dur.FEATURES
    assert manifest["models"]["demand_lightgbm"] == {
        "task": "demand_forecast"}
    assert manifest["demand_winner"]["model"] == "lightgbm"


def test_tables(setup):
    root, _, _, _ = setup
    csv = pd.read_csv(root / "tables" / dur.METRICS_CSV)
    assert csv["model"].tolist() == ["od_median", "od_median",
                                     "lightgbm", "lightgbm"]
    md = (root / "tables" / dur.METRICS_MD).read_text()
    assert md.count("(selected)") == 1
    assert "no trip distance" in md and "% lower" in md
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_guards_and_main(setup, tmp_path, capsys):
    root, agg, db, _ = setup
    with pytest.raises(dur.DurationError, match="not found"):
        train_run(tmp_path, db, tmp_path / "no_agg")
    with pytest.raises(dur.DurationError, match="not found"):
        train_run(tmp_path, tmp_path / "missing.duckdb", agg)
    args = ["--db-path", str(db), "--agg-dir", str(agg),
            "--models-dir", str(tmp_path / "m"),
            "--tables-dir", str(tmp_path / "t"),
            "--sample-size", "8000", "--max-rounds", "20"]
    assert dur.main(args) == 0
    assert "OD-median baseline" in capsys.readouterr().out
    assert dur.main(args + ["--db-path", str(tmp_path / "x.duckdb")]) == 1
    assert "[FAIL]" in capsys.readouterr().err
