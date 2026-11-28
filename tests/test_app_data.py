"""app/data.py: cached loaders, schema validation and error messages.

Synthetic inputs mirror the real dtypes from the Week 6 schema dump
(date32 dates, int16 zone ids, float32 trip features, nullable fares).
The last tests validate the committed inputs themselves.
"""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from app import data
from app.config import REPO_ROOT

AGG = "data/aggregates"


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _parquet(root, rel, frame):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _json(root, rel, obj):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _hours(start, n):
    return pd.date_range(start, periods=n, freq="h").astype("datetime64[us]")


@pytest.fixture
def root(tmp_path):
    """A minimal repository with every app input, real-schema dtypes."""
    ids = np.array([1, 79, 264], dtype="int32")
    _parquet(tmp_path, f"{AGG}/zones.parquet", pd.DataFrame({
        "LocationID": ids,
        "borough": ["EWR", "Manhattan", "Unknown"],
        "zone": ["Newark Airport", "East Village", "N/A"],
        "service_zone": ["EWR", "Yellow Zone", "N/A"],
        "is_cbd": [False, True, False],
        "has_geometry": [True, True, False],
        "area_sq_mi": [1.0, 0.5, np.nan],
    }))
    _json(tmp_path, f"{AGG}/taxi_zones.geojson", {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "LocationID": 79, "borough": "Manhattan",
                "zone": "East Village", "service_zone": "Yellow Zone",
                "is_cbd": True,
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-73.99, 40.72], [-73.98, 40.72],
                                 [-73.98, 40.73], [-73.99, 40.72]]],
            },
        }],
    })
    days = [date(2025, 1, 1), date(2025, 1, 2)]
    _parquet(tmp_path, f"{AGG}/volume_daily.parquet", pd.DataFrame({
        "service_type": ["yellow", "yellow"],
        "pickup_date": days,
        "pickup_weekday": np.array([3, 4], dtype="int64"),
        "n_trips": np.array([100, 120], dtype="int64"),
        "sum_distance_mi": [300.0, 360.0],
        "sum_duration_min": [1500.0, 1800.0],
        "n_fare": np.array([90, 110], dtype="int64"),
        "sum_fare": [1800.0, 2200.0],
        "n_cbd_fee": [0.0, 80.0],
        "sum_cbd_fee": [0.0, 60.0],
        "holiday": ["New Year's Day", None],
        "fee_period": ["pre_fee", "pre_fee"],
    }))
    _parquet(tmp_path, f"{AGG}/volume_hourly.parquet", pd.DataFrame({
        "service_type": ["hvfhv"],
        "pickup_month": np.array([1], dtype="int64"),
        "pickup_weekday": np.array([3], dtype="int64"),
        "pickup_hour": np.array([8], dtype="int64"),
        "n_trips": np.array([500], dtype="int64"),
    }))
    zone_cols = {
        "direction": ["pickup", "dropoff"],
        "service_type": ["green", "green"],
        "LocationID": np.array([79, 79], dtype="int32"),
    }
    _parquet(tmp_path, f"{AGG}/zone_stats.parquet", pd.DataFrame({
        **zone_cols,
        "n_trips": np.array([10, 12], dtype="int64"),
        "avg_distance_mi": [2.0, 2.1],
        "avg_duration_min": [12.0, 13.0],
        "avg_fare": [15.0, 16.0],
    }))
    _parquet(tmp_path, f"{AGG}/zone_hourly.parquet", pd.DataFrame({
        **zone_cols,
        "day_type": ["weekday", "weekend/holiday"],
        "pickup_hour": np.array([0, 23], dtype="int64"),
        "n_trips": np.array([3, 4], dtype="int64"),
    }))
    _parquet(tmp_path, f"{AGG}/cbd_monthly.parquet", pd.DataFrame({
        "service_type": ["yellow"],
        "pickup_month": np.array([1], dtype="int64"),
        "cbd_segment": ["cbd_internal"],
        "n_trips": [1000.0],
        "sum_distance_mi": [2000.0],
        "sum_duration_min": [15000.0],
    }))
    _parquet(tmp_path, f"{AGG}/forecast_test.parquet", pd.DataFrame({
        "zone_id": np.array([79, 79, 1], dtype="int16"),
        "pickup_hour": _hours("2025-11-02 00:00", 3),
        "actual": np.array([10, 20, 0], dtype="int32"),
        "predicted": np.array([12.5, 18.0, 0.3], dtype="float32"),
        "is_dst_transition": [False, True, False],
    }))
    _parquet(tmp_path, f"{AGG}/demand_spikes.parquet", pd.DataFrame({
        "zone_id": np.array([79], dtype="int16"),
        "pickup_hour": _hours("2025-11-27 13:00", 1),
        "actual": np.array([50], dtype="int32"),
        "predicted": np.array([20.0], dtype="float32"),
        "residual": np.array([30.0], dtype="float32"),
        "z": np.array([6.1], dtype="float32"),
        "event_id": np.array([1], dtype="int32"),
    }))
    f32 = "float32"
    _parquet(tmp_path, f"{AGG}/anomalous_trips.parquet", pd.DataFrame({
        "service_type": ["yellow", "hvfhv"],
        "method": ["both", "robust_z"],
        "pickup_datetime": _hours("2025-03-01 10:00", 2),
        "pickup_zone_id": np.array([79, 265], dtype="int16"),
        "dropoff_zone_id": np.array([79, 1], dtype="int16"),
        "duration_min": np.array([0.2, 90.0], dtype=f32),
        "distance_mi": np.array([0.0, 64.0], dtype=f32),
        "speed_mph": np.array([0.0, 42.7], dtype=f32),
        "fare_usd": np.array([40.0, np.nan], dtype=f32),
        "fare_per_mile": np.array([400.0, np.nan], dtype=f32),
        "if_score": np.array([0.7, np.nan], dtype=f32),
        "if_flag": [True, False],
        "z_max": np.array([9.0, 4.0], dtype=f32),
        "z_feature": ["fare_per_mile", "distance_mi"],
        "z_direction": ["high", "high"],
        "z_flag": [True, True],
    }))
    _json(tmp_path, f"{AGG}/_manifest.json", {
        "built_at": "2026-11-20T23:17:58+00:00", "source_trips": 220,
    })
    _json(tmp_path, f"{AGG}/forecast_test_manifest.json", {
        "model": "lightgbm", "label": "LightGBM",
        "selected_by": "lowest validation MAE",
        "fit_on": "train+validation", "first_hour": "2025-11-01 00:00:00",
        "last_hour": "2025-12-31 23:00:00", "mape_note": "MAPE note",
        "test_metrics": {"n": 2, "n_nonzero": 1, "MAE": 2.25,
                         "RMSE": 2.3, "MAPE": 25.0, "WAPE": 15.0},
    })
    _json(tmp_path, f"{AGG}/demand_spikes_manifest.json", {
        "rule": {"z": "0.6745 * ..."}, "scored_zone_hours": 2,
        "flagged_zone_hours": 1, "flag_rate_pct": 50.0, "events": 1,
        "zones_with_mad_floor": 0,
    })
    _json(tmp_path, f"{AGG}/anomalous_trips_manifest.json", {
        "rows_by_method": {"both": 1, "robust_z": 1, "isolation_forest": 0},
        "sample": {"size_per_service": 150000},
        "isolation_forest": {"contamination": 0.01},
        "robust_z": {"rule": "|z| >= 3.5"},
    })
    tables = tmp_path / "reports" / "tables"
    tables.mkdir(parents=True)
    pd.DataFrame({
        "model": ["ridge", "lightgbm"], "label": ["Ridge", "LightGBM"],
        "split": ["test", "test"],
        "fit_on": ["train+validation"] * 2, "n": [2, 2],
        "n_nonzero": [1, 1], "MAE": [3.0, 2.25], "RMSE": [3.1, 2.3],
        "MAPE": [30.0, 25.0], "WAPE": [20.0, 15.0],
    }).to_csv(tables / "model_metrics.csv", index=False)
    pd.DataFrame({
        "service_type": ["yellow", "yellow"],
        "group": ["all sampled", "isolation_forest"], "n": [150000, 1428],
        "median_duration_min": [13.65, 0.2],
        "median_distance_mi": [1.86, 0.0],
        "median_speed_mph": [9.33, 0.0],
        "median_fare_per_mile": [7.31, 400.0],
        "median_fare_usd": [14.51, 40.8],
    }).to_csv(tables / "trip_anomaly_profiles.csv", index=False)
    _json(tmp_path, "reports/data_quality_report.json", {
        "totals": {"rows_in": 260, "rows_removed": 20, "rows_kept": 240,
                   "fare_offsets_kept": 5, "reconciles": True},
        "files": [
            {"service": "yellow", "month": 1, "rows_in": 100,
             "rows_kept": 90, "fare_offsets_kept": 5},
            {"service": "yellow", "month": 2, "rows_in": 60,
             "rows_kept": 55, "fare_offsets_kept": 0},
            {"service": "hvfhv", "month": 1, "rows_in": 100,
             "rows_kept": 95, "fare_offsets_kept": 0},
        ],
    })
    return tmp_path


# ------------------------------------------------------------ happy path
def test_check_all_passes_on_valid_inputs(root):
    assert data.check_all(root) == []


def test_every_source_has_a_loader():
    assert set(data.LOADERS) == set(data.SOURCES)


def test_loaders_normalise_dtypes(root):
    daily = data.load_volume_daily(root)
    assert pd.api.types.is_datetime64_any_dtype(daily["pickup_date"])
    assert data.load_zones(root)["LocationID"].dtype == "int32"
    assert data.load_zone_stats(root)["LocationID"].dtype == "int32"
    assert data.load_zone_hourly(root)["LocationID"].dtype == "int32"
    fc = data.load_forecast_test(root)
    assert fc["zone_id"].dtype == "int32"
    assert fc["is_dst_transition"].dtype == bool
    assert data.load_demand_spikes(root)["zone_id"].dtype == "int32"
    trips = data.load_anomalous_trips(root)
    assert trips["pickup_zone_id"].dtype == "int32"
    assert trips["fare_usd"].isna().sum() == 1


def test_parquet_reads_only_required_columns(root):
    zones = data.load_zones(root)
    assert list(zones.columns) == list(data.SOURCES["zones"].required)
    daily = data.load_volume_daily(root)
    assert "fee_period" not in daily.columns


def test_forecast_sorted_by_zone_then_hour(root):
    fc = data.load_forecast_test(root)
    assert fc["zone_id"].tolist() == [1, 79, 79]
    assert fc[fc["zone_id"] == 79]["pickup_hour"].is_monotonic_increasing


def test_taxi_zones_returns_feature_collection(root):
    gj = data.load_taxi_zones(root)
    assert gj["features"][0]["properties"]["LocationID"] == 79


def test_app_summary(root):
    s = data.app_summary(root)
    assert s["study_start"] == date(2025, 1, 1)
    assert s["study_end"] == date(2025, 1, 2)
    assert s["total_trips"] == 220
    assert s["built_at"] == "2026-11-20"


def test_data_quality_by_service(root):
    by_service, totals = data.load_data_quality(root)
    assert by_service["service_type"].tolist() == ["yellow", "hvfhv"]
    yellow = by_service.iloc[0]
    assert yellow["rows_in"] == 160
    assert yellow["rows_kept"] == 145
    assert yellow["rows_removed"] == 15
    assert yellow["fare_offsets_kept"] == 5
    assert yellow["retained_pct"] == pytest.approx(90.625)
    assert totals["rows_kept"] == 240


# ------------------------------------------------------------ failures
@pytest.mark.parametrize("name", list(data.SOURCES))
def test_missing_file_names_rebuild_command(root, name):
    (root / data.SOURCES[name].relpath).unlink()
    with pytest.raises(data.DataFileError) as info:
        data.LOADERS[name](root)
    err = info.value
    assert err.problem == "is missing"
    assert err.relpath == data.SOURCES[name].relpath
    assert err.command == data.SOURCES[name].command
    assert err.command.startswith("python -m src.")
    assert f"```\n{err.command}\n```" in err.markdown()


def test_check_all_reports_each_problem(root):
    (root / data.SOURCES["zones"].relpath).unlink()
    (root / data.SOURCES["model_metrics"].relpath).unlink()
    problems = data.check_all(root)
    assert sorted(p.relpath for p in problems) == sorted([
        data.SOURCES["zones"].relpath,
        data.SOURCES["model_metrics"].relpath,
    ])


def test_missing_parquet_column(root):
    rel = data.SOURCES["forecast_test"].relpath
    frame = pd.read_parquet(root / rel).drop(columns="predicted")
    frame.to_parquet(root / rel, index=False)
    with pytest.raises(data.DataFileError, match="predicted"):
        data.load_forecast_test(root)


def test_empty_parquet(root):
    rel = data.SOURCES["demand_spikes"].relpath
    pd.read_parquet(root / rel).iloc[0:0].to_parquet(root / rel, index=False)
    with pytest.raises(data.DataFileError, match="has no rows"):
        data.load_demand_spikes(root)


def test_corrupt_parquet(root):
    (root / data.SOURCES["zone_stats"].relpath).write_bytes(b"not parquet")
    with pytest.raises(data.DataFileError, match="not readable Parquet"):
        data.load_zone_stats(root)


def test_missing_csv_column(root):
    path = root / data.SOURCES["model_metrics"].relpath
    pd.read_csv(path).drop(columns="WAPE").to_csv(path, index=False)
    with pytest.raises(data.DataFileError, match="WAPE"):
        data.load_model_metrics(root)


def test_invalid_json(root):
    (root / data.SOURCES["spikes_manifest"].relpath).write_text("{oops")
    with pytest.raises(data.DataFileError, match="not readable JSON"):
        data.load_manifest("spikes_manifest", root)


def test_manifest_missing_key(root):
    path = root / data.SOURCES["trips_manifest"].relpath
    obj = json.loads(path.read_text())
    del obj["rows_by_method"]
    path.write_text(json.dumps(obj))
    with pytest.raises(data.DataFileError, match="rows_by_method"):
        data.load_manifest("trips_manifest", root)


def test_forecast_manifest_missing_metric(root):
    path = root / data.SOURCES["forecast_manifest"].relpath
    obj = json.loads(path.read_text())
    del obj["test_metrics"]["WAPE"]
    path.write_text(json.dumps(obj))
    with pytest.raises(data.DataFileError, match="test_metrics"):
        data.load_manifest("forecast_manifest", root)


def test_load_manifest_rejects_non_manifest(root):
    with pytest.raises(ValueError):
        data.load_manifest("zones", root)


def test_geojson_missing_property(root):
    path = root / data.SOURCES["taxi_zones"].relpath
    obj = json.loads(path.read_text())
    del obj["features"][0]["properties"]["LocationID"]
    path.write_text(json.dumps(obj))
    with pytest.raises(data.DataFileError, match="LocationID"):
        data.load_taxi_zones(root)


def test_geojson_without_features(root):
    _json(root, data.SOURCES["taxi_zones"].relpath,
          {"type": "FeatureCollection", "features": []})
    with pytest.raises(data.DataFileError, match="no features"):
        data.load_taxi_zones(root)


def test_data_quality_totals_must_reconcile(root):
    path = root / data.SOURCES["data_quality"].relpath
    obj = json.loads(path.read_text())
    obj["totals"]["rows_kept"] += 1
    path.write_text(json.dumps(obj))
    with pytest.raises(data.DataFileError, match="do not add up"):
        data.load_data_quality(root)


def test_data_quality_file_entry_without_service(root):
    path = root / data.SOURCES["data_quality"].relpath
    obj = json.loads(path.read_text())
    del obj["files"][0]["service"]
    path.write_text(json.dumps(obj))
    with pytest.raises(data.DataFileError, match="service"):
        data.load_data_quality(root)


# ------------------------------------------------- committed real inputs
needs_real = pytest.mark.skipif(
    not (REPO_ROOT / AGG / "_manifest.json").exists(),
    reason="committed data/aggregates not present",
)


@needs_real
def test_committed_inputs_pass_validation():
    problems = data.check_all()
    assert problems == [], [str(p) for p in problems]


@needs_real
def test_committed_inputs_match_week5_counts():
    assert len(data.load_forecast_test()) == 385_032
    assert len(data.load_demand_spikes()) == 8_415
    assert len(data.load_anomalous_trips()) == 27_303
    assert len(data.load_taxi_zones()["features"]) == 263
    manifest = data.load_manifest("aggregates_manifest")
    daily = data.load_volume_daily()
    assert int(daily["n_trips"].sum()) == manifest["source_trips"]
    by_service, totals = data.load_data_quality()
    assert int(by_service["rows_kept"].sum()) == manifest["source_trips"]
    metrics = data.load_manifest("forecast_manifest")["test_metrics"]
    assert metrics["n"] == 384_769


def test_trips_manifest_missing_contamination(root):
    path = root / data.SOURCES["trips_manifest"].relpath
    obj = json.loads(path.read_text())
    del obj["isolation_forest"]["contamination"]
    path.write_text(json.dumps(obj))
    with pytest.raises(data.DataFileError, match="contamination"):
        data.load_manifest("trips_manifest", root)
