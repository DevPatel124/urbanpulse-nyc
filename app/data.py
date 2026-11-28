"""The app's single data-access layer.

Every file the app reads is declared once in ``SOURCES``: its path relative
to the repository root, the columns (or JSON keys) the pages rely on and
the command that rebuilds it. Loaders are cached with ``st.cache_data``,
check that the file exists and has the required schema before reading,
read only the required Parquet columns, and normalise key dtypes. Any
problem raises ``DataFileError``; ``app/streamlit_app.py`` renders it with
``st.error`` and the rebuild command instead of a traceback.

Pages never open files themselves. The app reads only committed inputs:
``data/aggregates/`` plus three small report files. It never touches
data/urbanpulse.duckdb, data/features, data/predictions or models/.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from app.config import REPO_ROOT, SERVICES

AGG = "data/aggregates"
BUILD_ZONES = "python -m src.eda.zones"
BUILD_AGGREGATES = "python -m src.eda.build_aggregates"
EVALUATE = "python -m src.models.evaluate"
ANOMALIES = "python -m src.models.anomalies"
VALIDATE = "python -m src.processing.validate"


class DataFileError(Exception):
    """An app input is missing, unreadable or lacks required fields."""

    def __init__(self, relpath: str, problem: str, command: str) -> None:
        self.relpath = relpath
        self.problem = problem
        self.command = command
        super().__init__(
            f"{relpath} {problem}. Rebuild it from the repository root "
            f"with: {command}"
        )

    def markdown(self) -> str:
        return (
            f"**Data file problem:** `{self.relpath}` {self.problem}.\n\n"
            "Rebuild it from the repository root, then reload the page:\n\n"
            f"```\n{self.command}\n```"
        )


@dataclass(frozen=True)
class Source:
    relpath: str
    command: str
    required: tuple[str, ...]


SOURCES: dict[str, Source] = {
    "zones": Source(
        f"{AGG}/zones.parquet",
        BUILD_ZONES,
        (
            "LocationID",
            "borough",
            "zone",
            "service_zone",
            "is_cbd",
            "has_geometry",
        ),
    ),
    # For the GeoJSON, "required" lists feature properties.
    "taxi_zones": Source(
        f"{AGG}/taxi_zones.geojson",
        BUILD_ZONES,
        ("LocationID", "borough", "zone", "is_cbd"),
    ),
    "volume_daily": Source(
        f"{AGG}/volume_daily.parquet",
        BUILD_AGGREGATES,
        (
            "service_type",
            "pickup_date",
            "pickup_weekday",
            "n_trips",
            "sum_distance_mi",
            "sum_duration_min",
            "n_fare",
            "sum_fare",
            "n_cbd_fee",
            "sum_cbd_fee",
            "holiday",
        ),
    ),
    "volume_hourly": Source(
        f"{AGG}/volume_hourly.parquet",
        BUILD_AGGREGATES,
        (
            "service_type",
            "pickup_month",
            "pickup_weekday",
            "pickup_hour",
            "n_trips",
        ),
    ),
    "zone_stats": Source(
        f"{AGG}/zone_stats.parquet",
        BUILD_AGGREGATES,
        (
            "direction",
            "service_type",
            "LocationID",
            "n_trips",
            "avg_distance_mi",
            "avg_duration_min",
            "avg_fare",
        ),
    ),
    "zone_hourly": Source(
        f"{AGG}/zone_hourly.parquet",
        BUILD_AGGREGATES,
        (
            "direction",
            "service_type",
            "LocationID",
            "day_type",
            "pickup_hour",
            "n_trips",
        ),
    ),
    "cbd_monthly": Source(
        f"{AGG}/cbd_monthly.parquet",
        BUILD_AGGREGATES,
        (
            "service_type",
            "pickup_month",
            "cbd_segment",
            "n_trips",
            "sum_distance_mi",
            "sum_duration_min",
        ),
    ),
    "forecast_test": Source(
        f"{AGG}/forecast_test.parquet",
        EVALUATE,
        ("zone_id", "pickup_hour", "actual", "predicted", "is_dst_transition"),
    ),
    "demand_spikes": Source(
        f"{AGG}/demand_spikes.parquet",
        ANOMALIES,
        (
            "zone_id",
            "pickup_hour",
            "actual",
            "predicted",
            "residual",
            "z",
            "event_id",
        ),
    ),
    "anomalous_trips": Source(
        f"{AGG}/anomalous_trips.parquet",
        ANOMALIES,
        (
            "service_type",
            "method",
            "pickup_datetime",
            "pickup_zone_id",
            "dropoff_zone_id",
            "duration_min",
            "distance_mi",
            "speed_mph",
            "fare_usd",
            "fare_per_mile",
            "if_score",
            "if_flag",
            "z_max",
            "z_feature",
            "z_direction",
            "z_flag",
        ),
    ),
    "aggregates_manifest": Source(
        f"{AGG}/_manifest.json",
        BUILD_AGGREGATES,
        ("source_trips", "built_at"),
    ),
    "forecast_manifest": Source(
        f"{AGG}/forecast_test_manifest.json",
        EVALUATE,
        (
            "model",
            "label",
            "selected_by",
            "fit_on",
            "first_hour",
            "last_hour",
            "test_metrics",
            "mape_note",
        ),
    ),
    "spikes_manifest": Source(
        f"{AGG}/demand_spikes_manifest.json",
        ANOMALIES,
        (
            "rule",
            "scored_zone_hours",
            "flagged_zone_hours",
            "flag_rate_pct",
            "events",
            "zones_with_mad_floor",
        ),
    ),
    "trips_manifest": Source(
        f"{AGG}/anomalous_trips_manifest.json",
        ANOMALIES,
        ("rows_by_method", "sample", "isolation_forest", "robust_z"),
    ),
    "model_metrics": Source(
        "reports/tables/model_metrics.csv",
        EVALUATE,
        (
            "model",
            "label",
            "split",
            "fit_on",
            "n",
            "n_nonzero",
            "MAE",
            "RMSE",
            "MAPE",
            "WAPE",
        ),
    ),
    "trip_anomaly_profiles": Source(
        "reports/tables/trip_anomaly_profiles.csv",
        ANOMALIES,
        (
            "service_type",
            "group",
            "n",
            "median_duration_min",
            "median_distance_mi",
            "median_speed_mph",
            "median_fare_per_mile",
            "median_fare_usd",
        ),
    ),
    "data_quality": Source(
        "reports/data_quality_report.json",
        VALIDATE,
        ("totals", "files"),
    ),
}

TEST_METRIC_KEYS = ("n", "n_nonzero", "MAE", "RMSE", "MAPE", "WAPE")
DQ_FILE_KEYS = ("service", "rows_in", "rows_kept", "fare_offsets_kept")
DQ_TOTAL_KEYS = ("rows_in", "rows_kept", "rows_removed")


# ------------------------------------------------------- uncached readers
def _fail(name: str, problem: str) -> DataFileError:
    src = SOURCES[name]
    return DataFileError(src.relpath, problem, src.command)


def _existing(name: str, root: Path) -> Path:
    path = Path(root) / SOURCES[name].relpath
    if not path.is_file():
        raise _fail(name, "is missing")
    return path


def _check_fields(name: str, present, kind: str) -> None:
    missing = [c for c in SOURCES[name].required if c not in set(present)]
    if missing:
        raise _fail(name, f"is missing required {kind} {missing}")


def read_parquet(name: str, root: Path = REPO_ROOT) -> pd.DataFrame:
    """Read the required columns of a Parquet source, schema-checked."""
    path = _existing(name, root)
    try:
        names = pq.read_schema(path).names
    except (OSError, ValueError) as exc:
        raise _fail(name, f"is not readable Parquet ({exc})") from exc
    _check_fields(name, names, "columns")
    df = pd.read_parquet(path, columns=list(SOURCES[name].required))
    if df.empty:
        raise _fail(name, "has no rows")
    return df


def read_csv(name: str, root: Path = REPO_ROOT) -> pd.DataFrame:
    """Read a CSV source and check its required columns."""
    path = _existing(name, root)
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        raise _fail(name, f"is not readable CSV ({exc})") from exc
    _check_fields(name, df.columns, "columns")
    if df.empty:
        raise _fail(name, "has no rows")
    return df


def read_json(name: str, root: Path = REPO_ROOT) -> dict:
    """Read a JSON object source and check its required top-level keys."""
    path = _existing(name, root)
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _fail(name, f"is not readable JSON ({exc})") from exc
    if not isinstance(obj, dict):
        raise _fail(name, "is not a JSON object")
    _check_fields(name, obj, "keys")
    return obj


def read_json_raw(name: str, root: Path = REPO_ROOT) -> dict:
    """Read a JSON source without a top-level key check (GeoJSON)."""
    path = _existing(name, root)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _fail(name, f"is not readable JSON ({exc})") from exc


# ------------------------------------------------------- pure helpers
def data_quality_by_service(report: dict) -> pd.DataFrame:
    """Raw vs validated rows per service from the report's ``files`` list.

    Returns one row per service (in ``SERVICES`` order) with rows_in,
    rows_kept, rows_removed, retained_pct and fare_offsets_kept.
    """
    files = pd.DataFrame(report["files"])
    cols = ["rows_in", "rows_kept", "fare_offsets_kept"]
    out = (
        files.groupby("service")[cols]
        .sum()
        .reindex(list(SERVICES))
        .dropna()
        .astype("int64")
    )
    out["rows_removed"] = out["rows_in"] - out["rows_kept"]
    out["retained_pct"] = 100.0 * out["rows_kept"] / out["rows_in"]
    out.index.name = "service_type"
    return out.reset_index()


# ------------------------------------------------------- cached loaders
@st.cache_data(show_spinner=False)
def load_zones(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("zones", root)
    df["LocationID"] = df["LocationID"].astype("int32")
    return df.sort_values("LocationID", ignore_index=True)


@st.cache_data(show_spinner=False)
def load_taxi_zones(root: Path = REPO_ROOT) -> dict:
    """The zone polygons as a GeoJSON FeatureCollection (EPSG:4326)."""
    gj = read_json_raw("taxi_zones", root)
    feats = gj.get("features") if isinstance(gj, dict) else None
    if not feats:
        raise _fail("taxi_zones", "has no features")
    _check_fields(
        "taxi_zones", feats[0].get("properties") or {}, "properties"
    )
    return gj


@st.cache_data(show_spinner=False)
def load_volume_daily(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("volume_daily", root)
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])
    return df.sort_values(["service_type", "pickup_date"], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_volume_hourly(root: Path = REPO_ROOT) -> pd.DataFrame:
    return read_parquet("volume_hourly", root)


@st.cache_data(show_spinner=False)
def load_zone_stats(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("zone_stats", root)
    df["LocationID"] = df["LocationID"].astype("int32")
    return df


@st.cache_data(show_spinner=False)
def load_zone_hourly(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("zone_hourly", root)
    df["LocationID"] = df["LocationID"].astype("int32")
    return df


@st.cache_data(show_spinner=False)
def load_cbd_monthly(root: Path = REPO_ROOT) -> pd.DataFrame:
    return read_parquet("cbd_monthly", root)


@st.cache_data(show_spinner=False)
def load_forecast_test(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("forecast_test", root)
    df["zone_id"] = df["zone_id"].astype("int32")
    return df.sort_values(["zone_id", "pickup_hour"], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_demand_spikes(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("demand_spikes", root)
    df["zone_id"] = df["zone_id"].astype("int32")
    return df.sort_values(["pickup_hour", "zone_id"], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_anomalous_trips(root: Path = REPO_ROOT) -> pd.DataFrame:
    df = read_parquet("anomalous_trips", root)
    for col in ("pickup_zone_id", "dropoff_zone_id"):
        df[col] = df[col].astype("int32")
    return df


@st.cache_data(show_spinner=False)
def load_manifest(name: str, root: Path = REPO_ROOT) -> dict:
    """One of the four manifests; forecast test_metrics keys checked."""
    if not name.endswith("manifest"):
        raise ValueError(f"{name} is not a manifest source")
    obj = read_json(name, root)
    if name == "trips_manifest":
        ok = isinstance(obj["isolation_forest"], dict) and isinstance(
            obj["sample"], dict
        )
        if not ok or "contamination" not in obj["isolation_forest"] or (
            "size_per_service" not in obj["sample"]
        ):
            raise _fail(
                name,
                "lacks isolation_forest.contamination or "
                "sample.size_per_service",
            )
    if name == "forecast_manifest":
        metrics = obj.get("test_metrics")
        if not isinstance(metrics, dict) or any(
            k not in metrics for k in TEST_METRIC_KEYS
        ):
            raise _fail(
                name, f"test_metrics lacks one of {list(TEST_METRIC_KEYS)}"
            )
    return obj


@st.cache_data(show_spinner=False)
def load_model_metrics(root: Path = REPO_ROOT) -> pd.DataFrame:
    return read_csv("model_metrics", root)


@st.cache_data(show_spinner=False)
def load_trip_anomaly_profiles(root: Path = REPO_ROOT) -> pd.DataFrame:
    return read_csv("trip_anomaly_profiles", root)


@st.cache_data(show_spinner=False)
def load_data_quality(root: Path = REPO_ROOT) -> tuple[pd.DataFrame, dict]:
    """(per-service table, totals) from the data-quality report.

    Fails if the per-file counts do not add up to the report's totals.
    """
    report = read_json("data_quality", root)
    files = report["files"]
    if not isinstance(files, list) or not files:
        raise _fail("data_quality", "has an empty files list")
    bad = [k for k in DQ_FILE_KEYS if any(k not in f for f in files)]
    if bad:
        raise _fail("data_quality", f"has file entries without {bad}")
    totals = report["totals"]
    if any(k not in totals for k in DQ_TOTAL_KEYS):
        raise _fail("data_quality", f"totals lack one of {DQ_TOTAL_KEYS}")
    by_service = data_quality_by_service(report)
    for col in ("rows_in", "rows_kept"):
        if int(by_service[col].sum()) != int(totals[col]):
            raise _fail(
                "data_quality",
                f"has per-file {col} that do not add up to its totals",
            )
    return by_service, dict(totals)


@st.cache_data(show_spinner=False)
def app_summary(root: Path = REPO_ROOT) -> dict:
    """Study window and total validated trips for the sidebar."""
    manifest = load_manifest("aggregates_manifest", root)
    daily = load_volume_daily(root)
    return {
        "study_start": daily["pickup_date"].min().date(),
        "study_end": daily["pickup_date"].max().date(),
        "total_trips": int(manifest["source_trips"]),
        "built_at": str(manifest["built_at"])[:10],
    }


# Every source and the loader that validates it (used by check_all).
LOADERS: dict[str, Callable[[Path], object]] = {
    "zones": load_zones,
    "taxi_zones": load_taxi_zones,
    "volume_daily": load_volume_daily,
    "volume_hourly": load_volume_hourly,
    "zone_stats": load_zone_stats,
    "zone_hourly": load_zone_hourly,
    "cbd_monthly": load_cbd_monthly,
    "forecast_test": load_forecast_test,
    "demand_spikes": load_demand_spikes,
    "anomalous_trips": load_anomalous_trips,
    "aggregates_manifest": lambda root: load_manifest(
        "aggregates_manifest", root
    ),
    "forecast_manifest": lambda root: load_manifest(
        "forecast_manifest", root
    ),
    "spikes_manifest": lambda root: load_manifest("spikes_manifest", root),
    "trips_manifest": lambda root: load_manifest("trips_manifest", root),
    "model_metrics": load_model_metrics,
    "trip_anomaly_profiles": load_trip_anomaly_profiles,
    "data_quality": load_data_quality,
}


def check_all(root: Path = REPO_ROOT) -> list[DataFileError]:
    """Load every source; return the problems found (empty list = OK)."""
    problems = []
    for name in SOURCES:
        try:
            LOADERS[name](root)
        except DataFileError as exc:
            problems.append(exc)
    return problems
