"""End-to-end pipeline tests (Week 7) on synthetic inputs in tmp_path.

Two decoupled chains run the real modules, each through its own CLI or
public functions with every output path pointed at tmp_path:

(a) data:     clean -> validate -> zones -> build_aggregates, checking row
              reconciliation, schemas and manifests at every hand-off;
(b) modeling: build_panel -> build_features -> baselines -> LightGBM ->
              forecast, spike and trip-anomaly exports. evaluate.run and
              anomalies.run require both demand libraries and a complete
              demand winner, so their export functions are called on the
              LightGBM predictions instead.

Both chains end at app/data.py check_all: together they produce 16 of the
17 app inputs (model_metrics.csv comes from evaluate.run only), and every
file a chain produces must pass the app's loaders.

Ingest is excluded (network). build_aggregates.run spills to the hard-coded
REPO_ROOT/data/.duckdb_spill_aggregates, so test (a) points the module's
REPO_ROOT at tmp_path. A guard fails either test if any committed output
under data/aggregates, reports or models changes, or if anything appears
in or disappears from data/.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest
import streamlit as st

from app import data
from src.eda import build_aggregates as ba
from src.eda import zones as zn
from src.features import build_features as bf
from src.features import build_panel as bp
from src.models import anomalies as an
from src.models import baselines as bl
from src.models import evaluate as ev
from src.models import metrics as mt
from src.models import train_demand as td
from src.processing import clean, validate
from src.processing.clean import CANONICAL_SCHEMA, REPO_ROOT
from tests.test_build_features import make_zones
from tests.test_clean import default_rows, hvfhv_row, taxi_row, write_raw
from tests.test_zones import write_inputs

pytestmark = pytest.mark.e2e

T = datetime
MONTHS = (1, 2)
FROZEN_DIRS = ("data/aggregates", "reports", "models")

APP_FROM_DATA_CHAIN = {
    "zones", "taxi_zones", "volume_daily", "volume_hourly", "zone_stats",
    "zone_hourly", "cbd_monthly", "aggregates_manifest", "data_quality",
}
APP_FROM_MODEL_CHAIN = {
    "forecast_test", "forecast_manifest", "demand_spikes",
    "spikes_manifest", "anomalous_trips", "trips_manifest",
    "trip_anomaly_profiles",
}


# ------------------------------------------------------------ shared guards
def _snapshot() -> tuple[dict, list]:
    files = {}
    for rel in FROZEN_DIRS:
        for path in sorted((REPO_ROOT / rel).rglob("*")):
            if path.is_file():
                stat = path.stat()
                key = path.relative_to(REPO_ROOT).as_posix()
                files[key] = (stat.st_size, stat.st_mtime_ns)
    data_dir = REPO_ROOT / "data"
    top = []
    if data_dir.is_dir():
        top = sorted(p.name for p in data_dir.iterdir())
    return files, top


@pytest.fixture(autouse=True)
def frozen_outputs():
    """Committed results must be byte-for-byte untouched by these tests."""
    before = _snapshot()
    st.cache_data.clear()
    yield
    st.cache_data.clear()
    assert _snapshot() == before


def assert_app_contract(root, produced: set[str]) -> None:
    """Every produced file passes its app loader; only the rest are missing."""
    assert produced <= set(data.SOURCES)
    problems = data.check_all(root)
    other = [str(p) for p in problems if p.problem != "is missing"]
    assert other == []
    missing = {p.relpath for p in problems}
    expected = {
        src.relpath for name, src in data.SOURCES.items()
        if name not in produced
    }
    assert missing == expected


# -------------------------------------------------------- (a) data pipeline
GOOD_ZONES = ((1, 5), (5, 1), (2, 1), (1, 2), (4, 4), (3, 6))


def good_rows(service: str, month: int) -> list[dict]:
    """Six valid trips between the zones of the test_zones lookup."""
    rows = []
    for i, (pu, do) in enumerate(GOOD_ZONES):
        pickup = T(2025, month, 3 + i, 7 + i, 15)
        dropoff = pickup + timedelta(minutes=12 + i)
        if service == "hvfhv":
            rows.append(hvfhv_row(pickup, dropoff, PULocationID=pu,
                                  DOLocationID=do, trip_miles=2.0 + i))
        else:
            prefix = "tpep" if service == "yellow" else "lpep"
            rows.append(taxi_row(prefix, pickup, dropoff, PULocationID=pu,
                                 DOLocationID=do, trip_distance=1.5 + i))
    return rows


def flex_offset_row(month: int) -> dict:
    """Yellow Flex Fare offset record: kept, with fare and total NULL."""
    pickup = T(2025, month, 20, 10)
    return taxi_row("tpep", pickup, pickup + timedelta(minutes=15),
                    payment_type=0, fare_amount=-4.75, total_amount=3.0,
                    PULocationID=1, DOLocationID=2)


def raw_rows(service: str, month: int) -> list[dict]:
    """Valid trips plus the three default records validate must reject."""
    rows = good_rows(service, month) + default_rows(service, month)
    if service == "yellow":
        rows.append(flex_offset_row(month))
    return rows


KEPT = {"yellow": 7, "green": 6, "hvfhv": 6}
REJECTED = 3


def test_data_pipeline_e2e(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    harmonized = tmp_path / "data" / "processed" / "harmonized"
    trips_dir = tmp_path / "data" / "processed" / "trips"
    rejected_dir = tmp_path / "data" / "processed" / "rejected"
    db = tmp_path / "data" / "urbanpulse.duckdb"
    agg = tmp_path / "data" / "aggregates"
    reports = tmp_path / "reports"
    write_inputs(raw)
    rows_in = 0
    for service in clean.SERVICES:
        for month in MONTHS:
            rows = raw_rows(service, month)
            write_raw(raw, service, month, rows)
            rows_in += len(rows)
    kept = len(MONTHS) * sum(KEPT.values())
    months = [str(m) for m in MONTHS]

    # clean: every raw row reaches the harmonized layer
    assert clean.main([
        "--raw-dir", str(raw), "--out-dir", str(harmonized),
        "--db-path", str(db), "--months", *months,
        "--memory-limit", "256MB", "--threads", "2",
    ]) == 0
    files = json.loads((harmonized / "_manifest.json").read_text())["files"]
    assert len(files) == len(clean.SERVICES) * len(MONTHS)
    assert sum(f["rows"] for f in files.values()) == rows_in

    # validate: kept + rejected = input per file; report reconciles
    assert validate.main([
        "--months", *months, "--harmonized-dir", str(harmonized),
        "--trips-dir", str(trips_dir), "--rejected-dir", str(rejected_dir),
        "--raw-dir", str(raw), "--db-path", str(db),
        "--report-dir", str(reports), "--memory-limit", "256MB",
        "--threads", "2",
    ]) == 0
    report = json.loads((reports / "data_quality_report.json").read_text())
    assert report["totals"] == {
        "rows_in": rows_in, "rows_removed": rows_in - kept,
        "rows_kept": kept, "fare_offsets_kept": len(MONTHS),
        "reconciles": True,
    }
    for entry in report["files"]:
        assert entry["rows_kept"] + entry["rows_rejected"] == entry["rows_in"]
        assert sum(entry["rejected_by_rule"].values()) == REJECTED
        assert entry["rows_kept"] == KEPT[entry["service"]]
    with duckdb.connect(str(db), read_only=True) as con:
        by_service = dict(con.sql(
            "SELECT service_type, count(*) FROM trips GROUP BY 1"
        ).fetchall())
        schema = con.sql("DESCRIBE trips").fetchall()
        n_rejected = con.sql(
            "SELECT count(*) FROM trips_rejected"
        ).fetchall()[0][0]
    assert by_service == {s: n * len(MONTHS) for s, n in KEPT.items()}
    columns = [(r[0], r[1]) for r in schema]
    assert columns[:len(CANONICAL_SCHEMA)] == CANONICAL_SCHEMA
    assert set(columns[len(CANONICAL_SCHEMA):]) == {
        ("year", "INTEGER"), ("month", "INTEGER"),
    }
    assert n_rejected == rows_in - kept

    # zones: lookup table, polygons and CBD flags from the shapefile
    assert zn.main([
        "--raw-dir", str(raw), "--db-path", str(db), "--out-dir", str(agg),
        "--report-dir", str(reports), "--min-trips", "1",
        "--memory-limit", "256MB",
    ]) == 0
    zones = pd.read_parquet(agg / zn.ZONES_NAME)
    assert len(zones) == 9
    assert set(zones.loc[zones["is_cbd"], "LocationID"]) == {1, 5}
    geo = json.loads((agg / zn.GEOJSON_NAME).read_text())
    assert len(geo["features"]) == 6

    # build_aggregates: every partitioning table reconciles to the trips
    monkeypatch.setattr(ba, "REPO_ROOT", tmp_path)
    assert ba.main([
        "--db-path", str(db), "--out-dir", str(agg),
        "--memory-limit", "512MB", "--threads", "2",
    ]) == 0
    assert not (tmp_path / "data" / ".duckdb_spill_aggregates").exists()
    manifest = json.loads((agg / ba.MANIFEST_NAME).read_text())
    assert manifest["source_trips"] == kept
    assert manifest["cbd_zones"] == 2
    assert set(manifest["tables"]) == {a.name for a in ba.AGGREGATES}
    for table in ba.AGGREGATES:
        assert (agg / f"{table.name}.parquet").is_file()
        if table.trip_multiplier:
            assert manifest["tables"][table.name]["reconciled_trips"] == (
                kept * table.trip_multiplier
            )
    daily = pd.read_parquet(agg / "volume_daily.parquet")
    per_service = daily.groupby("service_type")["n_trips"].sum().to_dict()
    assert per_service == by_service
    yellow = daily[daily["service_type"] == "yellow"]
    assert int(yellow["n_fare"].sum()) == by_service["yellow"] - len(MONTHS)

    # the app reads these outputs through its own contract
    assert_app_contract(tmp_path, APP_FROM_DATA_CHAIN)
    assert data.app_summary(tmp_path)["total_trips"] == kept


# --------------------------------------------- (b) modeling and app contract
SPIKES = (
    (132, "2025-11-27 15:00:00", 60),
    (138, "2025-12-06 21:00:00", 60),
)
SAMPLE_SIZE = 2_000
TINY_LIGHTGBM = {"lightgbm": [td.Config("lightgbm", "poisson", "shallow")]}

DENSE_TRIPS_SQL = """
CREATE TABLE trips AS
WITH grid AS (
    SELECT CAST(z AS INTEGER) AS zone_id, h AS pickup_hour,
           (0.2 + (z % 5) * 0.3)
               * (1 + 0.8 * sin(2 * pi() * (hour(h) - 6) / 24)) AS rate,
           (hash(z, h) % 1000000) / 1e6 AS u
    FROM range(1, 264) AS t(z),
         range(TIMESTAMP '2025-01-01', TIMESTAMP '2026-01-01',
               INTERVAL 1 HOUR) AS s(h)
),
cells AS (
    SELECT zone_id, pickup_hour, CAST(floor(rate + u) AS INTEGER) AS n
    FROM grid
    UNION ALL
    SELECT * FROM (VALUES {spikes}) AS v(zone_id, pickup_hour, n)
),
keyed AS (
    SELECT zone_id, pickup_hour, hash(zone_id, pickup_hour, i) AS k
    FROM (SELECT zone_id, pickup_hour, unnest(range(n)) AS i
          FROM cells WHERE n > 0)
),
shaped AS (
    SELECT ['yellow', 'green', 'hvfhv'][1 + CAST(k % 3 AS INTEGER)]
               AS service_type,
           zone_id,
           pickup_hour + to_seconds(CAST((k >> 8) % 3600 AS BIGINT))
               AS pickup_datetime,
           4.0 + ((k >> 20) % 2600) / 100.0 AS minutes,
           6.0 + ((k >> 32) % 1400) / 100.0 AS mph,
           1 + CAST((k >> 44) % 263 AS INTEGER) AS dropoff_zone_id
    FROM keyed
)
SELECT {columns}, 2025 AS year, month(pickup_datetime) AS month
FROM (
    SELECT service_type,
           CASE service_type WHEN 'hvfhv' THEN 'HV0003' ELSE '2' END
               AS provider_id,
           pickup_datetime,
           pickup_datetime
               + to_microseconds(CAST(round(minutes * 6e7) AS BIGINT))
               AS dropoff_datetime,
           zone_id AS pickup_zone_id,
           dropoff_zone_id,
           CASE WHEN service_type <> 'hvfhv' THEN 1 END AS passenger_count,
           CASE WHEN service_type <> 'hvfhv' THEN 1 END AS payment_type,
           round(minutes * mph / 60, 2) AS trip_distance,
           minutes AS trip_duration_minutes,
           round(3 + 2.5 * round(minutes * mph / 60, 2), 2) AS fare_amount,
           0 AS tip_amount, 0 AS tolls_amount, 2.5 AS congestion_surcharge,
           0 AS cbd_congestion_fee, 0 AS airport_fee,
           round(5.5 + 2.5 * round(minutes * mph / 60, 2), 2)
               AS total_amount
    FROM shaped
)
"""


def make_dense_catalog(path):
    """Every zone-hour of 2025 with a daily cycle, plus injected spikes.

    Columns are cast to the canonical schema, so the catalog has the
    types of the real validated ``trips`` view (DOUBLE, not DECIMAL).
    """
    spikes = ", ".join(
        f"({zone}, TIMESTAMP '{hour}', {trips})"
        for zone, hour, trips in SPIKES
    )
    columns = ", ".join(
        f"CAST({name} AS {dtype}) AS {name}"
        for name, dtype in CANONICAL_SCHEMA
    )
    with duckdb.connect(str(path)) as con:
        con.sql(DENSE_TRIPS_SQL.format(spikes=spikes, columns=columns))
        return con.sql("SELECT count(*) FROM trips").fetchall()[0][0]


def quiet(*args, **kwargs):
    pass


def test_modeling_and_app_contract_e2e(tmp_path):
    d = {k: tmp_path / k for k in (
        "panel", "features", "predictions", "models", "tables", "zones",
    )}
    root = tmp_path / "app_root"
    agg = root / "data" / "aggregates"
    db = tmp_path / "catalog.duckdb"
    n_trips = make_dense_catalog(db)
    d["zones"].mkdir()
    zones_path = make_zones(d["zones"] / "zones.parquet")

    # panel: one row per zone-hour, reconciled against the catalog
    with duckdb.connect(str(db), read_only=True) as con:
        panel = bp.build_panel(con, d["panel"], db_path=db)
    assert panel["reconciliation"]["status"] == "PASS"
    assert panel["reconciliation"]["by_service"]["all"]["panel"] == n_trips
    assert panel["panel"]["rows"] == bp.N_ROWS

    # features: the real split sizes of the 263-zone store
    store = bf.build_features(d["panel"], zones_path, d["features"])
    assert {s: v["rows"] for s, v in store["splits"].items()} == {
        "train": 1_489_632, "validation": 385_032, "test": 385_032,
    }

    # baselines (one Ridge alpha) and a tiny LightGBM fit
    base = bl.run(d["features"], alphas=(10.0,),
                  predictions_dir=d["predictions"])
    bl.write_tables(base, d["tables"])
    lgbm = td.run(d["features"], d["models"], d["predictions"], d["tables"],
                  libraries=("lightgbm",), max_rounds=60,
                  configs=TINY_LIGHTGBM, log=quiet)
    rows = {(r["model"], r["split"]): r for r in base["rows"] + lgbm["rows"]}
    assert rows[("lightgbm", "validation")]["n"] == 385_032
    assert rows[("lightgbm", "test")]["n"] == 384_769
    assert rows[("lightgbm", "validation")]["MAE"] < (
        rows[("persistence_1h", "validation")]["MAE"]
    )
    assert (d["models"] / td.MODEL_FILES["lightgbm"]).is_file()
    assert lgbm["manifest"]["demand_winner"]["complete"] is False

    # forecast export: the app file reproduces the recorded test metrics
    test = mt.load_predictions("lightgbm", "test", d["predictions"])
    test = test.rename(columns={mt.PREDICTION: "lightgbm"})
    forecast = ev.export_forecast(test, "lightgbm", rows[("lightgbm", "test")],
                                  agg, d["predictions"])
    exported = pd.read_parquet(agg / ev.FORECAST_NAME)
    assert len(exported) == forecast["rows"] == 385_032
    again = mt.compute_metrics(exported["actual"], exported["predicted"],
                               exclude=exported["is_dst_transition"])
    assert again["n"] == forecast["test_metrics"]["n"]
    assert again["MAE"] == pytest.approx(
        forecast["test_metrics"]["MAE"], abs=0.01
    )

    # spikes from validation-scaled residuals; the injected hour is flagged
    spikes = an.detect_spikes(d["predictions"], "lightgbm")
    flagged = spikes["flagged"]
    for zone, hour, _ in SPIKES:
        assert ((flagged["zone_id"] == zone)
                & (flagged["pickup_hour"] == pd.Timestamp(hour))).any()
    assert spikes["scored"]["pickup_hour"].min() >= mt.SPLITS["test"][0]

    # trip anomalies from the deterministic hash sample of the catalog
    with duckdb.connect(str(db), read_only=True) as con:
        sample, meta = an.sample_trips(con, SAMPLE_SIZE)
    meta["sample_size"] = SAMPLE_SIZE
    trips = an.detect_trip_anomalies(sample)
    summary = an.trip_summary(trips)
    profiles = an.trip_profiles(trips)
    exports = an.write_exports(spikes, trips, meta, agg)
    an.write_report(spikes, summary, profiles, an.load_zones(d["zones"]),
                    meta, root / "reports" / "tables")
    assert summary["sampled"].tolist() == [SAMPLE_SIZE] * 3
    assert exports["spikes"]["rows"] == len(flagged)
    assert exports["trips"]["rows"] == int((trips["method"] != "").sum())
    assert sum(exports["trips"]["rows_by_method"].values()) == (
        exports["trips"]["rows"]
    )
    assert np.isclose(exports["spikes"]["flag_rate_pct"],
                      100 * spikes["scored"]["flag"].mean(), atol=1e-3)

    # the app reads these exports through its own contract
    assert_app_contract(root, APP_FROM_MODEL_CHAIN)
    assert len(data.load_forecast_test(root)) == 385_032
    assert data.load_manifest("spikes_manifest", root)["events"] == len(
        spikes["events"]
    )
