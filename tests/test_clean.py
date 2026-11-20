"""Tests for src/processing/clean.py using the real 2025 TLC schemas."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from src.ingestion import ingest
from src.processing import clean
from src.processing.clean import Settings

# Column names and types exactly as profiled from the 2025 raw files.
RAW_SCHEMAS = {
    "yellow": [
        ("VendorID", "INTEGER"),
        ("tpep_pickup_datetime", "TIMESTAMP"),
        ("tpep_dropoff_datetime", "TIMESTAMP"),
        ("passenger_count", "BIGINT"),
        ("trip_distance", "DOUBLE"),
        ("RatecodeID", "BIGINT"),
        ("store_and_fwd_flag", "VARCHAR"),
        ("PULocationID", "INTEGER"),
        ("DOLocationID", "INTEGER"),
        ("payment_type", "BIGINT"),
        ("fare_amount", "DOUBLE"),
        ("extra", "DOUBLE"),
        ("mta_tax", "DOUBLE"),
        ("tip_amount", "DOUBLE"),
        ("tolls_amount", "DOUBLE"),
        ("improvement_surcharge", "DOUBLE"),
        ("total_amount", "DOUBLE"),
        ("congestion_surcharge", "DOUBLE"),
        ("Airport_fee", "DOUBLE"),
        ("cbd_congestion_fee", "DOUBLE"),
    ],
    "green": [
        ("VendorID", "INTEGER"),
        ("lpep_pickup_datetime", "TIMESTAMP"),
        ("lpep_dropoff_datetime", "TIMESTAMP"),
        ("store_and_fwd_flag", "VARCHAR"),
        ("RatecodeID", "BIGINT"),
        ("PULocationID", "INTEGER"),
        ("DOLocationID", "INTEGER"),
        ("passenger_count", "BIGINT"),
        ("trip_distance", "DOUBLE"),
        ("fare_amount", "DOUBLE"),
        ("extra", "DOUBLE"),
        ("mta_tax", "DOUBLE"),
        ("tip_amount", "DOUBLE"),
        ("tolls_amount", "DOUBLE"),
        ("ehail_fee", "DOUBLE"),
        ("improvement_surcharge", "DOUBLE"),
        ("total_amount", "DOUBLE"),
        ("payment_type", "BIGINT"),
        ("trip_type", "BIGINT"),
        ("congestion_surcharge", "DOUBLE"),
        ("cbd_congestion_fee", "DOUBLE"),
    ],
    "hvfhv": [
        ("hvfhs_license_num", "VARCHAR"),
        ("dispatching_base_num", "VARCHAR"),
        ("originating_base_num", "VARCHAR"),
        ("request_datetime", "TIMESTAMP"),
        ("on_scene_datetime", "TIMESTAMP"),
        ("pickup_datetime", "TIMESTAMP"),
        ("dropoff_datetime", "TIMESTAMP"),
        ("PULocationID", "INTEGER"),
        ("DOLocationID", "INTEGER"),
        ("trip_miles", "DOUBLE"),
        ("trip_time", "BIGINT"),
        ("base_passenger_fare", "DOUBLE"),
        ("tolls", "DOUBLE"),
        ("bcf", "DOUBLE"),
        ("sales_tax", "DOUBLE"),
        ("congestion_surcharge", "DOUBLE"),
        ("airport_fee", "DOUBLE"),
        ("tips", "DOUBLE"),
        ("driver_pay", "DOUBLE"),
        ("shared_request_flag", "VARCHAR"),
        ("shared_match_flag", "VARCHAR"),
        ("access_a_ride_flag", "VARCHAR"),
        ("wav_request_flag", "VARCHAR"),
        ("wav_match_flag", "VARCHAR"),
        ("cbd_congestion_fee", "DOUBLE"),
    ],
}

T = datetime


def taxi_row(prefix: str, pickup: T, dropoff: T, **overrides) -> dict:
    row = {
        "VendorID": 2,
        f"{prefix}_pickup_datetime": pickup,
        f"{prefix}_dropoff_datetime": dropoff,
        "passenger_count": 1,
        "trip_distance": 2.5,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 161,
        "DOLocationID": 237,
        "payment_type": 1,
        "fare_amount": 14.2,
        "extra": 1.0,
        "mta_tax": 0.5,
        "tip_amount": 3.0,
        "tolls_amount": 0.0,
        "improvement_surcharge": 1.0,
        "total_amount": 24.95,
        "congestion_surcharge": 2.5,
        "Airport_fee": 1.75,
        "cbd_congestion_fee": 0.75,
        "ehail_fee": None,
        "trip_type": 1,
    }
    row.update(overrides)
    return row


def hvfhv_row(pickup: T, dropoff: T, **overrides) -> dict:
    row = {
        "hvfhs_license_num": "HV0003",
        "dispatching_base_num": "B03404",
        "originating_base_num": None,
        "request_datetime": pickup,
        "on_scene_datetime": pickup,
        "pickup_datetime": pickup,
        "dropoff_datetime": dropoff,
        "PULocationID": 79,
        "DOLocationID": 132,
        "trip_miles": 17.3,
        "trip_time": int((dropoff - pickup).total_seconds()),
        "base_passenger_fare": 50.0,
        "tolls": 6.94,
        "bcf": 1.38,
        "sales_tax": 4.44,
        "congestion_surcharge": 2.75,
        "airport_fee": 2.5,
        "tips": 10.0,
        "driver_pay": 41.0,
        "shared_request_flag": "N",
        "shared_match_flag": "N",
        "access_a_ride_flag": "N",
        "wav_request_flag": "N",
        "wav_match_flag": "N",
        "cbd_congestion_fee": 1.5,
    }
    row.update(overrides)
    return row


def default_rows(service: str, month: int) -> list[dict]:
    """Normal trips, plus records validate.py must later drop."""
    base = T(2025, month, 10, 8, 0)
    late = T(2025, month, 10, 7, 30)
    stray = T(2009, 1, 1, 0, 5)
    if service == "hvfhv":
        return [
            hvfhv_row(base, T(2025, month, 10, 8, 45)),
            hvfhv_row(late, T(2025, month, 10, 7, 40), PULocationID=None),
            hvfhv_row(stray, T(2009, 1, 1, 0, 10), base_passenger_fare=-5.0),
        ]
    prefix = "tpep" if service == "yellow" else "lpep"
    return [
        taxi_row(prefix, base, T(2025, month, 10, 8, 20)),
        taxi_row(prefix, late, late, fare_amount=-3.0, PULocationID=None),
        taxi_row(prefix, stray, T(2009, 1, 1, 0, 1), trip_distance=-1.0),
    ]


def write_raw(raw_dir: Path, service: str, month: int, rows: list[dict]):
    schema = RAW_SCHEMAS[service]
    path = clean.raw_path(raw_dir, service, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [name for name, _ in schema]
    with duckdb.connect(":memory:") as con:
        con.sql(
            "CREATE TABLE t ("
            + ", ".join(f"{n} {t}" for n, t in schema) + ")"
        )
        placeholders = ", ".join("?" for _ in names)
        con.executemany(
            f"INSERT INTO t VALUES ({placeholders})",
            [[row.get(n) for n in names] for row in rows],
        )
        con.sql(f"COPY t TO {clean.sql_literal(path)} (FORMAT parquet)")

    manifest = ingest.Manifest(raw_dir)
    manifest.record(
        f"{service}/{path.name}",
        {
            "service": service,
            "size_bytes": path.stat().st_size,
            "sha256": ingest.sha256_file(path),
            "rows": len(rows),
        },
    )
    return path


@pytest.fixture
def settings(tmp_path):
    raw = tmp_path / "data" / "raw"
    for service in clean.SERVICES:
        for month in (1, 2):
            write_raw(raw, service, month, default_rows(service, month))
    return Settings(
        raw_dir=raw,
        out_dir=tmp_path / "data" / "processed" / "harmonized",
        db_path=tmp_path / "data" / "urbanpulse.duckdb",
        memory_limit="256MB",
        threads=2,
    )


def run(settings, services=clean.SERVICES, months=(1, 2)):
    settings.out_dir.mkdir(parents=True, exist_ok=True)
    clean.configure_logging(settings.out_dir / "_clean.log")
    return clean.run(settings, list(services), list(months))


def query(settings, sql):
    with duckdb.connect(str(settings.db_path), read_only=True) as con:
        return con.sql(sql).fetchall()


def harmonized(settings, where="true"):
    with duckdb.connect(str(settings.db_path), read_only=True) as con:
        rel = con.sql(
            f"SELECT * FROM trips_harmonized WHERE {where} "
            "ORDER BY service_type, month, pickup_datetime"
        )
        names = rel.columns
        return [dict(zip(names, row)) for row in rel.fetchall()]


def test_every_output_has_the_exact_canonical_schema(settings):
    assert run(settings) == 0
    files = sorted(settings.out_dir.glob("*/*/*.parquet"))
    assert len(files) == 6
    expected = [(n, t) for n, t in clean.CANONICAL_SCHEMA]
    with duckdb.connect() as con:
        for path in files:
            described = con.sql(
                f"DESCRIBE SELECT * FROM read_parquet('{path}', "
                "hive_partitioning = false)"
            ).fetchall()
            assert [(r[0], r[1]) for r in described] == expected, path


def test_partition_layout_and_view_columns(settings):
    run(settings)
    expected = {
        f"year=2025/month={m:02d}/{s}.parquet"
        for s in clean.SERVICES
        for m in (1, 2)
    }
    found = {
        p.relative_to(settings.out_dir).as_posix()
        for p in settings.out_dir.glob("*/*/*.parquet")
    }
    assert found == expected
    rows = query(
        settings,
        "SELECT DISTINCT year, month, typeof(year), typeof(month) "
        "FROM trips_harmonized ORDER BY month",
    )
    assert rows == [
        (2025, 1, "INTEGER", "INTEGER"),
        (2025, 2, "INTEGER", "INTEGER"),
    ]


def test_no_rows_are_dropped_including_bad_records(settings):
    run(settings)
    counts = dict(
        query(
            settings,
            "SELECT service_type, count(*) FROM trips_harmonized GROUP BY 1",
        )
    )
    assert counts == {"yellow": 6, "green": 6, "hvfhv": 6}
    stray = harmonized(settings, "year(pickup_datetime) = 2009")
    assert len(stray) == 6
    assert {r["year"] for r in stray} == {2025}


def test_yellow_mapping(settings):
    run(settings)
    row = harmonized(
        settings,
        "service_type = 'yellow' AND month = 1 "
        "AND pickup_datetime = TIMESTAMP '2025-01-10 08:00:00'",
    )[0]
    assert row["provider_id"] == "2"
    assert row["pickup_zone_id"] == 161
    assert row["dropoff_zone_id"] == 237
    assert row["passenger_count"] == 1
    assert row["payment_type"] == 1
    assert row["trip_distance"] == 2.5
    assert row["trip_duration_minutes"] == 20.0
    assert row["fare_amount"] == 14.2
    assert row["tip_amount"] == 3.0
    assert row["airport_fee"] == 1.75
    assert row["cbd_congestion_fee"] == 0.75
    assert row["total_amount"] == 24.95


def test_green_has_no_airport_fee(settings):
    run(settings)
    rows = harmonized(settings, "service_type = 'green'")
    assert {r["airport_fee"] for r in rows} == {None}
    assert {r["fare_amount"] for r in rows} >= {14.2}


def test_hvfhv_mapping_and_total_excludes_driver_pay(settings):
    run(settings)
    row = harmonized(
        settings,
        "service_type = 'hvfhv' AND month = 1 "
        "AND pickup_datetime = TIMESTAMP '2025-01-10 08:00:00'",
    )[0]
    assert row["provider_id"] == "HV0003"
    assert row["trip_distance"] == 17.3
    assert row["fare_amount"] == 50.0
    assert row["tip_amount"] == 10.0
    assert row["tolls_amount"] == 6.94
    assert row["trip_duration_minutes"] == 45.0
    assert row["passenger_count"] is None
    assert row["payment_type"] is None
    # 50 + 6.94 + 1.38 + 4.44 + 2.75 + 2.5 + 1.5 + 10; driver_pay excluded.
    assert row["total_amount"] == 79.51


def test_hvfhv_total_tolerates_null_add_ons_but_not_null_fare(tmp_path):
    raw = tmp_path / "raw"
    pickup, dropoff = T(2025, 1, 5, 9), T(2025, 1, 5, 9, 30)
    write_raw(raw, "hvfhv", 1, [
        hvfhv_row(pickup, dropoff, airport_fee=None, cbd_congestion_fee=None),
        hvfhv_row(pickup, dropoff, base_passenger_fare=None),
    ])
    settings = Settings(
        raw_dir=raw, out_dir=tmp_path / "out", db_path=tmp_path / "db.duckdb"
    )
    assert run(settings, ["hvfhv"], [1]) == 0
    totals = sorted(
        (r["total_amount"] for r in harmonized(settings)),
        key=lambda v: (v is None, v),
    )
    assert totals == [75.51, None]


def test_impossible_durations_are_preserved_for_validation(settings):
    run(settings)
    durations = {
        r["trip_duration_minutes"]
        for r in harmonized(settings, "service_type = 'yellow'")
    }
    assert 0.0 in durations


def test_rows_are_sorted_by_pickup_within_each_file(settings):
    run(settings)
    with duckdb.connect() as con:
        for path in settings.out_dir.glob("*/*/*.parquet"):
            times = [
                r[0] for r in con.sql(
                    "SELECT pickup_datetime FROM "
                    f"read_parquet('{path}', hive_partitioning = false)"
                ).fetchall()
            ]
            assert times == sorted(times), path


def test_raw_view_matches_processed_layer(settings):
    run(settings)
    columns = ", ".join(n for n, _ in clean.CANONICAL_SCHEMA)
    diff = query(
        settings,
        f"SELECT count(*) FROM ((SELECT {columns}, year, month FROM "
        f"raw_harmonized EXCEPT ALL SELECT {columns}, year, month FROM "
        "trips_harmonized) UNION ALL (SELECT {columns}, year, month FROM "
        f"trips_harmonized EXCEPT ALL SELECT {columns}, year, month FROM "
        "raw_harmonized))".replace("{columns}", columns),
    )
    assert diff == [(0,)]


def test_second_run_skips_and_changed_input_rebuilds(settings):
    run(settings)
    manifest_path = settings.out_dir / "_manifest.json"
    first = json.loads(manifest_path.read_text())["files"]
    assert len(first) == 6

    assert run(settings) == 0
    assert json.loads(manifest_path.read_text())["files"] == first

    rows = default_rows("green", 2)[:2]
    write_raw(settings.raw_dir, "green", 2, rows)
    assert run(settings) == 0
    second = json.loads(manifest_path.read_text())["files"]
    rel = "year=2025/month=02/green.parquet"
    assert second[rel]["rows"] == 2
    assert second[rel]["written_at"] != first[rel]["written_at"] or (
        second[rel]["source_sha256"] != first[rel]["source_sha256"]
    )
    unchanged = "year=2025/month=01/yellow.parquet"
    assert second[unchanged] == first[unchanged]


def test_mapping_change_invalidates_outputs(settings, monkeypatch):
    run(settings)
    rel = "year=2025/month=01/green.parquet"
    before = json.loads((settings.out_dir / "_manifest.json").read_text())
    patched = dict(clean.SERVICE_MAPPINGS["green"], airport_fee="0.0")
    monkeypatch.setitem(clean.SERVICE_MAPPINGS, "green", patched)
    run(settings)
    after = json.loads((settings.out_dir / "_manifest.json").read_text())
    assert after["files"][rel]["transform_id"] != (
        before["files"][rel]["transform_id"]
    )
    rows = harmonized(settings, "service_type = 'green'")
    assert {r["airport_fee"] for r in rows} == {0.0}


def test_raw_file_differing_from_ingest_manifest_fails(settings):
    path = clean.raw_path(settings.raw_dir, "yellow", 1)
    path.write_bytes(path.read_bytes() + b"x")
    assert run(settings) == 1
    assert not clean.output_path(settings.out_dir, "yellow", 1).exists()
    assert clean.output_path(settings.out_dir, "yellow", 2).exists()


def test_row_count_mismatch_never_reaches_final_path(settings):
    raw_manifest = settings.raw_dir / "_manifest.json"
    payload = json.loads(raw_manifest.read_text())
    payload["artifacts"]["hvfhv/fhvhv_tripdata_2025-01.parquet"]["rows"] = 99
    raw_manifest.write_text(json.dumps(payload))
    assert run(settings) == 1
    dest = clean.output_path(settings.out_dir, "hvfhv", 1)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".tmp").exists()


def test_missing_raw_manifest_entry_fails(settings):
    assert run(settings, ["yellow"], [3]) == 1


def test_missing_raw_manifest_stops_early(tmp_path):
    settings = Settings(raw_dir=tmp_path / "raw", out_dir=tmp_path / "out")
    assert run(settings) == 2


def test_cli_subset_and_spill_cleanup(settings):
    code = clean.main([
        "--services", "green", "--months", "2",
        "--raw-dir", str(settings.raw_dir),
        "--out-dir", str(settings.out_dir),
        "--db-path", str(settings.db_path),
        "--memory-limit", "256MB",
    ])
    assert code == 0
    files = list(settings.out_dir.glob("*/*/*.parquet"))
    assert [p.name for p in files] == ["green.parquet"]
    assert not (settings.out_dir.parent / ".duckdb_spill").exists()
    assert (settings.out_dir / "_clean.log").exists()


def test_transform_id_is_stable():
    assert clean.transform_id("hvfhv") == clean.transform_id("hvfhv")
    assert clean.transform_id("yellow") != clean.transform_id("green")
