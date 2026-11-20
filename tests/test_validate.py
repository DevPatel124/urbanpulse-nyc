"""Tests for src/processing/validate.py: one crafted record per rule."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import duckdb
import pytest

from src.processing import clean, validate
from src.processing.clean import CANONICAL_SCHEMA
from src.processing.validate import Settings, Thresholds

T = datetime
COLUMNS = [name for name, _ in CANONICAL_SCHEMA]


def trip(service="yellow", pickup=T(2025, 1, 10, 8), minutes=20.0, **kw):
    dropoff = kw.pop("dropoff", pickup + timedelta(minutes=minutes))
    row = {
        "service_type": service,
        "provider_id": "2",
        "pickup_datetime": pickup,
        "dropoff_datetime": dropoff,
        "pickup_zone_id": 161,
        "dropoff_zone_id": 237,
        "passenger_count": 1,
        "payment_type": 1,
        "trip_distance": 2.5,
        "trip_duration_minutes": None,
        "fare_amount": 14.2,
        "tip_amount": 3.0,
        "tolls_amount": 0.0,
        "congestion_surcharge": 2.5,
        "cbd_congestion_fee": 0.75,
        "airport_fee": 0.0,
        "total_amount": 24.95,
    }
    row.update(kw)
    if row["trip_duration_minutes"] is None and pickup and dropoff:
        row["trip_duration_minutes"] = (dropoff - pickup).total_seconds() / 60
    return row


def yellow_january() -> list[dict]:
    """Three good trips, then records each aimed at one rule."""
    h = lambda hour, minute=0: T(2025, 1, 10, hour, minute)  # noqa: E731
    return [
        trip(pickup=h(8)),
        trip(pickup=h(9)),
        trip(pickup=h(10), dropoff_zone_id=265),
        trip(pickup=h(11), dropoff=None),
        trip(pickup=h(12), pickup_zone_id=None),
        trip(pickup=h(12, 5), dropoff_zone_id=264),
        trip(pickup=h(12, 10), pickup_zone_id=999),
        trip(pickup=h(12, 15), pickup_zone_id=None, fare_amount=-3.0),
        trip(pickup=T(2024, 12, 31, 23, 50)),
        trip(pickup=T(2025, 2, 1, 0, 5)),
        trip(pickup=h(13), minutes=-5),
        trip(pickup=h(14), minutes=0),
        trip(pickup=h(1), minutes=420, trip_distance=20.0),
        trip(pickup=h(15), trip_distance=-1.0),
        trip(pickup=h(15), trip_distance=-1.0),
        trip(pickup=h(16), fare_amount=-5.0),
        trip(pickup=h(16, 30), total_amount=None),
        trip(pickup=h(17), minutes=180, trip_distance=150.0),
        trip(pickup=h(18), total_amount=5000.0),
        trip(pickup=h(19), minutes=10, trip_distance=50.0),
        trip(pickup=h(8)),
        trip(pickup=h(9), fare_amount=20.0),
    ]


EXPECTED_YELLOW = {
    "missing_timestamp": 1,
    "missing_zone": 4,
    "outside_study_year": 1,
    "outside_source_month": 1,
    "dropoff_before_pickup": 1,
    "non_positive_duration": 1,
    "excessive_duration": 1,
    "invalid_distance": 2,
    "invalid_fare": 2,
    "extreme_distance": 1,
    "extreme_total": 1,
    "excessive_speed": 1,
    "duplicate_trip": 2,
}


def write_lookup(raw_dir):
    path = raw_dir / "zones" / "taxi_zone_lookup.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['"LocationID","Borough","Zone","service_zone"']
    lines += [
        f'{i},"Manhattan","Zone {i}","Yellow Zone"' for i in range(1, 264)
    ]
    lines += ['264,"Unknown","N/A","N/A"', '265,"N/A","Outside of NYC","N/A"']
    path.write_text("\n".join(lines) + "\n")


def write_harmonized(settings, service, month, rows):
    path = clean.output_path(settings.harmonized_dir, service, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(":memory:") as con:
        con.sql(
            "CREATE TABLE t ("
            + ", ".join(f"{n} {t}" for n, t in CANONICAL_SCHEMA) + ")"
        )
        con.executemany(
            f"INSERT INTO t VALUES ({', '.join('?' for _ in COLUMNS)})",
            [[row[c] for c in COLUMNS] for row in rows],
        )
        con.sql(f"COPY t TO {clean.sql_literal(path)} (FORMAT parquet)")
    manifest_path = settings.harmonized_dir / "_manifest.json"
    files = clean.load_json(manifest_path, "files")
    files[path.relative_to(settings.harmonized_dir).as_posix()] = {
        "service": service,
        "rows": len(rows),
        "size_bytes": path.stat().st_size,
        "written_at": datetime.now().isoformat(),
        "transform_id": clean.transform_id(service),
    }
    clean.write_json(manifest_path, {"files": files})


@pytest.fixture
def settings(tmp_path):
    data = tmp_path / "data"
    s = Settings(
        harmonized_dir=data / "processed" / "harmonized",
        trips_dir=data / "processed" / "trips",
        rejected_dir=data / "processed" / "rejected",
        raw_dir=data / "raw",
        db_path=data / "urbanpulse.duckdb",
        report_dir=tmp_path / "reports",
        memory_limit="256MB",
        threads=2,
    )
    write_lookup(s.raw_dir)
    write_harmonized(s, "yellow", 1, yellow_january())
    write_harmonized(s, "green", 1, [
        trip("green", T(2025, 1, 3, 7)), trip("green", T(2025, 1, 4, 7)),
    ])
    write_harmonized(s, "hvfhv", 1, [
        trip("hvfhv", T(2025, 1, 5, 7), passenger_count=None),
        trip("hvfhv", T(2009, 1, 1, 0, 5)),
    ])
    return s


def run(settings, services=clean.SERVICES, months=(1,)):
    settings.trips_dir.mkdir(parents=True, exist_ok=True)
    validate.configure_logging(settings.trips_dir / "_validate.log")
    return validate.run(settings, list(services), list(months))


def manifest(settings):
    path = settings.trips_dir / "_manifest.json"
    return json.loads(path.read_text())["files"]


def read(path, extra=""):
    with duckdb.connect() as con:
        rel = con.sql(
            f"SELECT * FROM read_parquet('{path}', hive_partitioning = false)"
            f" {extra}"
        )
        return [dict(zip(rel.columns, r)) for r in rel.fetchall()]


def test_each_rule_removes_exactly_its_records(settings):
    assert run(settings) == 0
    entry = manifest(settings)["year=2025/month=01/yellow.parquet"]
    assert entry["rejected_by_rule"] == EXPECTED_YELLOW
    assert entry["rows_in"] == 22
    assert entry["rows_kept"] == 3
    assert entry["rows_rejected"] == 19


def test_kept_rows_have_canonical_schema_and_expected_content(settings):
    run(settings)
    path = clean.output_path(settings.trips_dir, "yellow", 1)
    with duckdb.connect() as con:
        described = con.sql(
            f"DESCRIBE SELECT * FROM read_parquet('{path}', "
            "hive_partitioning = false)"
        ).fetchall()
    assert [(r[0], r[1]) for r in described] == list(CANONICAL_SCHEMA)
    rows = read(path)
    assert [r["pickup_datetime"].hour for r in rows] == [8, 9, 10]
    assert rows[2]["dropoff_zone_id"] == 265


def test_duplicate_keeps_first_in_column_order(settings):
    run(settings)
    rows = read(clean.output_path(settings.trips_dir, "yellow", 1))
    nine = [r for r in rows if r["pickup_datetime"].hour == 9]
    assert [r["fare_amount"] for r in nine] == [14.2]


def test_invalid_rows_are_not_counted_as_duplicates(settings):
    run(settings)
    rejected = read(clean.output_path(settings.rejected_dir, "yellow", 1))
    negative = [r for r in rejected if r["trip_distance"] == -1.0]
    assert {r["rejection_rule"] for r in negative} == {"invalid_distance"}


def test_counts_in_any_order_include_overlaps(settings):
    run(settings)
    flagged = manifest(settings)["year=2025/month=01/yellow.parquet"][
        "failing_any_order"
    ]
    assert flagged["invalid_fare"] == 3
    assert flagged["non_positive_duration"] == 2
    assert flagged["outside_source_month"] == 2
    assert flagged["duplicate_trip"] == 2


def test_every_input_row_lands_in_exactly_one_output(settings):
    run(settings)
    columns = ", ".join(COLUMNS)
    for service in clean.SERVICES:
        paths = [
            clean.output_path(root, service, 1)
            for root in (
                settings.harmonized_dir,
                settings.trips_dir,
                settings.rejected_dir,
            )
        ]
        src, kept, rej = (
            f"SELECT {columns} FROM read_parquet('{p}', "
            "hive_partitioning = false)"
            for p in paths
        )
        with duckdb.connect() as con:
            diff = con.sql(
                f"SELECT count(*) FROM (({src}) EXCEPT ALL "
                f"(({kept}) UNION ALL ({rej})))"
            ).fetchall()[0][0]
            extra = con.sql(
                f"SELECT count(*) FROM ((({kept}) UNION ALL ({rej})) "
                f"EXCEPT ALL ({src}))"
            ).fetchall()[0][0]
        assert (diff, extra) == (0, 0), service


def test_rejected_rows_carry_rule_and_flags(settings):
    run(settings)
    rows = read(clean.output_path(settings.rejected_dir, "yellow", 1))
    multi = [
        r for r in rows
        if r["pickup_zone_id"] is None and r["fare_amount"] == -3.0
    ][0]
    assert multi["rejection_rule"] == "missing_zone"
    assert multi["flag_missing_zone"] and multi["flag_invalid_fare"]


def test_unknown_zone_comes_from_the_lookup(settings):
    zones = validate.load_zones(settings.raw_dir)
    assert len(zones.valid) == 265
    assert zones.unknown == (264,)


def test_report_reconciles_and_names_every_rule(settings):
    run(settings)
    md = (settings.report_dir / "data_quality_report.md").read_text()
    payload = json.loads(
        (settings.report_dir / "data_quality_report.json").read_text()
    )
    assert payload["totals"] == {
        "rows_in": 26,
        "rows_removed": 20,
        "rows_kept": 6,
        "fare_offsets_kept": 0,
        "reconciles": True,
    }
    assert "26 initial − 20 removed = 6 final" in md
    assert "**PASS**" in md
    for rule in EXPECTED_YELLOW:
        assert f"`{rule}`" in md
    assert "| **Total removed**" in md
    assert "| `excessive_speed`" in md


def test_rerun_skips_and_threshold_change_rebuilds(settings):
    run(settings)
    first = manifest(settings)
    assert run(settings) == 0
    assert manifest(settings) == first

    lenient = Settings(**{
        **settings.__dict__,
        "thresholds": Thresholds(max_speed_mph=500.0),
    })
    assert run(lenient) == 0
    entry = manifest(lenient)["year=2025/month=01/yellow.parquet"]
    assert "excessive_speed" not in entry["rejected_by_rule"]
    assert entry["rows_kept"] == 4


def test_catalog_views(settings):
    run(settings)
    with duckdb.connect(str(settings.db_path), read_only=True) as con:
        kept = con.sql("SELECT count(*) FROM trips").fetchall()[0][0]
        rejected = con.sql(
            "SELECT rejection_rule, count(*) FROM trips_rejected "
            "WHERE service_type = 'hvfhv' GROUP BY 1"
        ).fetchall()
        types = con.sql(
            "SELECT DISTINCT typeof(year), typeof(month) FROM trips"
        ).fetchall()
    assert kept == 6
    assert rejected == [("outside_study_year", 1)]
    assert types == [("INTEGER", "INTEGER")]


def test_changed_harmonized_file_fails_only_that_file(settings):
    path = clean.output_path(settings.harmonized_dir, "green", 1)
    path.write_bytes(path.read_bytes() + b"x")
    assert run(settings) == 1
    files = manifest(settings)
    assert "year=2025/month=01/green.parquet" not in files
    assert "year=2025/month=01/yellow.parquet" in files


def test_setup_problems_exit_early(settings, tmp_path):
    (settings.raw_dir / "zones" / "taxi_zone_lookup.csv").unlink()
    assert run(settings) == 2
    empty = Settings(
        harmonized_dir=tmp_path / "none", trips_dir=tmp_path / "trips"
    )
    assert run(empty) == 2


def test_end_to_end_after_clean(tmp_path):
    from tests.test_clean import default_rows, write_raw

    data = tmp_path / "data"
    raw = data / "raw"
    write_lookup(raw)
    for service in clean.SERVICES:
        write_raw(raw, service, 1, default_rows(service, 1))
    clean_settings = clean.Settings(
        raw_dir=raw,
        out_dir=data / "processed" / "harmonized",
        db_path=data / "u.duckdb",
    )
    clean_settings.out_dir.mkdir(parents=True)
    assert clean.run(clean_settings, list(clean.SERVICES), [1]) == 0

    code = validate.main([
        "--months", "1",
        "--harmonized-dir", str(clean_settings.out_dir),
        "--trips-dir", str(data / "processed" / "trips"),
        "--rejected-dir", str(data / "processed" / "rejected"),
        "--raw-dir", str(raw),
        "--db-path", str(data / "u.duckdb"),
        "--report-dir", str(tmp_path / "reports"),
        "--memory-limit", "256MB",
    ])
    assert code == 0
    payload = json.loads(
        (tmp_path / "reports" / "data_quality_report.json").read_text()
    )
    assert payload["totals"]["rows_in"] == 9
    assert payload["totals"]["rows_kept"] == 3
    assert not (data / "processed" / ".duckdb_spill_validate").exists()


def test_study_window_and_rules_fingerprint():
    assert validate.STUDY_END_EXCLUSIVE == date(2026, 1, 1)
    zones = validate.Zones(tuple(range(1, 266)), (264,))
    base = validate.rules_id(Thresholds(), zones)
    assert base == validate.rules_id(Thresholds(), zones)
    assert base != validate.rules_id(Thresholds(max_speed_mph=90), zones)


def flex_offset_month() -> list[dict]:
    """February Yellow rows exercising the Flex Fare offset exemption."""
    h = lambda hour: T(2025, 2, 3, hour)  # noqa: E731
    flex = {
        "payment_type": 0,
        "passenger_count": None,
        "congestion_surcharge": None,
        "tip_amount": 0.0,
    }
    return [
        trip(pickup=h(8)),
        trip(pickup=h(9), fare_amount=-4.75, total_amount=3.0, **flex),
        trip(
            pickup=h(10), fare_amount=-1.5, total_amount=-1.0,
            cbd_congestion_fee=0.0, **flex,
        ),
        trip(pickup=h(11), fare_amount=0.0, total_amount=-3.25, **flex),
        trip(
            pickup=h(12), fare_amount=-4.75, total_amount=3.0,
            pickup_zone_id=None, **flex,
        ),
        trip(
            pickup=h(13), fare_amount=-24.0, total_amount=-30.0,
            payment_type=4,
        ),
    ]


@pytest.fixture
def offset_settings(settings):
    write_harmonized(settings, "yellow", 2, flex_offset_month())
    assert run(settings, services=("yellow",), months=(2,)) == 0
    return settings


def test_fare_offsets_are_kept_with_null_amounts(offset_settings):
    entry = manifest(offset_settings)["year=2025/month=02/yellow.parquet"]
    assert entry["rows_in"] == 6
    assert entry["rows_kept"] == 3
    assert entry["fare_offsets_kept"] == 2
    assert entry["rejected_by_rule"] == {"invalid_fare": 2, "missing_zone": 1}

    rows = read(clean.output_path(offset_settings.trips_dir, "yellow", 2))
    by_hour = {r["pickup_datetime"].hour: r for r in rows}
    assert sorted(by_hour) == [8, 9, 10]
    assert (by_hour[8]["fare_amount"], by_hour[8]["total_amount"]) == (
        14.2, 24.95,
    )
    for hour in (9, 10):
        assert by_hour[hour]["fare_amount"] is None
        assert by_hour[hour]["total_amount"] is None
        assert by_hour[hour]["trip_distance"] == 2.5
    assert by_hour[9]["cbd_congestion_fee"] == 0.75


def test_fare_offsets_keep_the_canonical_schema(offset_settings):
    path = clean.output_path(offset_settings.trips_dir, "yellow", 2)
    with duckdb.connect() as con:
        described = con.sql(
            f"DESCRIBE SELECT * FROM read_parquet('{path}', "
            "hive_partitioning = false)"
        ).fetchall()
    assert [(r[0], r[1]) for r in described] == list(CANONICAL_SCHEMA)


def test_rejected_rows_keep_original_amounts(offset_settings):
    rows = read(clean.output_path(offset_settings.rejected_dir, "yellow", 2))
    by_hour = {r["pickup_datetime"].hour: r for r in rows}

    offset = by_hour[12]
    assert offset["rejection_rule"] == "missing_zone"
    assert (offset["fare_amount"], offset["total_amount"]) == (-4.75, 3.0)
    assert offset["fare_offset"] is True
    assert offset["flag_invalid_fare"] is False

    zero_fare = by_hour[11]
    assert zero_fare["rejection_rule"] == "invalid_fare"
    assert zero_fare["fare_offset"] is False

    refund = by_hour[13]
    assert refund["rejection_rule"] == "invalid_fare"
    assert refund["fare_offset"] is False


def test_report_counts_fare_offsets(offset_settings):
    md = (offset_settings.report_dir / "data_quality_report.md").read_text()
    payload = json.loads(
        (offset_settings.report_dir / "data_quality_report.json").read_text()
    )
    assert "## Flex Fare offset records kept" in md
    assert payload["totals"]["fare_offsets_kept"] == 2
    assert payload["totals"]["rows_kept"] == 3
    assert payload["fare_offset"]["nulled_columns"] == [
        "fare_amount", "total_amount",
    ]


def test_fare_offset_rule_is_part_of_the_fingerprint(monkeypatch):
    zones = validate.Zones(tuple(range(1, 266)), (264,))
    base = validate.rules_id(Thresholds(), zones)
    monkeypatch.setattr(
        validate, "FARE_OFFSET_CONDITION", "payment_type = 99"
    )
    assert validate.rules_id(Thresholds(), zones) != base
