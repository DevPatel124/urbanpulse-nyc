"""Tests for src/features/build_panel.py on synthetic trips.

The synthetic ``trips`` table uses the canonical 17-column schema plus
the year/month view columns, so the SQL runs exactly as on the real
catalog.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime

import duckdb
import pytest

from src.features import build_panel as bp

TRIPS_DDL = """
CREATE TABLE trips (
    service_type VARCHAR,
    provider_id VARCHAR,
    pickup_datetime TIMESTAMP,
    dropoff_datetime TIMESTAMP,
    pickup_zone_id INTEGER,
    dropoff_zone_id INTEGER,
    passenger_count INTEGER,
    payment_type INTEGER,
    trip_distance DOUBLE,
    trip_duration_minutes DOUBLE,
    fare_amount DOUBLE,
    tip_amount DOUBLE,
    tolls_amount DOUBLE,
    congestion_surcharge DOUBLE,
    cbd_congestion_fee DOUBLE,
    airport_fee DOUBLE,
    total_amount DOUBLE,
    year INTEGER,
    month INTEGER
)
"""

INSERT_SQL = """
INSERT INTO trips
SELECT
    service_type,
    '1',
    pickup_datetime,
    pickup_datetime + INTERVAL 12 MINUTE,
    pickup_zone_id,
    pickup_zone_id,
    1, 1, 2.0, 12.0, 15.0, 2.0, 0.0, 2.5, 0.75, 0.0, 20.25,
    2025,
    month(pickup_datetime)
FROM (VALUES {values}) AS v(service_type, pickup_datetime, pickup_zone_id)
"""

BASE_TRIPS = [
    ("yellow", "2025-01-01 00:00:00", 1),
    ("yellow", "2025-01-01 00:59:59", 1),
    ("green", "2025-01-01 00:30:00", 1),
    ("hvfhv", "2025-12-31 23:59:59", 263),
    ("hvfhv", "2025-06-15 08:10:00", 132),
    ("hvfhv", "2025-06-15 08:20:00", 132),
    ("hvfhv", "2025-06-15 08:59:00", 132),
    ("yellow", "2025-06-15 08:45:00", 132),
    ("hvfhv", "2025-03-09 02:15:00", 161),
    ("yellow", "2025-11-02 01:10:00", 161),
    ("hvfhv", "2025-11-02 01:20:00", 161),
    ("hvfhv", "2025-11-02 01:50:00", 161),
    ("hvfhv", "2025-07-01 12:05:00", 265),
    ("hvfhv", "2025-07-01 12:15:00", 265),
    ("hvfhv", "2025-07-01 12:25:00", 265),
    ("hvfhv", "2025-07-01 13:00:00", 265),
    ("yellow", "2025-07-01 12:30:00", 265),
]


def _sql_value(service, ts, zone):
    zone_sql = "NULL" if zone is None else str(zone)
    return f"('{service}', TIMESTAMP '{ts}', CAST({zone_sql} AS INTEGER))"


def make_con(trips=BASE_TRIPS):
    con = duckdb.connect()
    con.sql(TRIPS_DDL)
    if trips:
        values = ", ".join(_sql_value(*t) for t in trips)
        con.sql(INSERT_SQL.format(values=values))
    return con


def panel_sql(out_dir, query):
    path = bp.sql_literal(str(out_dir / bp.PANEL_FILENAME))
    con = duckdb.connect()
    try:
        return con.sql(
            query.format(panel=f"read_parquet({path})")
        ).fetchall()
    finally:
        con.close()


def cell(out_dir, zone, hour):
    rows = panel_sql(
        out_dir,
        "SELECT yellow_trips, green_trips, hvfhv_trips, total_trips "
        f"FROM {{panel}} WHERE zone_id = {zone} "
        f"AND pickup_hour = TIMESTAMP '{hour}'",
    )
    assert len(rows) == 1
    return rows[0]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("panel")
    con = make_con()
    manifest = bp.build_panel(con, out_dir)
    con.close()
    return out_dir, manifest


def test_grid_constants():
    assert bp.N_ZONES == 263
    assert bp.N_HOURS == 8_760
    assert bp.N_ROWS == 2_303_880
    assert bp.N_DST_ROWS == 526
    assert bp.EXCLUDED_ZONES == (264, 265)


def test_full_grid_one_row_per_cell(built):
    out_dir, _ = built
    (row,) = panel_sql(
        out_dir,
        "SELECT count(*), count(DISTINCT zone_id), "
        "count(DISTINCT pickup_hour), "
        "count(DISTINCT (zone_id, pickup_hour)), "
        "min(zone_id), max(zone_id), "
        "min(pickup_hour), max(pickup_hour) FROM {panel}",
    )
    assert row[:6] == (2_303_880, 263, 8_760, 2_303_880, 1, 263)
    assert row[6] == datetime(2025, 1, 1, 0)
    assert row[7] == datetime(2025, 12, 31, 23)


def test_schema_matches_contract(built):
    out_dir, _ = built
    path = bp.sql_literal(str(out_dir / bp.PANEL_FILENAME))
    con = duckdb.connect()
    cols = con.sql(
        f"DESCRIBE SELECT * FROM read_parquet({path})"
    ).fetchall()
    con.close()
    assert {c[0]: c[1] for c in cols} == bp.PANEL_COLUMNS
    assert [c[0] for c in cols] == list(bp.PANEL_COLUMNS)


def unsorted_rows(out_dir):
    path = bp.sql_literal(str(out_dir / bp.PANEL_FILENAME))
    con = duckdb.connect()
    (bad,) = con.sql(
        "SELECT count(*) FROM ("
        "SELECT zone_id, pickup_hour, "
        "lag(zone_id) OVER (ORDER BY file_row_number) AS pz, "
        "lag(pickup_hour) OVER (ORDER BY file_row_number) AS ph "
        f"FROM read_parquet({path}, file_row_number = true)) "
        "WHERE zone_id < pz OR (zone_id = pz AND pickup_hour <= ph)"
    ).fetchall()[0]
    con.close()
    return bad


def test_sorted_by_zone_then_hour(built):
    out_dir, _ = built
    assert unsorted_rows(out_dir) == 0


def test_counts_land_in_correct_cells(built):
    out_dir, _ = built
    assert cell(out_dir, 1, "2025-01-01 00:00:00") == (2, 1, 0, 3)
    assert cell(out_dir, 132, "2025-06-15 08:00:00") == (1, 0, 3, 4)
    assert cell(out_dir, 263, "2025-12-31 23:00:00") == (0, 0, 1, 1)
    assert cell(out_dir, 1, "2025-01-01 01:00:00") == (0, 0, 0, 0)


def test_empty_hours_zero_filled(built):
    out_dir, manifest = built
    (row,) = panel_sql(
        out_dir,
        "SELECT count_if(total_trips = 0), count_if(total_trips > 0), "
        "count(*) - count(total_trips) FROM {panel}",
    )
    assert row == (2_303_880 - 5, 5, 0)
    assert manifest["panel"]["zero_trip_cells"] == 2_303_880 - 5


def test_total_is_sum_of_services(built):
    out_dir, _ = built
    (bad,) = panel_sql(
        out_dir,
        "SELECT count_if(total_trips <> yellow_trips + green_trips "
        "+ hvfhv_trips) FROM {panel}",
    )[0]
    assert bad == 0


def test_excluded_zones_absent_and_reconciled(built):
    out_dir, manifest = built
    (n,) = panel_sql(
        out_dir, "SELECT count(*) FROM {panel} WHERE zone_id > 263"
    )[0]
    assert n == 0
    recon = manifest["reconciliation"]["by_service"]
    assert recon["yellow"] == {
        "trips_view": 5, "panel": 4, "zone_264": 0, "zone_265": 1,
        "difference": 0,
    }
    assert recon["green"]["panel"] == 1
    assert recon["hvfhv"] == {
        "trips_view": 11, "panel": 7, "zone_264": 0, "zone_265": 4,
        "difference": 0,
    }
    assert recon["all"]["trips_view"] == len(BASE_TRIPS)
    assert recon["all"]["panel"] == 12
    assert manifest["reconciliation"]["status"] == "PASS"


def test_dst_rows_flagged_and_kept(built):
    out_dir, manifest = built
    rows = panel_sql(
        out_dir,
        "SELECT pickup_hour, count(*) FROM {panel} "
        "WHERE is_dst_transition GROUP BY pickup_hour ORDER BY 1",
    )
    assert rows == [
        (datetime(2025, 3, 9, 2), 263),
        (datetime(2025, 11, 2, 1), 263),
    ]
    assert cell(out_dir, 161, "2025-03-09 02:00:00") == (0, 0, 1, 1)
    assert cell(out_dir, 161, "2025-11-02 01:00:00") == (1, 0, 2, 3)
    assert manifest["dst"]["rows_flagged"] == 526
    assert manifest["dst"]["trips"] == {
        "spring_forward": 1, "fall_back": 3,
    }


def test_neighbouring_hours_not_flagged(built):
    out_dir, _ = built
    (n,) = panel_sql(
        out_dir,
        "SELECT count_if(is_dst_transition) FROM {panel} WHERE "
        "pickup_hour IN (TIMESTAMP '2025-03-09 01:00:00', "
        "TIMESTAMP '2025-03-09 03:00:00', "
        "TIMESTAMP '2025-11-02 00:00:00', "
        "TIMESTAMP '2025-11-02 02:00:00')",
    )[0]
    assert n == 0


def test_manifest_file_matches_return_value(built):
    out_dir, manifest = built
    on_disk = json.loads((out_dir / bp.MANIFEST_FILENAME).read_text())
    assert on_disk == manifest
    assert on_disk["panel"]["rows"] == 2_303_880
    assert on_disk["panel"]["columns"] == bp.PANEL_COLUMNS
    assert on_disk["panel"]["sort_order"] == ["zone_id", "pickup_hour"]
    assert on_disk["panel"]["target"] == "total_trips"
    assert on_disk["source"]["view"] == "trips"
    assert on_disk["panel"]["sha256"] == bp.sha256(
        out_dir / bp.PANEL_FILENAME
    )


def test_no_temp_artifacts_left(built):
    out_dir, _ = built
    assert sorted(p.name for p in out_dir.iterdir()) == [
        bp.MANIFEST_FILENAME, bp.PANEL_FILENAME,
    ]


def test_random_trips_match_python_oracle(tmp_path):
    con = make_con(trips=[])
    con.sql("SELECT setseed(0.42)")
    con.sql(
        "INSERT INTO trips (service_type, pickup_datetime, "
        "pickup_zone_id) SELECT "
        "['yellow', 'green', 'hvfhv'][1 + CAST(floor(random() * 3) "
        "AS INTEGER)], "
        "TIMESTAMP '2025-01-01' + to_microseconds(CAST(floor(random() "
        "* 31536000000000) AS BIGINT)), "
        "1 + CAST(floor(random() * 264) AS INTEGER) "
        "FROM range(20000)"
    )
    con.sql(
        "UPDATE trips SET pickup_zone_id = 265 "
        "WHERE pickup_zone_id = 264"
    )
    raw = con.sql(
        "SELECT service_type, pickup_datetime, pickup_zone_id FROM trips"
    ).fetchall()
    bp.build_panel(con, tmp_path)
    con.close()
    expected = Counter()
    for service, ts, zone in raw:
        if zone <= 263:
            hour = ts.replace(minute=0, second=0, microsecond=0)
            expected[(zone, hour, service)] += 1
    got = Counter()
    for zone, hour, y, g, h in panel_sql(
        tmp_path,
        "SELECT zone_id, pickup_hour, yellow_trips, green_trips, "
        "hvfhv_trips FROM {panel} WHERE total_trips > 0",
    ):
        for service, n in zip(bp.SERVICES, (y, g, h)):
            if n:
                got[(zone, hour, service)] = n
    assert got == expected


def test_empty_source_gives_zero_grid(tmp_path):
    con = make_con(trips=[])
    manifest = bp.build_panel(con, tmp_path)
    con.close()
    assert manifest["panel"]["rows"] == 2_303_880
    assert manifest["panel"]["zero_trip_share"] == 1.0
    assert manifest["reconciliation"]["by_service"]["all"]["panel"] == 0


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("hvfhv", "2025-05-01 10:00:00", 264), "zone 264"),
        (("yellow", "2025-05-01 10:00:00", 999), "pickup zone outside"),
        (("yellow", "2025-05-01 10:00:00", None), "pickup zone outside"),
        (("green", "2026-01-01 00:30:00", 10), "outside the hourly grid"),
        (("green", "2024-12-31 23:59:00", 10), "outside the hourly grid"),
        (("fhv", "2025-05-01 10:00:00", 10), "unexpected service_type"),
    ],
)
def test_bad_input_fails_without_publishing(tmp_path, extra, message):
    con = make_con(trips=[*BASE_TRIPS, extra])
    with pytest.raises(bp.PanelBuildError, match=message):
        bp.build_panel(con, tmp_path)
    con.close()
    assert list(tmp_path.iterdir()) == []


def test_failed_build_keeps_previous_panel(tmp_path):
    con = make_con()
    first = bp.build_panel(con, tmp_path)
    panel_bytes = (tmp_path / bp.PANEL_FILENAME).read_bytes()
    con.sql(
        "UPDATE trips SET pickup_zone_id = 264 "
        "WHERE pickup_zone_id = 132"
    )
    with pytest.raises(bp.PanelBuildError):
        bp.build_panel(con, tmp_path)
    con.close()
    assert (tmp_path / bp.PANEL_FILENAME).read_bytes() == panel_bytes
    on_disk = json.loads((tmp_path / bp.MANIFEST_FILENAME).read_text())
    assert on_disk == first
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        bp.MANIFEST_FILENAME, bp.PANEL_FILENAME,
    ]


def test_counts_table_dropped_after_build(tmp_path):
    con = make_con()
    bp.build_panel(con, tmp_path)
    tables = con.sql(
        "SELECT table_name FROM duckdb_tables() WHERE temporary"
    ).fetchall()
    con.close()
    assert tables == []


@pytest.mark.parametrize(
    "name", ["trips; DROP TABLE trips", "trips--", "1trips", "a.b", ""]
)
def test_source_must_be_plain_identifier(tmp_path, name):
    con = make_con()
    with pytest.raises(ValueError):
        bp.build_panel(con, tmp_path, source=name)
    con.close()


def test_each_query_scans_source_once():
    for sql in (bp.COUNTS_SQL, bp.SOURCE_TOTALS_SQL):
        assert len(re.findall(r"\{source\}", sql)) == 1
    for sql in (bp.COVERAGE_SQL, bp.EXCLUDED_SQL, bp.PANEL_SQL,
                bp.PANEL_STATS_SQL):
        assert "{source}" not in sql


def test_reconcile_detects_difference():
    panel = {"yellow_sum": 9, "green_sum": 1, "hvfhv_sum": 7,
             "total_sum": 17}
    keys = (*bp.SERVICES, "all")
    excluded = {"264": {k: 0 for k in keys}, "265": {k: 0 for k in keys}}
    source = {"by_service": {"yellow": 10, "green": 1, "hvfhv": 7,
                             "all": 18}}
    recon = bp.reconcile(panel, excluded, source)
    assert recon["yellow"]["difference"] == 1
    assert recon["all"]["difference"] == 1
    assert recon["hvfhv"]["difference"] == 0


def test_format_summary(built):
    _, manifest = built
    text = bp.format_summary(manifest)
    assert "2,303,880 = 263 zones x 8,760 hours" in text
    assert "Reconciliation: PASS" in text
    assert "zone_265" in text
    first, *rest = text.splitlines()
    assert first.startswith("Demand panel: ")
    assert all(len(line) <= 100 for line in rest)


def test_main_success_and_failure(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(bp, "raise_open_file_limit",
                        lambda: calls.append("limit"))
    monkeypatch.setattr(bp, "SPILL_DIR", tmp_path / "spill")
    monkeypatch.setattr(bp, "connect", lambda *args: make_con())
    code = bp.main(["--output-dir", str(tmp_path)])
    assert code == 0
    assert calls == ["limit"]
    assert "Reconciliation: PASS" in capsys.readouterr().out
    assert (tmp_path / bp.PANEL_FILENAME).exists()

    bad = [*BASE_TRIPS, ("hvfhv", "2025-05-01 10:00:00", 264)]
    monkeypatch.setattr(bp, "connect", lambda *args: make_con(bad))
    code = bp.main(["--output-dir", str(tmp_path / "bad")])
    assert code == 1
    assert "[FAIL]" in capsys.readouterr().err


def test_main_end_to_end_read_only_catalog(tmp_path, monkeypatch, capsys):
    """Real build_aggregates.connect: read-only catalog, memory cap,
    spill dir and preserve_insertion_order = false (multi-threaded)."""
    trips_file = tmp_path / "trips.parquet"
    db_path = tmp_path / "catalog.duckdb"
    src = make_con()
    src.sql(
        f"COPY trips TO {bp.sql_literal(str(trips_file))} "
        "(FORMAT parquet)"
    )
    src.close()
    with duckdb.connect(str(db_path)) as cat:
        cat.sql(
            "CREATE VIEW trips AS SELECT * FROM "
            f"read_parquet({bp.sql_literal(str(trips_file))})"
        )
    spill = tmp_path / "spill"
    monkeypatch.setattr(bp, "SPILL_DIR", spill)
    out_dir = tmp_path / "panel"
    code = bp.main([
        "--db-path", str(db_path), "--output-dir", str(out_dir),
        "--memory-limit", "1GB", "--threads", "2",
    ])
    assert code == 0
    assert "Reconciliation: PASS" in capsys.readouterr().out
    assert unsorted_rows(out_dir) == 0
    assert not spill.exists()
    manifest = json.loads((out_dir / bp.MANIFEST_FILENAME).read_text())
    assert manifest["reconciliation"]["by_service"]["all"]["panel"] == 12
    assert manifest["source"]["db_path"] == str(db_path.resolve())
