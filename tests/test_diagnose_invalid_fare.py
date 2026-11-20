"""Tests for src/eda/diagnose_invalid_fare.py on a small synthetic catalog."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from src.eda import diagnose_invalid_fare as dif

COLUMN_DDL = """
    service_type VARCHAR, provider_id VARCHAR,
    pickup_datetime TIMESTAMP, dropoff_datetime TIMESTAMP,
    pickup_zone_id INTEGER, dropoff_zone_id INTEGER,
    passenger_count BIGINT, payment_type BIGINT,
    trip_distance DOUBLE, trip_duration_minutes DOUBLE,
    fare_amount DOUBLE, tip_amount DOUBLE, tolls_amount DOUBLE,
    congestion_surcharge DOUBLE, cbd_congestion_fee DOUBLE,
    airport_fee DOUBLE, total_amount DOUBLE
"""


def _row(svc, pu, zone_pu, zone_do, fare, total, pay, provider="2", tip=0.0):
    """One canonical row; dropoff is 10 minutes after pickup."""
    return (
        svc,
        provider,
        pu,
        f"{pu[:14]}{int(pu[14:16]) + 10:02d}:00",
        zone_pu,
        zone_do,
        1 if svc != "hvfhv" else None,
        pay,
        1.5,
        10.0,
        fare,
        tip,
        0.0,
        2.5,
        0.75,
        0.0,
        total,
    )


# Valid Yellow trips (three of them get reversal records below).
VALID = [
    _row("yellow", "2025-01-06 08:00:00", 161, 230, 12.5, 18.0, 1, tip=2.0),
    _row("yellow", "2025-01-06 09:00:00", 162, 236, 20.0, 27.5, 1),
    _row("yellow", "2025-02-03 10:00:00", 48, 68, 9.3, 14.1, 2),
    _row("yellow", "2025-02-03 11:00:00", 79, 107, 15.0, 21.0, 1),
    _row("green", "2025-01-06 08:00:00", 74, 75, 11.0, 13.0, 1),
    _row("hvfhv", "2025-01-06 08:00:00", 161, 230, 25.0, 35.0, None, "HV0003"),
]

INVALID_FARE = [
    # exact reversals of VALID[0], VALID[1] and VALID[2]
    _row("yellow", "2025-01-06 08:00:00", 161, 230, -12.5, -18.0, 4),
    _row("yellow", "2025-01-06 09:00:00", 162, 236, -20.0, -27.5, 4),
    _row("yellow", "2025-02-03 10:00:00", 48, 68, -9.3, -14.1, 3),
    # same trip keys as VALID[3] but a different (partial) amount
    _row("yellow", "2025-02-03 11:00:00", 79, 107, -5.0, -6.0, 3),
    # negative without any counterpart
    _row("yellow", "2025-02-04 12:00:00", 237, 236, -3.0, -4.5, 2, "1"),
    # null fare / null total
    _row("yellow", "2025-02-05 13:00:00", 237, 236, None, None, 0),
    _row("yellow", "2025-02-05 14:00:00", 237, 236, None, 10.0, 0),
    # valid fare but negative total
    _row("yellow", "2025-02-05 15:00:00", 237, 236, 8.0, -1.0, 1),
    # Green row with the same rule must be ignored
    _row("green", "2025-01-06 08:00:00", 74, 75, -11.0, -13.0, 4),
]

# Yellow row with an invalid fare that an earlier rule removed first.
EARLIER_RULE = [
    _row("yellow", "2025-02-06 08:00:00", 1, 1, -7.0, -7.0, 4),
]

# Yellow row rejected for a reason unrelated to the fare.
OTHER_REJECT = [
    _row("yellow", "2025-02-07 08:00:00", 1, 1, 7.0, 9.0, 1),
]


def _insert(con, table, rows, rule=None):
    width = 17 + (1 if rule is not None else 0)
    marks = ", ".join(["?"] * width)
    for r in rows:
        con.execute(
            f"INSERT INTO {table} VALUES ({marks})",
            list(r) + ([rule] if rule is not None else []),
        )


@pytest.fixture()
def catalog(tmp_path: Path) -> Path:
    db = tmp_path / "urbanpulse.duckdb"
    con = duckdb.connect(str(db))
    con.sql(f"CREATE TABLE trips ({COLUMN_DDL}, year INTEGER, month INTEGER)")
    con.sql(f"CREATE TABLE trips_harmonized ({COLUMN_DDL})")
    con.sql(
        f"CREATE TABLE trips_rejected ({COLUMN_DDL}, rejection_rule VARCHAR)"
    )
    for r in VALID:
        con.execute(
            "INSERT INTO trips VALUES (" + ", ".join(["?"] * 19) + ")",
            list(r) + [2025, int(r[2][5:7])],
        )
    _insert(
        con,
        "trips_harmonized",
        VALID + INVALID_FARE + EARLIER_RULE + OTHER_REJECT,
    )
    _insert(con, "trips_rejected", INVALID_FARE, "invalid_fare")
    _insert(con, "trips_rejected", EARLIER_RULE, "missing_zone")
    _insert(con, "trips_rejected", OTHER_REJECT, "excessive_speed")
    con.close()
    return db


@pytest.fixture()
def con(catalog: Path):
    c = dif.connect(catalog)
    yield c
    c.close()


def _dicts(table):
    return [dict(zip(table["columns"], r)) for r in table["rows"]]


def test_amount_state_sql_classifies_values():
    c = duckdb.connect()
    expr = dif.amount_state_sql("x")
    got = c.sql(
        f"SELECT {expr} FROM (VALUES (NULL), (-1.0), (0.0), (2.5)) t(x)"
    ).fetchall()
    assert [g[0] for g in got] == ["null", "negative", "zero", "positive"]


def test_payment_label_sql_maps_codes():
    c = duckdb.connect()
    expr = dif.payment_label_sql("p")
    got = c.sql(
        f"SELECT {expr} FROM (VALUES (0), (1), (4), (6), (9), (NULL)) t(p)"
    ).fetchall()
    assert [g[0] for g in got] == [
        "Flex Fare trip",
        "Credit card",
        "Dispute",
        "Voided trip",
        "Other (9)",
        "NULL",
    ]


def test_connect_is_read_only_but_allows_temp_tables(con):
    con.sql("CREATE TEMP TABLE t AS SELECT 1 AS a")
    assert con.sql("SELECT a FROM t").fetchall() == [(1,)]
    with pytest.raises(duckdb.Error):
        con.sql("CREATE TABLE persistent AS SELECT 1 AS a")


def test_connect_missing_db_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dif.connect(tmp_path / "nope.duckdb")


def test_check_schema_confirms_17_columns(con):
    s = dif.check_schema(con)
    assert len(s["canonical_columns"]) == 17
    assert s["canonical_order_matches"] is True
    assert s["extra_columns"] == ["year", "month"]


def test_check_schema_raises_on_missing_column():
    c = duckdb.connect()
    c.sql("CREATE TABLE trips (service_type VARCHAR, fare_amount DOUBLE)")
    with pytest.raises(dif.SchemaError):
        dif.check_schema(c)


def test_headline_counts_only_yellow_invalid_fare(con):
    h = dif.headline(con)
    assert h["n_invalid_fare"] == 8
    assert h["n_yellow_harmonized"] == 14
    assert h["n_yellow_rejected"] == 10
    assert h["pct_of_yellow_rejected"] == 80.0


def test_state_matrix(con):
    rows = {
        (r["fare_state"], r["total_state"]): r["n_rows"]
        for r in _dicts(dif.state_matrix(con))
    }
    assert rows == {
        ("negative", "negative"): 5,
        ("null", "null"): 1,
        ("null", "positive"): 1,
        ("positive", "negative"): 1,
    }


def test_by_payment_type(con):
    rows = {r["payment_label"]: r for r in _dicts(dif.by_payment_type(con))}
    assert rows["Dispute"]["n_rows"] == 2
    assert rows["No charge"]["fare_negative"] == 2
    assert rows["Flex Fare trip"]["fare_null"] == 2
    assert rows["Flex Fare trip"]["total_null"] == 1
    assert rows["Credit card"]["total_negative"] == 1
    assert sum(r["n_rows"] for r in rows.values()) == 8


def test_payment_rate_uses_all_yellow_rows(con):
    rows = {r["payment_type"]: r for r in _dicts(dif.payment_rate(con))}
    assert rows[4]["n_all"] == 3
    assert rows[4]["n_invalid"] == 2
    assert rows[0]["pct_invalid"] == 100.0


def test_by_provider_and_month(con):
    prov = {
        r["provider_id"]: r["n_rows"] for r in _dicts(dif.by_provider(con))
    }
    assert prov == {"2": 7, "1": 1}
    month = {r["month"]: r for r in _dicts(dif.by_month(con))}
    assert month[1]["n_invalid"] == 2
    assert month[2]["n_invalid"] == 6
    assert month[2]["fare_null"] == 2


def test_top_negative_fares(con):
    rows = _dicts(dif.top_negative_fares(con))
    assert len(rows) == 5
    assert all(r["fare_amount"] < 0 for r in rows)


def test_amount_profile_groups_by_state(con):
    rows = {r["fare_state"]: r for r in _dicts(dif.amount_profile(con))}
    assert rows["negative"]["n_rows"] == 5
    assert rows["null"]["n_rows"] == 2


def test_mirror_check(con):
    m = dif.mirror_check(con)
    assert m["n_negative_fare"] == 5
    assert m["same_trip_any"] == 4
    assert m["exact_reversal_any"] == 3
    assert m["same_trip_validated"] == 4
    assert m["exact_reversal_validated"] == 3
    assert m["pct_exact_reversal_any"] == 60.0
    assert con.sql(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = '_neg'"
    ).fetchall() == [(0,)]


def test_incidence_by_rule(con):
    rows = {
        r["rejection_rule"]: r["n_rows"]
        for r in _dicts(dif.incidence_by_rule(con))
    }
    assert rows == {"invalid_fare": 8, "missing_zone": 1}


def test_run_diagnostic_and_outputs(con, tmp_path):
    results = dif.run_diagnostic(con)
    for key in ("schema", "column_coverage", "payment_mix", "mirror_check"):
        assert key in results
    assert any("8 Yellow rows" in s for s in results["summary"])
    md, js = dif.write_outputs(results, tmp_path / "reports")
    text = md.read_text()
    assert "## Breakdown by payment_type" in text
    assert "Reversal (mirror) check" in text
    assert json.loads(js.read_text())["headline"]["n_invalid_fare"] == 8


def test_run_diagnostic_skips(con):
    results = dif.run_diagnostic(con, skip_coverage=True, skip_mirror=True)
    assert "column_coverage" not in results
    assert "mirror_check" not in results


def test_column_coverage_reports_hvfhv_nulls(con):
    rows = {r["service_type"]: r for r in _dicts(dif.column_coverage(con))}
    assert rows["hvfhv"]["pct_nonnull_payment_type"] == 0.0
    assert rows["yellow"]["pct_nonnull_payment_type"] == 100.0
    assert rows["yellow"]["pct_cbd_fee_gt0"] == 100.0


def test_main_writes_reports(catalog, tmp_path, capsys):
    out = tmp_path / "out"
    rc = dif.main(
        ["--db", str(catalog), "--out-dir", str(out), "--skip-mirror"]
    )
    assert rc == 0
    assert (out / "invalid_fare_diagnostic.md").exists()
    assert "Yellow invalid_fare diagnostic" in capsys.readouterr().out


def test_mirror_check_by_payment(con):
    rows = {
        r["payment_label"]: r
        for r in _dicts(dif.mirror_check(con)["by_payment"])
    }
    assert rows["Dispute"]["exact_reversal_any"] == 2
    assert rows["No charge"]["same_trip_any"] == 2
    assert rows["No charge"]["exact_reversal_any"] == 1
    assert rows["Cash"]["exact_reversal_any"] == 0


def test_provider_payment(con):
    rows = {
        (r["provider_id"], r["payment_type"]): r
        for r in _dicts(dif.provider_payment(con))
    }
    assert rows[("1", 2)]["n_all"] == 1
    assert rows[("1", 2)]["pct_invalid"] == 100.0
    assert rows[("2", 4)]["n_all"] == 3
    assert rows[("2", 4)]["n_invalid"] == 2


def _flex(pu, fare, total, tip, congestion, cbd, rule=None):
    r = list(_row("yellow", pu, 161, 230, fare, total, 0, tip=tip))
    r[13], r[14] = congestion, cbd
    return r + ([rule] if rule else [])


@pytest.fixture()
def flex_con():
    c = duckdb.connect()
    c.sql(f"CREATE TABLE trips ({COLUMN_DDL})")
    c.sql(
        f"CREATE TABLE trips_rejected ({COLUMN_DDL}, rejection_rule VARCHAR)"
    )
    rejected = [
        _flex(
            "2025-03-03 08:00:00", -4.75, 3.0, 3.0, 2.5, 0.75, "invalid_fare"
        ),
        _flex("2025-03-03 09:00:00", -1.5, 0.0, 0.0, 0.0, 0.0, "invalid_fare"),
        _flex(
            "2025-03-03 10:00:00", -2.0, 5.0, 1.0, 2.5, 0.75, "invalid_fare"
        ),
    ]
    validated = [
        _flex("2025-03-03 11:00:00", 20.0, 28.0, 3.0, None, 0.75),
        list(_row("yellow", "2025-03-03 12:00:00", 161, 230, 15.0, 22.0, 1)),
    ]
    for r in rejected:
        c.execute(
            "INSERT INTO trips_rejected VALUES ("
            + ", ".join(["?"] * 18)
            + ")",
            r,
        )
    for r in validated:
        c.execute(
            "INSERT INTO trips VALUES (" + ", ".join(["?"] * 17) + ")", r
        )
    yield c
    c.close()


def test_flex_fare_identity(flex_con):
    rows = {r["grp"]: r for r in _dicts(dif.flex_fare_identity(flex_con))}
    rej = rows["rejected Flex Fare (invalid_fare)"]
    assert rej["n_rows"] == 3
    assert rej["pct_total_is_passthrough"] == pytest.approx(66.67)
    assert rej["pct_fare_offsets_fixed"] == pytest.approx(66.67)
    val = rows["validated Flex Fare"]
    assert val["n_rows"] == 1
    assert val["pct_total_is_passthrough"] == 0.0
    assert val["pct_congestion_null"] == 100.0
    assert rows["validated Credit card"]["n_rows"] == 1


def test_flex_fare_components(flex_con):
    rows = _dicts(dif.flex_fare_components(flex_con))
    assert sum(r["n_rows"] for r in rows) == 3
    top = {r["fare_amount"]: r for r in rows}
    assert top[-4.75]["total_minus_tip_tolls_airport"] == 0.0
    assert top[-2.0]["total_minus_tip_tolls_airport"] == 4.0
