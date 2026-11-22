"""Tests for src/eda/build_aggregates.py on nine hand-checkable trips."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timedelta

import duckdb
import pytest

from src.eda import build_aggregates as ba
from src.processing.clean import CANONICAL_SCHEMA, HIVE_TYPES

COLUMNS = [name for name, _ in CANONICAL_SCHEMA]
T = datetime

# Zones: 1 and 2 are CBD, 3 is Manhattan outside the CBD, 4 is Queens.
ZONES = [
    (1, "Manhattan", "CBD One", "Yellow Zone", True),
    (2, "Manhattan", "CBD Two", "Yellow Zone", True),
    (3, "Manhattan", "Uptown", "Yellow Zone", False),
    (4, "Queens", "Queens", "Boro Zone", False),
]


def trip(
    service,
    pickup,
    pu,
    do,
    dist,
    minutes,
    fare,
    tip,
    total,
    cbd,
    payment=1,
    provider="2",
    passengers=1,
):
    return {
        "service_type": service,
        "provider_id": provider,
        "pickup_datetime": pickup,
        "dropoff_datetime": pickup + timedelta(minutes=minutes),
        "pickup_zone_id": pu,
        "dropoff_zone_id": do,
        "passenger_count": passengers if service != "hvfhv" else None,
        "payment_type": payment if service != "hvfhv" else None,
        "trip_distance": dist,
        "trip_duration_minutes": float(minutes),
        "fare_amount": fare,
        "tip_amount": tip,
        "tolls_amount": 0.0,
        "congestion_surcharge": 2.5 if fare is not None else None,
        "cbd_congestion_fee": cbd,
        "airport_fee": 0.0,
        "total_amount": total,
    }


TRIPS = [
    # Yellow: card, card, cash, Flex Fare offset (NULL fare/total), card
    trip("yellow", T(2025, 1, 2, 8, 10), 1, 2, 2.0, 12, 10.0, 2.0, 15.0, 0.0),
    trip("yellow", T(2025, 1, 9, 8, 10), 1, 2, 2.0, 15, 12.0, 3.0, 18.0, 0.75),
    trip(
        "yellow",
        T(2025, 1, 9, 8, 20),
        3,
        1,
        3.0,
        20,
        15.0,
        0.0,
        19.0,
        0.75,
        payment=2,
    ),
    trip(
        "yellow",
        T(2025, 1, 10, 18, 0),
        1,
        3,
        2.5,
        15,
        None,
        0.0,
        None,
        0.75,
        payment=0,
    ),
    trip("yellow", T(2025, 2, 3, 9, 0), 3, 3, 1.0, 6, 8.0, 0.0, 11.0, 0.0),
    # Green
    trip("green", T(2025, 1, 2, 12, 0), 4, 4, 4.0, 16, 18.0, 4.0, 24.0, 0.0),
    # HVFHV (tips always recorded)
    trip(
        "hvfhv",
        T(2025, 1, 4, 23, 0),
        4,
        1,
        5.0,
        20,
        30.0,
        5.0,
        40.0,
        0.0,
        provider="HV0003",
    ),
    trip(
        "hvfhv",
        T(2025, 1, 11, 23, 30),
        4,
        1,
        6.0,
        24,
        35.0,
        0.0,
        45.0,
        1.5,
        provider="HV0003",
    ),
    trip(
        "hvfhv",
        T(2025, 2, 3, 7, 0),
        2,
        4,
        7.0,
        21,
        40.0,
        6.0,
        52.0,
        1.5,
        provider="HV0005",
    ),
]


def write_catalog(root):
    trips_dir = root / "data" / "processed" / "trips"
    with duckdb.connect() as con:
        con.sql(
            "CREATE TABLE t ("
            + ", ".join(f"{n} {d}" for n, d in CANONICAL_SCHEMA)
            + ")"
        )
        con.executemany(
            f"INSERT INTO t VALUES ({', '.join('?' for _ in COLUMNS)})",
            [[row[c] for c in COLUMNS] for row in TRIPS],
        )
        for month in (1, 2):
            for service in ("yellow", "green", "hvfhv"):
                path = (
                    trips_dir
                    / "year=2025"
                    / f"month={month:02d}"
                    / f"{service}.parquet"
                )
                where = (
                    f"service_type = '{service}' "
                    f"AND month(pickup_datetime) = {month}"
                )
                n = con.sql(f"SELECT count(*) FROM t WHERE {where}")
                if n.fetchall()[0][0] == 0:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                con.sql(
                    f"COPY (SELECT * FROM t WHERE {where}) TO '{path}' "
                    "(FORMAT parquet)"
                )
    db = root / "data" / "urbanpulse.duckdb"
    with duckdb.connect(str(db)) as con:
        con.sql(
            "CREATE VIEW trips AS SELECT * FROM read_parquet("
            f"'{trips_dir}/*/*/*.parquet', hive_partitioning = true, "
            f"hive_types = {HIVE_TYPES})"
        )
    return db


def write_zones(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.sql(
            "CREATE TABLE z (LocationID INTEGER, borough VARCHAR, "
            "zone VARCHAR, service_zone VARCHAR, is_cbd BOOLEAN)"
        )
        con.executemany("INSERT INTO z VALUES (?, ?, ?, ?, ?)", ZONES)
        con.sql(f"COPY z TO '{out_dir / ba.ZONES_FILE}' (FORMAT parquet)")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("agg")
    db = write_catalog(root)
    out = root / "data" / "aggregates"
    write_zones(out)
    manifest = ba.run(db, out, exact_quantiles=True, memory_limit="512MB")
    return out, manifest, db


def table(out, name, where="", order=""):
    with duckdb.connect() as con:
        rel = con.sql(
            f"SELECT * FROM '{out / (name + '.parquet')}' "
            f"{'WHERE ' + where if where else ''} "
            f"{'ORDER BY ' + order if order else ''}"
        )
        return [dict(zip(rel.columns, r)) for r in rel.fetchall()]


def one(out, name, where):
    rows = table(out, name, where)
    assert len(rows) == 1, rows
    return rows[0]


def test_manifest_lists_every_table(built):
    out, manifest, _ = built
    assert manifest["source_trips"] == 9
    assert manifest["cbd_zones"] == 2
    assert set(manifest["tables"]) == {a.name for a in ba.AGGREGATES}
    assert manifest["quantile_method"] == "quantile_cont"
    on_disk = json.loads((out / ba.MANIFEST_NAME).read_text())
    assert on_disk["tables"]["volume_daily"]["reconciled_trips"] == 9
    assert on_disk["tables"]["zone_stats"]["reconciled_trips"] == 18
    assert manifest["folder_size_mb"] < ba.SIZE_BUDGET_MB


@pytest.mark.parametrize(
    "name, multiplier",
    [(a.name, a.trip_multiplier) for a in ba.AGGREGATES if a.trip_multiplier],
)
def test_partitioning_tables_cover_every_trip(built, name, multiplier):
    out, _, _ = built
    assert sum(r["n_trips"] for r in table(out, name)) == 9 * multiplier


def test_fare_means_skip_flex_offsets(built):
    out, _, _ = built
    flex = one(
        out, "fare_tip_payment", "service_type = 'yellow' AND payment_type = 0"
    )
    assert flex["n_trips"] == 1 and flex["n_fare"] == 0
    assert flex["avg_fare"] is None and flex["avg_total"] is None
    assert flex["payment_label"] == "Flex Fare trip"
    rows = table(out, "fare_tip_payment", "service_type = 'yellow'")
    fare = sum(r["sum_fare"] or 0 for r in rows)
    n_fare = sum(r["n_fare"] for r in rows)
    assert fare / n_fare == pytest.approx(45.0 / 4)


def test_tips_use_card_trips_and_all_hvfhv(built):
    out, _, _ = built
    card = one(
        out, "fare_tip_payment", "service_type = 'yellow' AND payment_type = 1"
    )
    assert card["n_tip_base"] == 3
    assert card["tip_pct"] == pytest.approx(100 * 5 / 30, abs=1e-3)
    assert card["share_tipped"] == pytest.approx(2 / 3, abs=1e-3)
    cash = one(
        out, "fare_tip_payment", "service_type = 'yellow' AND payment_type = 2"
    )
    assert cash["n_tip_base"] == 0 and cash["tip_pct"] is None
    app = one(out, "fare_tip_payment", "service_type = 'hvfhv'")
    assert app["payment_label"] == "App (HVFHV)"
    assert app["tip_pct"] == pytest.approx(100 * 11 / 105, abs=1e-3)


def test_speed_definitions(built):
    out, _, _ = built
    rows = table(out, "volume_daily", "service_type = 'yellow'")
    dist = sum(r["sum_distance_mi"] for r in rows)
    minutes = sum(r["sum_duration_min"] for r in rows)
    speeds = sum(r["sum_speed_mph"] for r in rows)
    assert dist / (minutes / 60) == pytest.approx(10.5 / (68 / 60))
    assert speeds / 5 == pytest.approx((10 + 8 + 9 + 10 + 10) / 5)
    jan9 = one(
        out,
        "volume_daily",
        "service_type = 'yellow' AND pickup_date = DATE '2025-01-09'",
    )
    assert jan9["n_trips"] == 2
    assert jan9["fee_period"] == "post_fee"
    assert jan9["pickup_weekday"] == 4


def test_holiday_and_fee_period_flags(built):
    out, _, _ = built
    jan2 = one(
        out,
        "volume_daily",
        "service_type = 'green' AND pickup_date = DATE '2025-01-02'",
    )
    assert jan2["fee_period"] == "pre_fee" and jan2["holiday"] is None
    assert ba.HOLIDAYS_2025[datetime(2025, 1, 1).date()] == "New Year's Day"


def test_cbd_segments(built):
    out, _, _ = built
    seg = {
        (r["service_type"], str(r["pickup_date"]), r["cbd_segment"]): r[
            "n_trips"
        ]
        for r in table(out, "cbd_daily")
    }
    assert seg[("yellow", "2025-01-02", "cbd_internal")] == 1
    assert seg[("yellow", "2025-01-09", "cbd_inbound")] == 1
    assert seg[("yellow", "2025-01-10", "cbd_outbound")] == 1
    assert seg[("yellow", "2025-02-03", "manhattan_non_cbd")] == 1
    assert seg[("green", "2025-01-02", "other")] == 1
    assert seg[("hvfhv", "2025-02-03", "cbd_outbound")] == 1
    monthly = one(
        out, "cbd_monthly", "service_type = 'hvfhv' AND pickup_month = 1"
    )
    assert monthly["cbd_segment"] == "cbd_inbound"
    assert monthly["n_trips"] == 2
    assert monthly["cbd_fee_share"] == pytest.approx(0.5)


def test_cbd_launch_uses_calendar_days(built):
    out, _, _ = built
    rows = table(
        out,
        "cbd_launch",
        "service_type = 'hvfhv' AND cbd_segment = 'cbd_inbound'",
    )
    by_period = {r["period"]: r for r in rows}
    assert set(by_period) == {"pre (Jan 2-4)", "post (Jan 9-25)"}
    pre, post = by_period["pre (Jan 2-4)"], by_period["post (Jan 9-25)"]
    assert (pre["weekday_name"], pre["n_days"], pre["trips_per_day"]) == (
        "Sat",
        1,
        1.0,
    )
    assert (post["n_days"], post["trips_per_day"]) == (3, 0.3)
    assert pre["cbd_fee_share"] == 0 and post["cbd_fee_share"] == 1
    yellow = table(out, "cbd_launch", "service_type = 'yellow'")
    assert all(r["pickup_weekday"] in (4, 5, 6) for r in yellow)


def test_zone_stats_join_zone_attributes(built):
    out, _, _ = built
    z1 = one(
        out,
        "zone_stats",
        "service_type = 'yellow' AND direction = 'pickup' "
        "AND LocationID = 1",
    )
    assert z1["n_trips"] == 3
    assert z1["is_cbd"] is True and z1["borough"] == "Manhattan"
    drop1 = one(
        out,
        "zone_stats",
        "service_type = 'hvfhv' AND direction = 'dropoff' "
        "AND LocationID = 1",
    )
    assert drop1["n_trips"] == 2


def test_zone_hourly_and_od(built):
    out, _, _ = built
    row = one(
        out,
        "zone_hourly",
        "service_type = 'hvfhv' AND direction = 'pickup' "
        "AND LocationID = 4 AND pickup_hour = 23",
    )
    assert row["day_type"] == "weekend/holiday" and row["n_trips"] == 2
    od = one(
        out,
        "od_flows",
        "service_type = 'yellow' AND pickup_zone_id = 1 "
        "AND dropoff_zone_id = 2",
    )
    assert od["n_trips"] == 2 and od["avg_fare"] == pytest.approx(11.0)


def test_histograms_cover_their_trips(built):
    out, _, _ = built
    rows = table(out, "histograms", "service_type = 'yellow'")
    by_metric = {}
    for r in rows:
        by_metric[r["metric"]] = by_metric.get(r["metric"], 0) + r["n_trips"]
    assert by_metric == {
        "duration_min": 5,
        "speed_mph": 5,
        "distance_mi": 5,
        "fare_usd": 4,
    }
    bins = table(
        out,
        "histograms",
        "service_type = 'yellow' AND metric = 'duration_min'",
    )
    assert all(r["bin_hi"] - r["bin_lo"] == 1.0 for r in bins)


def test_quantiles_exact(built):
    out, _, _ = built
    q = one(
        out, "quantiles", "service_type = 'yellow' AND metric = 'duration_min'"
    )
    assert q["n"] == 5 and q["p50"] == 15.0
    assert q["min"] == 6.0 and q["max"] == 20.0
    assert q["p01"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p99"]
    tip = one(
        out, "quantiles", "service_type = 'hvfhv' AND metric = 'tip_pct'"
    )
    assert tip["n"] == 3


def test_correlations(built):
    out, _, _ = built
    pairs = len(ba.CORRELATION_FEATURES) * (len(ba.CORRELATION_FEATURES) - 1)
    assert len(table(out, "correlations")) == 3 * pairs // 2
    row = one(
        out,
        "correlations",
        "service_type = 'hvfhv' AND var_x = 'trip_distance' "
        "AND var_y = 'trip_duration_minutes'",
    )
    expected = statistics.correlation([5.0, 6.0, 7.0], [20.0, 24.0, 21.0])
    assert row["corr"] == pytest.approx(expected, abs=1e-4)
    assert row["n_pairs"] == 3
    pax = one(
        out,
        "correlations",
        "service_type = 'hvfhv' AND var_x = 'trip_distance' "
        "AND var_y = 'passenger_count'",
    )
    assert pax["corr"] is None and pax["n_pairs"] == 0


def test_resolve_adds_dependencies():
    names = [a.name for a in ba.resolve(["cbd_launch"])]
    assert names == ["cbd_daily", "cbd_launch"]
    with pytest.raises(ValueError):
        ba.resolve(["nope"])


def test_only_rebuilds_selected_tables(built):
    out, manifest, db = built
    before = json.loads((out / ba.MANIFEST_NAME).read_text())["tables"]
    after = ba.run(db, out, ["quantiles"], memory_limit="512MB")["tables"]
    assert after["volume_daily"] == before["volume_daily"]
    assert after["quantiles"]["built_at"] >= before["quantiles"]["built_at"]


def test_reconciliation_failure_leaves_no_file(built, monkeypatch):
    out, _, db = built
    broken = ba.Aggregate(
        "broken",
        "drops trips",
        lambda ctx: f"SELECT 1 AS n_trips FROM {ctx.trips_view} LIMIT 1",
        1,
    )
    monkeypatch.setattr(ba, "AGGREGATES", ba.AGGREGATES + (broken,))
    monkeypatch.setitem(ba.BY_NAME, "broken", broken)
    with pytest.raises(RuntimeError, match="n_trips sums to 1"):
        ba.run(db, out, ["broken"], memory_limit="512MB")
    assert not (out / "broken.parquet").exists()
    assert not (out / "broken.parquet.tmp").exists()


def test_missing_zones_or_db(tmp_path):
    with pytest.raises(FileNotFoundError, match="zones"):
        ba.run(tmp_path / "x.duckdb", tmp_path / "agg")
    write_zones(tmp_path / "agg")
    with pytest.raises(FileNotFoundError, match="validate"):
        ba.run(tmp_path / "x.duckdb", tmp_path / "agg")


def test_list(capsys):
    assert ba.main(["--list"]) == 0
    assert "cbd_launch" in capsys.readouterr().out


@pytest.mark.parametrize("agg", ba.AGGREGATES, ids=lambda a: a.name)
def test_each_table_scans_trips_at_most_twice(agg, tmp_path):
    """Each scan opens every monthly file; macOS allows 256 open files."""
    sql = agg.query(ba.Context(out_dir=tmp_path))
    assert sql.count("FROM trips t") <= 2


def test_raise_open_file_limit_never_lowers():
    resource = pytest.importorskip("resource")
    before = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    after = ba.raise_open_file_limit(64)
    assert after == before or before == resource.RLIM_INFINITY
    raised = ba.raise_open_file_limit(before + 1)
    assert raised >= before


def test_payment_labels_for_missing_payment_type(tmp_path):
    rows = [
        trip("green", T(2025, 3, 3, 9), 4, 4, 2.0, 10, 9.0, 0.0, 11.0, 0.0),
        trip("hvfhv", T(2025, 3, 3, 9), 4, 4, 2.0, 10, 9.0, 0.0, 11.0, 0.0),
    ]
    rows[0]["payment_type"] = None
    with duckdb.connect() as con:
        con.sql(
            "CREATE TABLE trips ("
            + ", ".join(f"{n} {d}" for n, d in CANONICAL_SCHEMA)
            + ", year INTEGER, month INTEGER)"
        )
        con.executemany(
            f"INSERT INTO trips VALUES ({', '.join('?' for _ in COLUMNS)}, "
            "2025, 3)",
            [[row[c] for c in COLUMNS] for row in rows],
        )
        sql = ba.q_fare_tip_payment(ba.Context(out_dir=tmp_path))
        labels = dict(
            con.sql(
                f"SELECT service_type, payment_label FROM ({sql})"
            ).fetchall()
        )
    assert labels == {"green": "Not recorded", "hvfhv": "App (HVFHV)"}
