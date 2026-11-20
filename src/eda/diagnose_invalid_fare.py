"""Root-cause diagnostic for Yellow ``invalid_fare`` rejections (Week 3).

validate.py rule 9 rejects a trip when ``fare_amount`` or ``total_amount`` is
NULL or negative. For Yellow this removed 2,851,414 rows (5.9% of Yellow), the
largest single rule in the Data Quality Report. This script characterises those
rows so Chapter 3 can state the cause accurately:

* schema check: the ``trips`` view exposes the 17 canonical columns;
* column coverage: non-null share of payment/congestion columns per service;
* null vs. negative vs. zero state of fare and total;
* breakdown by payment_type (TLC codes 0-6), provider and month;
* the most frequent negative fare values and an amount profile;
* reversal check: whether each negative-fare row mirrors a positive trip with
  identical timestamps and zones (and the exact opposite fare);
* incidence of invalid fares among rows first rejected by earlier rules.

Everything runs as DuckDB aggregates over the Parquet-backed catalog views;
only small result tables reach Python.

Run from the repo root:
    python -m src.eda.diagnose_invalid_fare
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

log = logging.getLogger("diagnose_invalid_fare")

DEFAULT_DB = Path("data/urbanpulse.duckdb")
DEFAULT_OUT_DIR = Path("reports")
REPORT_STEM = "invalid_fare_diagnostic"

SERVICE = "yellow"
RULE = "invalid_fare"

TRIPS_VIEW = "trips"
REJECTED_VIEW = "trips_rejected"
HARMONIZED_VIEW = "trips_harmonized"

CANONICAL_COLUMNS: tuple[str, ...] = (
    "service_type",
    "provider_id",
    "pickup_datetime",
    "dropoff_datetime",
    "pickup_zone_id",
    "dropoff_zone_id",
    "passenger_count",
    "payment_type",
    "trip_distance",
    "trip_duration_minutes",
    "fare_amount",
    "tip_amount",
    "tolls_amount",
    "congestion_surcharge",
    "cbd_congestion_fee",
    "airport_fee",
    "total_amount",
)

COVERAGE_COLUMNS: tuple[str, ...] = (
    "passenger_count",
    "payment_type",
    "tip_amount",
    "tolls_amount",
    "congestion_surcharge",
    "cbd_congestion_fee",
    "airport_fee",
)

# TLC Yellow/Green data dictionary (2025 edition).
PAYMENT_TYPE_LABELS: dict[int, str] = {
    0: "Flex Fare trip",
    1: "Credit card",
    2: "Cash",
    3: "No charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided trip",
}

# MTA state tax ($0.50) + improvement surcharge ($1.00) on metered
# Yellow trips; neither is in the canonical schema.
FIXED_YELLOW_SURCHARGES = 1.50

MIRROR_KEYS: tuple[str, ...] = (
    "pickup_datetime",
    "dropoff_datetime",
    "pickup_zone_id",
    "dropoff_zone_id",
)


class SchemaError(RuntimeError):
    """Raised when a catalog view does not expose the canonical columns."""


# --------------------------------------------------------------------------
# SQL helpers
# --------------------------------------------------------------------------
def amount_state_sql(column: str) -> str:
    """CASE expression: money column -> null/negative/zero/positive."""
    return (
        f"CASE WHEN {column} IS NULL THEN 'null' "
        f"WHEN {column} < 0 THEN 'negative' "
        f"WHEN {column} = 0 THEN 'zero' "
        "ELSE 'positive' END"
    )


def payment_label_sql(column: str = "payment_type") -> str:
    """CASE expression mapping TLC payment codes to readable labels."""
    whens = " ".join(
        f"WHEN {code} THEN '{label}'"
        for code, label in PAYMENT_TYPE_LABELS.items()
    )
    return (
        f"CASE WHEN {column} IS NULL THEN 'NULL' "
        f"ELSE CASE {column} {whens} "
        f"ELSE 'Other (' || {column} || ')' END END"
    )


def invalid_rows_sql() -> str:
    """FROM/WHERE clause for Yellow rows first rejected by invalid_fare."""
    return (
        f"FROM {REJECTED_VIEW} "
        f"WHERE service_type = '{SERVICE}' AND rejection_rule = '{RULE}'"
    )


def fare_invalid_predicate() -> str:
    """Predicate matching validate.py rule 9 (fare or total null/negative)."""
    return (
        "(fare_amount IS NULL OR fare_amount < 0 "
        "OR total_amount IS NULL OR total_amount < 0)"
    )


# --------------------------------------------------------------------------
# Query execution
# --------------------------------------------------------------------------
def run_table(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    """Run a query and return {'columns': [...], 'rows': [[...], ...]}."""
    rel = con.sql(sql)
    columns = list(rel.columns)
    rows = [list(r) for r in rel.fetchall()]
    return {"columns": columns, "rows": rows}


def scalar(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    """Run a single-value query."""
    return con.sql(sql).fetchall()[0][0]


def connect(
    db_path: Path,
    memory_limit: str | None = None,
    threads: int | None = None,
    temp_dir: Path | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open the catalog read-only (temp tables still live in memory/spill)."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} not found; run from the repo root after validate.py"
        )
    con = duckdb.connect(str(db_path), read_only=True)
    if memory_limit:
        con.sql(f"SET memory_limit = '{memory_limit}'")
    if threads:
        con.sql(f"SET threads = {int(threads)}")
    if temp_dir:
        temp_dir.mkdir(parents=True, exist_ok=True)
        con.sql(f"SET temp_directory = '{temp_dir.as_posix()}'")
    con.sql("SET preserve_insertion_order = false")
    return con


# --------------------------------------------------------------------------
# Individual diagnostics
# --------------------------------------------------------------------------
def check_schema(
    con: duckdb.DuckDBPyConnection, view: str = TRIPS_VIEW
) -> dict[str, Any]:
    """Confirm the view exposes the 17 canonical columns, in order."""
    described = con.sql(f"DESCRIBE {view}").fetchall()
    names = [row[0] for row in described]
    types = {row[0]: row[1] for row in described}
    missing = [c for c in CANONICAL_COLUMNS if c not in types]
    if missing:
        raise SchemaError(f"{view} is missing canonical columns: {missing}")
    canonical_in_view = [n for n in names if n in CANONICAL_COLUMNS]
    return {
        "view": view,
        "canonical_columns": [
            {"position": i + 1, "column": c, "type": types[c]}
            for i, c in enumerate(CANONICAL_COLUMNS)
        ],
        "canonical_order_matches": canonical_in_view
        == list(CANONICAL_COLUMNS),
        "extra_columns": [n for n in names if n not in CANONICAL_COLUMNS],
    }


def column_coverage(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Non-null share of payment/congestion columns per service."""
    nonnull = ", ".join(
        f"round(100.0 * count({c}) / count(*), 2) AS pct_nonnull_{c}"
        for c in COVERAGE_COLUMNS
    )
    sql = f"""
        SELECT service_type,
               count(*) AS n_trips,
               {nonnull},
               round(100.0 * count_if(congestion_surcharge > 0) / count(*), 2)
                   AS pct_congestion_surcharge_gt0,
               round(100.0 * count_if(cbd_congestion_fee > 0) / count(*), 2)
                   AS pct_cbd_fee_gt0
        FROM {TRIPS_VIEW}
        GROUP BY service_type
        ORDER BY service_type
    """
    return run_table(con, sql)


def payment_mix(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """payment_type distribution of validated Yellow/Green trips."""
    sql = f"""
        SELECT service_type,
               payment_type,
               {payment_label_sql()} AS payment_label,
               count(*) AS n_trips,
               round(100.0 * count(*)
                     / sum(count(*)) OVER (PARTITION BY service_type), 2)
                   AS pct
        FROM {TRIPS_VIEW}
        WHERE service_type IN ('yellow', 'green')
        GROUP BY service_type, payment_type
        ORDER BY service_type, payment_type NULLS LAST
    """
    return run_table(con, sql)


def headline(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Row counts that put the rule in context."""
    n_invalid = scalar(con, f"SELECT count(*) {invalid_rows_sql()}")
    n_yellow = scalar(
        con,
        f"SELECT count(*) FROM {HARMONIZED_VIEW} "
        f"WHERE service_type = '{SERVICE}'",
    )
    n_rejected = scalar(
        con,
        f"SELECT count(*) FROM {REJECTED_VIEW} "
        f"WHERE service_type = '{SERVICE}'",
    )
    return {
        "n_invalid_fare": n_invalid,
        "n_yellow_harmonized": n_yellow,
        "n_yellow_rejected": n_rejected,
        "pct_of_yellow": (
            round(100.0 * n_invalid / n_yellow, 3) if n_yellow else None
        ),
        "pct_of_yellow_rejected": (
            round(100.0 * n_invalid / n_rejected, 2) if n_rejected else None
        ),
    }


def state_matrix(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Cross-tab of fare_amount state x total_amount state."""
    sql = f"""
        SELECT {amount_state_sql('fare_amount')} AS fare_state,
               {amount_state_sql('total_amount')} AS total_state,
               count(*) AS n_rows,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
        {invalid_rows_sql()}
        GROUP BY ALL
        ORDER BY n_rows DESC
    """
    return run_table(con, sql)


def by_payment_type(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Breakdown by payment_type with null vs. negative counts."""
    sql = f"""
        SELECT payment_type,
               {payment_label_sql()} AS payment_label,
               count(*) AS n_rows,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct,
               count_if(fare_amount IS NULL) AS fare_null,
               count_if(fare_amount < 0) AS fare_negative,
               count_if(total_amount IS NULL) AS total_null,
               count_if(total_amount < 0) AS total_negative,
               round(avg(fare_amount), 2) AS avg_fare,
               round(avg(total_amount), 2) AS avg_total
        {invalid_rows_sql()}
        GROUP BY ALL
        ORDER BY n_rows DESC
    """
    return run_table(con, sql)


def payment_rate(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Share of each payment_type's Yellow rows that hit the rule."""
    sql = f"""
        WITH base AS (
            SELECT payment_type, count(*) AS n_all
            FROM {HARMONIZED_VIEW}
            WHERE service_type = '{SERVICE}'
            GROUP BY ALL
        ),
        bad AS (
            SELECT payment_type, count(*) AS n_invalid
            {invalid_rows_sql()}
            GROUP BY ALL
        )
        SELECT base.payment_type,
               {payment_label_sql('base.payment_type')} AS payment_label,
               base.n_all,
               coalesce(bad.n_invalid, 0) AS n_invalid,
               round(100.0 * coalesce(bad.n_invalid, 0) / base.n_all, 2)
                   AS pct_invalid
        FROM base
        LEFT JOIN bad
          ON base.payment_type IS NOT DISTINCT FROM bad.payment_type
        ORDER BY base.payment_type NULLS LAST
    """
    return run_table(con, sql)


def by_provider(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Breakdown by provider (Yellow VendorID)."""
    sql = f"""
        SELECT provider_id,
               count(*) AS n_rows,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct,
               count_if(fare_amount IS NULL) AS fare_null,
               count_if(fare_amount < 0) AS fare_negative
        {invalid_rows_sql()}
        GROUP BY ALL
        ORDER BY n_rows DESC
    """
    return run_table(con, sql)


def by_month(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Monthly counts and rate relative to all harmonized Yellow rows."""
    sql = f"""
        WITH bad AS (
            SELECT month(pickup_datetime) AS month,
                   count(*) AS n_invalid,
                   count_if(fare_amount IS NULL) AS fare_null,
                   count_if(fare_amount < 0) AS fare_negative
            {invalid_rows_sql()}
            GROUP BY ALL
        ),
        base AS (
            SELECT month(pickup_datetime) AS month, count(*) AS n_yellow
            FROM {HARMONIZED_VIEW}
            WHERE service_type = '{SERVICE}'
              AND pickup_datetime >= TIMESTAMP '2025-01-01'
              AND pickup_datetime < TIMESTAMP '2026-01-01'
            GROUP BY ALL
        )
        SELECT base.month,
               base.n_yellow,
               coalesce(bad.n_invalid, 0) AS n_invalid,
               round(100.0 * coalesce(bad.n_invalid, 0) / base.n_yellow, 2)
                   AS pct_invalid,
               coalesce(bad.fare_null, 0) AS fare_null,
               coalesce(bad.fare_negative, 0) AS fare_negative
        FROM base LEFT JOIN bad USING (month)
        ORDER BY base.month
    """
    return run_table(con, sql)


def amount_profile(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Distance/duration/amount profile of the rejected rows, by fare state."""
    sql = f"""
        SELECT {amount_state_sql('fare_amount')} AS fare_state,
               count(*) AS n_rows,
               round(median(trip_distance), 2) AS median_distance,
               round(100.0 * count_if(trip_distance = 0) / count(*), 2)
                   AS pct_zero_distance,
               round(median(trip_duration_minutes), 2) AS median_duration_min,
               round(quantile_cont(fare_amount, 0.5), 2) AS median_fare,
               round(quantile_cont(total_amount, 0.5), 2) AS median_total,
               round(100.0 * count_if(tip_amount < 0) / count(*), 2)
                   AS pct_tip_negative,
               round(100.0 * count_if(cbd_congestion_fee < 0) / count(*), 2)
                   AS pct_cbd_fee_negative,
               round(100.0 * count_if(congestion_surcharge < 0) / count(*), 2)
                   AS pct_congestion_negative
        {invalid_rows_sql()}
        GROUP BY ALL
        ORDER BY n_rows DESC
    """
    return run_table(con, sql)


def top_negative_fares(
    con: duckdb.DuckDBPyConnection, limit: int = 15
) -> dict[str, Any]:
    """Most frequent negative fare values."""
    sql = f"""
        SELECT fare_amount,
               count(*) AS n_rows,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2)
                   AS pct_of_negative
        {invalid_rows_sql()} AND fare_amount < 0
        GROUP BY ALL
        ORDER BY n_rows DESC, fare_amount
        LIMIT {int(limit)}
    """
    return run_table(con, sql)


def mirror_check(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Do negative-fare rows reverse a positive trip with the same keys?

    A row counts as a *same-trip* match when a positive-fare Yellow row has
    identical pickup/dropoff timestamps and zones, and as an *exact reversal*
    when that row's fare is also the exact opposite. Matches are searched in
    the harmonized layer (all rows) and in the validated ``trips`` view.
    """
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE _neg AS
        SELECT row_number() OVER () AS rid,
               {', '.join(MIRROR_KEYS)},
               fare_amount,
               payment_type
        {invalid_rows_sql()} AND fare_amount < 0
        """)
    on_keys = " AND ".join(f"h.{k} = n.{k}" for k in MIRROR_KEYS)

    def matched(source: str) -> str:
        return f"""
            SELECT n.rid,
                   bool_or(h.fare_amount = -n.fare_amount) AS exact
            FROM _neg n
            JOIN {source} h
              ON h.service_type = '{SERVICE}' AND h.fare_amount > 0
             AND {on_keys}
            GROUP BY n.rid
        """

    sql = f"""
        WITH m_all AS ({matched(HARMONIZED_VIEW)}),
             m_valid AS ({matched(TRIPS_VIEW)})
        SELECT (SELECT count(*) FROM _neg) AS n_negative_fare,
               (SELECT count(*) FROM m_all) AS same_trip_any,
               (SELECT count_if(exact) FROM m_all) AS exact_reversal_any,
               (SELECT count(*) FROM m_valid) AS same_trip_validated,
               (SELECT count_if(exact) FROM m_valid)
                   AS exact_reversal_validated
    """
    row = con.sql(sql).fetchall()[0]
    con.sql(f"""
        CREATE OR REPLACE TEMP TABLE _m_all AS {matched(HARMONIZED_VIEW)}
        """)
    by_payment = run_table(
        con,
        f"""
        SELECT n.payment_type,
               {payment_label_sql('n.payment_type')} AS payment_label,
               count(*) AS n_negative_fare,
               count(m.rid) AS same_trip_any,
               count_if(coalesce(m.exact, false)) AS exact_reversal_any,
               round(100.0 * count_if(coalesce(m.exact, false)) / count(*), 2)
                   AS pct_exact_reversal
        FROM _neg n LEFT JOIN _m_all m USING (rid)
        GROUP BY n.payment_type
        ORDER BY n_negative_fare DESC
        """,
    )
    con.sql("DROP TABLE IF EXISTS _m_all")
    con.sql("DROP TABLE IF EXISTS _neg")
    keys = [
        "n_negative_fare",
        "same_trip_any",
        "exact_reversal_any",
        "same_trip_validated",
        "exact_reversal_validated",
    ]
    out: dict[str, Any] = dict(zip(keys, row))
    n = out["n_negative_fare"] or 0
    for k in keys[1:]:
        out[f"pct_{k}"] = round(100.0 * out[k] / n, 2) if n else None
    out["by_payment"] = by_payment
    return out


def _residual_sql() -> str:
    """total minus the pass-through items (tip, tolls, airport fee)."""
    return (
        "round(total_amount - coalesce(tip_amount, 0) "
        "- coalesce(tolls_amount, 0) - coalesce(airport_fee, 0), 2)"
    )


def _fixed_offset_sql() -> str:
    """fare + congestion items + $1.50 (MTA tax and improvement fee)."""
    return (
        "round(fare_amount + coalesce(congestion_surcharge, 0) "
        f"+ coalesce(cbd_congestion_fee, 0) + {FIXED_YELLOW_SURCHARGES}, 2)"
    )


def flex_fare_components(
    con: duckdb.DuckDBPyConnection, limit: int = 15
) -> dict[str, Any]:
    """Most frequent amount combinations among rejected Flex Fare rows."""
    sql = f"""
        SELECT fare_amount,
               congestion_surcharge,
               cbd_congestion_fee,
               {_residual_sql()} AS total_minus_tip_tolls_airport,
               count(*) AS n_rows,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
        {invalid_rows_sql()} AND payment_type = 0
        GROUP BY fare_amount, congestion_surcharge, cbd_congestion_fee,
                 total_minus_tip_tolls_airport
        ORDER BY n_rows DESC
        LIMIT {int(limit)}
    """
    return run_table(con, sql)


def flex_fare_identity(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compare rejected Flex Fare rows with validated Flex Fare and card trips.

    Two accounting tests per group:
    * total_is_passthrough: total = tip + tolls + airport fee (the record
      carries no fare revenue);
    * fare_offsets_fixed: fare = -(congestion surcharge + CBD fee + $1.50),
      i.e. the fare cancels the fixed surcharges.
    """

    def group(label: str, source: str, where: str) -> str:
        passthrough = f"coalesce(abs({_residual_sql()}) < 0.01, false)"
        offsets = f"coalesce(abs({_fixed_offset_sql()}) < 0.01, false)"
        return f"""
            SELECT '{label}' AS grp,
                   count(*) AS n_rows,
                   round(median(fare_amount), 2) AS median_fare,
                   round(median(total_amount), 2) AS median_total,
                   round(median(tip_amount), 2) AS median_tip,
                   round(median(trip_distance), 2) AS median_distance,
                   round(median(trip_duration_minutes), 1)
                       AS median_duration_min,
                   round(100.0 * count_if({passthrough})
                         / count(*), 2) AS pct_total_is_passthrough,
                   round(100.0 * count_if({offsets})
                         / count(*), 2) AS pct_fare_offsets_fixed,
                   round(100.0 * count_if(congestion_surcharge IS NULL)
                         / count(*), 2) AS pct_congestion_null
            FROM {source}
            WHERE service_type = '{SERVICE}' AND {where}
        """

    sql = " UNION ALL ".join(
        [
            group(
                "rejected Flex Fare (invalid_fare)",
                REJECTED_VIEW,
                f"rejection_rule = '{RULE}' AND payment_type = 0",
            ),
            group("validated Flex Fare", TRIPS_VIEW, "payment_type = 0"),
            group("validated Credit card", TRIPS_VIEW, "payment_type = 1"),
        ]
    )
    return run_table(con, sql)


def provider_payment(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Yellow provider x payment_type, with the invalid_fare count of each."""
    sql = f"""
        WITH base AS (
            SELECT provider_id, payment_type, count(*) AS n_all
            FROM {HARMONIZED_VIEW}
            WHERE service_type = '{SERVICE}'
            GROUP BY provider_id, payment_type
        ),
        bad AS (
            SELECT provider_id, payment_type, count(*) AS n_invalid
            {invalid_rows_sql()}
            GROUP BY provider_id, payment_type
        )
        SELECT base.provider_id,
               base.payment_type,
               {payment_label_sql('base.payment_type')} AS payment_label,
               base.n_all,
               coalesce(bad.n_invalid, 0) AS n_invalid,
               round(100.0 * coalesce(bad.n_invalid, 0) / base.n_all, 2)
                   AS pct_invalid
        FROM base
        LEFT JOIN bad
          ON base.provider_id IS NOT DISTINCT FROM bad.provider_id
         AND base.payment_type IS NOT DISTINCT FROM bad.payment_type
        ORDER BY base.provider_id, base.payment_type NULLS LAST
    """
    return run_table(con, sql)


def incidence_by_rule(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """All invalid-fare Yellow rows, by the rule that removed them first."""
    sql = f"""
        SELECT rejection_rule,
               count(*) AS n_rows,
               round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct
        FROM {REJECTED_VIEW}
        WHERE service_type = '{SERVICE}' AND {fare_invalid_predicate()}
        GROUP BY ALL
        ORDER BY n_rows DESC
    """
    return run_table(con, sql)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run_diagnostic(
    con: duckdb.DuckDBPyConnection,
    skip_coverage: bool = False,
    skip_mirror: bool = False,
) -> dict[str, Any]:
    """Run every diagnostic and return a JSON-serialisable result dict."""
    steps: list[tuple[str, Any]] = [
        ("schema", lambda: check_schema(con)),
        ("headline", lambda: headline(con)),
        ("state_matrix", lambda: state_matrix(con)),
        ("by_payment_type", lambda: by_payment_type(con)),
        ("payment_rate", lambda: payment_rate(con)),
        ("by_provider", lambda: by_provider(con)),
        ("by_month", lambda: by_month(con)),
        ("amount_profile", lambda: amount_profile(con)),
        ("top_negative_fares", lambda: top_negative_fares(con)),
        ("flex_fare_components", lambda: flex_fare_components(con)),
        ("flex_fare_identity", lambda: flex_fare_identity(con)),
        ("provider_payment", lambda: provider_payment(con)),
        ("incidence_by_rule", lambda: incidence_by_rule(con)),
    ]
    if not skip_coverage:
        steps.insert(1, ("column_coverage", lambda: column_coverage(con)))
        steps.insert(2, ("payment_mix", lambda: payment_mix(con)))
    if not skip_mirror:
        steps.append(("mirror_check", lambda: mirror_check(con)))

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "service": SERVICE,
        "rule": RULE,
        "timings_s": {},
    }
    for name, fn in steps:
        t0 = time.perf_counter()
        results[name] = fn()
        results["timings_s"][name] = round(time.perf_counter() - t0, 2)
        log.info("%-20s %6.1f s", name, results["timings_s"][name])
    results["summary"] = summarize(results)
    return results


def _rows_as_dicts(table: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(zip(table["columns"], row)) for row in table["rows"]]


def summarize(results: dict[str, Any]) -> list[str]:
    """Data-driven summary sentences for the report handoff."""
    lines: list[str] = []
    head = results["headline"]
    lines.append(
        f"{head['n_invalid_fare']:,} Yellow rows were first rejected by "
        f"invalid_fare ({head['pct_of_yellow']}% of Yellow, "
        f"{head['pct_of_yellow_rejected']}% of Yellow rejections)."
    )

    states = _rows_as_dicts(results["state_matrix"])
    n = sum(r["n_rows"] for r in states) or 1
    fare_null = sum(r["n_rows"] for r in states if r["fare_state"] == "null")
    fare_neg = sum(
        r["n_rows"] for r in states if r["fare_state"] == "negative"
    )
    other = n - fare_null - fare_neg
    lines.append(
        f"Fare state: {fare_neg:,} negative ({100 * fare_neg / n:.2f}%), "
        f"{fare_null:,} null ({100 * fare_null / n:.2f}%), "
        f"{other:,} with a valid fare but a null/negative total "
        f"({100 * other / n:.2f}%)."
    )

    pay = _rows_as_dicts(results["by_payment_type"])
    if pay:
        top = ", ".join(f"{r['payment_label']} {r['pct']}%" for r in pay[:3])
        lines.append(f"Largest payment_type groups: {top}.")

    flex = {r["grp"]: r for r in _rows_as_dicts(results["flex_fare_identity"])}
    rej = flex.get("rejected Flex Fare (invalid_fare)")
    if rej and rej["n_rows"]:
        lines.append(
            f"Rejected Flex Fare rows ({rej['n_rows']:,}): median fare "
            f"{rej['median_fare']}, median total {rej['median_total']}; "
            f"{rej['pct_total_is_passthrough']}% have total = tip + tolls "
            f"+ airport fee and {rej['pct_fare_offsets_fixed']}% have "
            "fare = -(congestion surcharge + CBD fee + $1.50)."
        )

    mirror = results.get("mirror_check")
    if mirror and mirror["n_negative_fare"]:
        lines.append(
            f"Of {mirror['n_negative_fare']:,} negative-fare rows, "
            f"{mirror['pct_same_trip_any']}% share timestamps and zones "
            "with a positive-fare Yellow row and "
            f"{mirror['pct_exact_reversal_any']}% "
            "carry its exact opposite fare (reversal records); "
            f"{mirror['pct_exact_reversal_validated']}% mirror a trip that is "
            "in the validated layer."
        )

    inc = _rows_as_dicts(results["incidence_by_rule"])
    total_inc = sum(r["n_rows"] for r in inc)
    if total_inc:
        earlier = total_inc - head["n_invalid_fare"]
        lines.append(
            f"{total_inc:,} Yellow rows have an invalid fare in total: "
            f"{head['n_invalid_fare']:,} reached rule 9 and {earlier:,} "
            "were removed first by an earlier rule."
        )
    return lines


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def markdown_table(table: dict[str, Any]) -> str:
    """Render a {'columns','rows'} table as GitHub markdown."""
    cols = table["columns"]
    out = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for row in table["rows"]:
        out.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(out)


def render_markdown(results: dict[str, Any]) -> str:
    """Full markdown report."""
    parts = [
        "# Yellow invalid_fare diagnostic",
        "",
        f"Generated {results['generated_at']} by "
        "`python -m src.eda.diagnose_invalid_fare`.",
        "",
        "Rule 9 (invalid_fare): fare_amount or total_amount NULL or negative.",
        "",
        "## Summary",
        "",
        *[f"- {line}" for line in results["summary"]],
        "",
    ]

    schema = results["schema"]
    parts += [
        f"## Schema check: `{schema['view']}` view",
        "",
        f"Canonical order matches: {schema['canonical_order_matches']}. "
        f"Extra columns: {', '.join(schema['extra_columns']) or 'none'}.",
        "",
        markdown_table(
            {
                "columns": ["position", "column", "type"],
                "rows": [
                    [c["position"], c["column"], c["type"]]
                    for c in schema["canonical_columns"]
                ],
            }
        ),
        "",
    ]

    sections = [
        ("column_coverage", "Column coverage in validated trips (% non-null)"),
        ("payment_mix", "payment_type mix of validated Yellow/Green trips"),
        ("state_matrix", "Fare state x total state"),
        ("by_payment_type", "Breakdown by payment_type"),
        (
            "payment_rate",
            "Rejection rate within each payment_type (all Yellow)",
        ),
        ("by_provider", "Breakdown by provider_id (VendorID)"),
        ("by_month", "Breakdown by pickup month"),
        ("amount_profile", "Trip profile by fare state"),
        ("top_negative_fares", "Most frequent negative fare values"),
        (
            "flex_fare_components",
            "Rejected Flex Fare rows: most frequent amount combinations",
        ),
        (
            "flex_fare_identity",
            "Flex Fare accounting tests (rejected vs. validated)",
        ),
        ("provider_payment", "Yellow provider x payment_type (all rows)"),
        (
            "incidence_by_rule",
            "All invalid-fare Yellow rows by first failing rule",
        ),
    ]
    for key, title in sections:
        if key in results:
            parts += [f"## {title}", "", markdown_table(results[key]), ""]

    if "mirror_check" in results:
        m = results["mirror_check"]
        parts += [
            "## Reversal (mirror) check",
            "",
            "Keys: " + ", ".join(MIRROR_KEYS) + "; counterpart fare > 0.",
            "",
            markdown_table(
                {
                    "columns": ["metric", "rows", "pct of negative-fare rows"],
                    "rows": [
                        [k, m[k], m.get(f"pct_{k}")]
                        for k in (
                            "n_negative_fare",
                            "same_trip_any",
                            "exact_reversal_any",
                            "same_trip_validated",
                            "exact_reversal_validated",
                        )
                    ],
                }
            ),
            "",
            "### Exact reversals by payment_type",
            "",
            markdown_table(m["by_payment"]),
            "",
        ]

    parts += [
        "## Timings (s)",
        "",
        ", ".join(f"{k} {v}" for k, v in results["timings_s"].items()),
        "",
    ]
    return "\n".join(parts)


def write_outputs(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write the markdown and JSON reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{REPORT_STEM}.md"
    json_path = out_dir / f"{REPORT_STEM}.json"
    md_path.write_text(render_markdown(results), encoding="utf-8")
    json_path.write_text(
        json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return md_path, json_path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--memory-limit", default=None, help="e.g. 6GB")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--temp-dir", type=Path, default=None)
    p.add_argument(
        "--skip-coverage",
        action="store_true",
        help="skip the full-table column coverage and payment mix scans",
    )
    p.add_argument(
        "--skip-mirror",
        action="store_true",
        help="skip the reversal join against harmonized and validated rows",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args(argv)
    con = connect(args.db, args.memory_limit, args.threads, args.temp_dir)
    try:
        results = run_diagnostic(
            con, skip_coverage=args.skip_coverage, skip_mirror=args.skip_mirror
        )
    finally:
        con.close()
    md_path, json_path = write_outputs(results, args.out_dir)
    print(render_markdown(results))
    log.info("wrote %s and %s", md_path, json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
