"""Precompute compact EDA / app tables from the validated trips (Week 3).

Every table is one DuckDB query over the ``trips`` catalog view (291M rows,
Parquet, out of core) written to ``data/aggregates/<name>.parquet``. Only
small result tables ever exist outside DuckDB, so the EDA notebook and the
Streamlit app read these files in seconds.

Conventions shared by all tables:

* Additive measures (``n_*`` counts and ``sum_*`` totals) are stored next to
  derived means, so any table can be re-aggregated exactly (e.g. daily ->
  monthly) by summing measures and recomputing the means.
* Flex Fare offset records carry NULL fare/total (validate.py), so fare and
  total means use their own counts (``n_fare``, ``n_total``) and skip them.
* Tips are only recorded for card payments on Yellow/Green and for all HVFHV
  trips; tip measures use that "tip base" only.
* Speed: ``avg_speed_mph`` is the mean of per-trip speeds;
  ``agg_speed_mph`` is total miles / total hours (distance weighted).
* CBD zones come from ``data/aggregates/zones.parquet`` (src/eda/zones.py).

Tables that partition every trip are reconciled against ``count(*)`` of the
trips view; the build fails if a table loses or duplicates trips.

Run from the repo root:
    python -m src.eda.build_aggregates
    python -m src.eda.build_aggregates --only cbd_daily cbd_launch
    python -m src.eda.build_aggregates --list
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import duckdb

from src.eda.diagnose_invalid_fare import PAYMENT_TYPE_LABELS
from src.processing.clean import DEFAULT_DB_PATH, REPO_ROOT, sql_literal

log = logging.getLogger("urbanpulse.aggregates")

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "aggregates"
ZONES_FILE = "zones.parquet"
MANIFEST_NAME = "_manifest.json"
SIZE_BUDGET_MB = 50.0

CBD_FEE_START = date(2025, 1, 5)
# Thu-Sat before the fee (Jan 1, a Wednesday holiday, is left out) and the
# same weekdays in the three following weeks.
LAUNCH_PRE = (date(2025, 1, 2), date(2025, 1, 4))
LAUNCH_POST = (date(2025, 1, 9), date(2025, 1, 25))
LAUNCH_WEEKDAYS = (4, 5, 6)

# US federal holidays observed in 2025.
HOLIDAYS_2025: dict[date, str] = {
    date(2025, 1, 1): "New Year's Day",
    date(2025, 1, 20): "Martin Luther King Jr. Day",
    date(2025, 2, 17): "Presidents' Day",
    date(2025, 5, 26): "Memorial Day",
    date(2025, 6, 19): "Juneteenth",
    date(2025, 7, 4): "Independence Day",
    date(2025, 9, 1): "Labor Day",
    date(2025, 10, 13): "Columbus Day",
    date(2025, 11, 11): "Veterans Day",
    date(2025, 11, 27): "Thanksgiving",
    date(2025, 12, 25): "Christmas Day",
}

WEEKDAY_NAMES = {
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
    7: "Sun",
}

QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

# (metric, expression on base, bin width, overflow edge)
HISTOGRAMS = (
    ("duration_min", "trip_duration_minutes", 1.0, 120.0),
    ("speed_mph", "speed_mph", 1.0, 60.0),
    ("distance_mi", "trip_distance", 0.25, 30.0),
    ("fare_usd", "fare_amount", 1.0, 150.0),
)

QUANTILE_METRICS = (
    ("duration_min", "trip_duration_minutes"),
    ("distance_mi", "trip_distance"),
    ("speed_mph", "speed_mph"),
    ("fare_usd", "fare_amount"),
    ("total_usd", "total_amount"),
    ("tip_pct", "tip_pct"),
)

CORRELATION_FEATURES = (
    "trip_distance",
    "trip_duration_minutes",
    "speed_mph",
    "fare_amount",
    "tip_amount",
    "tolls_amount",
    "congestion_surcharge",
    "cbd_congestion_fee",
    "airport_fee",
    "total_amount",
    "passenger_count",
    "pickup_hour",
)


def _true(predicate: str) -> str:
    """count_if-safe predicate: NULL counts as false (DuckDB 2.0)."""
    return f"coalesce({predicate}, false)"


# Additive measures: name -> SQL aggregate over the base relation.
MEASURES: dict[str, str] = {
    "n_trips": "count(*)",
    "sum_distance_mi": "sum(trip_distance)",
    "sum_duration_min": "sum(trip_duration_minutes)",
    "sum_speed_mph": "sum(speed_mph)",
    "n_fare": "count(fare_amount)",
    "sum_fare": "sum(fare_amount)",
    "sum_distance_fare_mi": (
        "sum(trip_distance) FILTER (WHERE fare_amount IS NOT NULL)"
    ),
    "n_total": "count(total_amount)",
    "sum_total": "sum(total_amount)",
    "sum_tolls": "sum(tolls_amount)",
    "n_tip_base": f"count_if({_true('tip_base')})",
    "sum_tip_base": "sum(tip_amount) FILTER (WHERE tip_base)",
    "sum_fare_tip_base": (
        "sum(fare_amount) FILTER (WHERE tip_base AND fare_amount IS NOT NULL)"
    ),
    "n_tipped": f"count_if({_true('tip_base AND tip_amount > 0')})",
    "n_cbd_fee": f"count_if({_true('cbd_congestion_fee > 0')})",
    "sum_cbd_fee": "sum(cbd_congestion_fee)",
    "n_congestion": f"count_if({_true('congestion_surcharge > 0')})",
    "sum_congestion": "sum(congestion_surcharge)",
    "n_airport_fee": f"count_if({_true('airport_fee > 0')})",
}

LIGHT_MEASURES = (
    "n_trips",
    "sum_distance_mi",
    "sum_duration_min",
    "sum_speed_mph",
)
OD_MEASURES = LIGHT_MEASURES + ("n_fare", "sum_fare", "n_cbd_fee")

# Derived means: name -> (expression, measures it needs).
DERIVED: dict[str, tuple[str, tuple[str, ...]]] = {
    "avg_distance_mi": (
        "sum_distance_mi / nullif(n_trips, 0)",
        ("sum_distance_mi", "n_trips"),
    ),
    "avg_duration_min": (
        "sum_duration_min / nullif(n_trips, 0)",
        ("sum_duration_min", "n_trips"),
    ),
    "avg_speed_mph": (
        "sum_speed_mph / nullif(n_trips, 0)",
        ("sum_speed_mph", "n_trips"),
    ),
    "agg_speed_mph": (
        "sum_distance_mi / nullif(sum_duration_min / 60.0, 0)",
        ("sum_distance_mi", "sum_duration_min"),
    ),
    "avg_fare": ("sum_fare / nullif(n_fare, 0)", ("sum_fare", "n_fare")),
    "fare_per_mile": (
        "sum_fare / nullif(sum_distance_fare_mi, 0)",
        ("sum_fare", "sum_distance_fare_mi"),
    ),
    "avg_total": ("sum_total / nullif(n_total, 0)", ("sum_total", "n_total")),
    "avg_tip": (
        "sum_tip_base / nullif(n_tip_base, 0)",
        ("sum_tip_base", "n_tip_base"),
    ),
    "tip_pct": (
        "100.0 * sum_tip_base / nullif(sum_fare_tip_base, 0)",
        ("sum_tip_base", "sum_fare_tip_base"),
    ),
    "share_tipped": (
        "n_tipped / nullif(n_tip_base, 0)",
        ("n_tipped", "n_tip_base"),
    ),
    "cbd_fee_share": (
        "n_cbd_fee / nullif(n_trips, 0)",
        ("n_cbd_fee", "n_trips"),
    ),
    "congestion_share": (
        "n_congestion / nullif(n_trips, 0)",
        ("n_congestion", "n_trips"),
    ),
}


def measures_sql(names: tuple[str, ...] | list[str] | None = None) -> str:
    names = list(names) if names else list(MEASURES)
    return ",\n       ".join(f"{MEASURES[n]} AS {n}" for n in names)


def derived_sql(names: tuple[str, ...] | list[str] | None = None) -> str:
    """Derived means whose inputs are all among ``names``."""
    have = set(names) if names else set(MEASURES)
    cols = [
        f"round({expr}, 4) AS {name}"
        for name, (expr, needs) in DERIVED.items()
        if set(needs) <= have
    ]
    return ", ".join(cols)


def grouped(
    keys: list[str],
    source: str,
    measures: tuple[str, ...] | None = None,
    order: bool = True,
) -> str:
    """GROUP BY ``keys`` with measures, then append the derived means."""
    key_list = ", ".join(keys)
    inner = (
        f"SELECT {key_list},\n       {measures_sql(measures)}\n"
        f"FROM {source}\nGROUP BY {key_list}"
    )
    derived = derived_sql(measures)
    order_by = f"\nORDER BY {key_list}" if order else ""
    return f"SELECT *, {derived} FROM ({inner}){order_by}"


# --------------------------------------------------------------------------
# Build context and base relations
# --------------------------------------------------------------------------
@dataclass
class Context:
    out_dir: Path
    trips_view: str = "trips"
    exact_quantiles: bool = False
    zones_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.zones_path = self.out_dir / ZONES_FILE

    @property
    def zones(self) -> str:
        return f"read_parquet({sql_literal(self.zones_path)})"

    def output(self, name: str) -> str:
        return f"read_parquet({sql_literal(self.out_dir / f'{name}.parquet')})"


def base_sql(ctx: Context) -> str:
    """Validated trips plus the derived columns every table uses."""
    holidays = ", ".join(f"DATE '{d}'" for d in HOLIDAYS_2025)
    return f"""(
        SELECT t.* EXCLUDE (year, month),
               CAST(t.pickup_datetime AS DATE) AS pickup_date,
               month(t.pickup_datetime) AS pickup_month,
               hour(t.pickup_datetime) AS pickup_hour,
               isodow(t.pickup_datetime) AS pickup_weekday,
               CASE WHEN isodow(t.pickup_datetime) >= 6
                         OR CAST(t.pickup_datetime AS DATE)
                            IN ({holidays})
                    THEN 'weekend/holiday' ELSE 'weekday' END AS day_type,
               t.trip_distance / (t.trip_duration_minutes / 60.0)
                   AS speed_mph,
               (t.service_type = 'hvfhv' OR t.payment_type = 1) AS tip_base,
               CASE WHEN (t.service_type = 'hvfhv' OR t.payment_type = 1)
                         AND t.fare_amount > 0
                    THEN 100.0 * t.tip_amount / t.fare_amount END AS tip_pct
        FROM {ctx.trips_view} t
    )"""


def base_with_zones_sql(ctx: Context) -> str:
    """Base plus pickup/dropoff borough, CBD flags and the CBD segment."""
    return f"""(
        SELECT b.*,
               pz.borough AS pickup_borough,
               dz.borough AS dropoff_borough,
               coalesce(pz.is_cbd, false) AS pickup_cbd,
               coalesce(dz.is_cbd, false) AS dropoff_cbd,
               CASE
                 WHEN pz.is_cbd AND dz.is_cbd THEN 'cbd_internal'
                 WHEN dz.is_cbd THEN 'cbd_inbound'
                 WHEN pz.is_cbd THEN 'cbd_outbound'
                 WHEN pz.borough = 'Manhattan'
                      AND dz.borough = 'Manhattan' THEN 'manhattan_non_cbd'
                 ELSE 'other'
               END AS cbd_segment
        FROM {base_sql(ctx)} b
        LEFT JOIN {ctx.zones} pz ON pz.LocationID = b.pickup_zone_id
        LEFT JOIN {ctx.zones} dz ON dz.LocationID = b.dropoff_zone_id
    )"""


# --------------------------------------------------------------------------
# Table definitions
# --------------------------------------------------------------------------
def q_volume_hourly(ctx: Context) -> str:
    return grouped(
        ["service_type", "pickup_month", "pickup_weekday", "pickup_hour"],
        base_sql(ctx),
    )


def q_volume_daily(ctx: Context) -> str:
    holidays = " ".join(
        f"WHEN DATE '{d}' THEN '{name.replace(chr(39), chr(39) * 2)}'"
        for d, name in HOLIDAYS_2025.items()
    )
    inner = grouped(
        ["service_type", "pickup_date", "pickup_weekday"],
        base_sql(ctx),
        order=False,
    )
    return f"""
        SELECT *,
               CASE pickup_date {holidays} END AS holiday,
               CASE WHEN pickup_date < DATE '{CBD_FEE_START}'
                    THEN 'pre_fee' ELSE 'post_fee' END AS fee_period
        FROM ({inner})
        ORDER BY service_type, pickup_date
    """


def _direction_union(
    ctx: Context,
    extra: list[str],
    measures: tuple[str, ...] | None,
) -> str:
    """Pickup and dropoff groupings stacked, zone column named LocationID."""
    base = base_sql(ctx)
    parts = []
    for d in ("pickup", "dropoff"):
        keys = ["service_type", f"{d}_zone_id"] + extra
        inner = grouped(keys, base, measures, order=False)
        parts.append(
            f"SELECT '{d}' AS direction, * RENAME ({d}_zone_id AS LocationID)"
            f" FROM ({inner})"
        )
    return "\nUNION ALL\n".join(f"({p})" for p in parts)


def q_zone_stats(ctx: Context) -> str:
    return f"""
        SELECT u.*, z.borough, z.zone, z.service_zone, z.is_cbd
        FROM ({_direction_union(ctx, [], None)}) u
        LEFT JOIN {ctx.zones} z USING (LocationID)
        ORDER BY service_type, direction, LocationID
    """


def q_zone_hourly(ctx: Context) -> str:
    return f"""
        SELECT * FROM (
            {_direction_union(ctx, ['day_type', 'pickup_hour'],
                              LIGHT_MEASURES)}
        )
        ORDER BY service_type, direction, LocationID, day_type, pickup_hour
    """


def q_od_flows(ctx: Context) -> str:
    return grouped(
        ["service_type", "pickup_zone_id", "dropoff_zone_id"],
        base_sql(ctx),
        OD_MEASURES,
    )


def q_histograms(ctx: Context) -> str:
    """One scan: each trip is unnested into one (metric, value) per metric."""
    items = ", ".join(
        f"{{'metric': '{metric}', 'x': CAST({expr} AS DOUBLE), "
        f"'width': CAST({width} AS DOUBLE), 'edge': CAST({edge} AS DOUBLE)}}"
        for metric, expr, width, edge in HISTOGRAMS
    )
    return f"""
        WITH v AS (
            SELECT service_type, unnest([{items}], recursive := true)
            FROM {base_sql(ctx)}
        )
        SELECT service_type, metric,
               CASE WHEN x >= edge THEN edge
                    ELSE floor(x / width) * width END AS bin_lo,
               CASE WHEN x >= edge THEN NULL
                    ELSE floor(x / width) * width + width END AS bin_hi,
               count(*) AS n_trips
        FROM v
        WHERE x IS NOT NULL
        GROUP BY service_type, metric, bin_lo, bin_hi
        ORDER BY service_type, metric, bin_lo
    """


def q_quantiles(ctx: Context) -> str:
    """One scan computing every metric's summary, then one row per metric."""
    func = "quantile_cont" if ctx.exact_quantiles else "approx_quantile"
    qs = "[" + ", ".join(str(q) for q in QUANTILES) + "]"
    names = [f"p{round(q * 100):02d}" for q in QUANTILES]
    aggs = ",\n                   ".join(
        f"count({expr}) AS n{i}, avg({expr}) AS mean{i}, "
        f"min({expr}) AS lo{i}, {func}({expr}, {qs}) AS q{i}, "
        f"max({expr}) AS hi{i}"
        for i, (_, expr) in enumerate(QUANTILE_METRICS)
    )
    items = ", ".join(
        f"{{'metric': '{metric}', 'n': n{i}, 'mean': mean{i}, "
        f"'lo': lo{i}, 'q': q{i}, 'hi': hi{i}}}"
        for i, (metric, _) in enumerate(QUANTILE_METRICS)
    )
    cols = ", ".join(f"s.q[{i + 1}] AS {n}" for i, n in enumerate(names))
    return f"""
        WITH wide AS (
            SELECT service_type,
                   {aggs}
            FROM {base_sql(ctx)}
            GROUP BY service_type
        )
        SELECT service_type, s.metric AS metric, s.n AS n,
               round(s.mean, 4) AS mean, s.lo AS min, {cols},
               s.hi AS max, '{func}' AS method
        FROM (SELECT service_type, unnest([{items}]) AS s FROM wide)
        ORDER BY service_type, metric
    """


def q_fare_tip_payment(ctx: Context) -> str:
    labels = " ".join(
        f"WHEN {code} THEN '{label}'"
        for code, label in PAYMENT_TYPE_LABELS.items()
    )
    inner = grouped(
        ["service_type", "payment_type"], base_sql(ctx), order=False
    )
    return f"""
        SELECT *,
               CASE WHEN payment_type IS NOT NULL
                    THEN CASE payment_type {labels} ELSE 'Other' END
                    WHEN service_type = 'hvfhv' THEN 'App (HVFHV)'
                    ELSE 'Not recorded' END AS payment_label
        FROM ({inner})
        ORDER BY service_type, payment_type NULLS LAST
    """


def q_fare_tip_hourly(ctx: Context) -> str:
    return grouped(["service_type", "day_type", "pickup_hour"], base_sql(ctx))


def q_fare_tip_borough(ctx: Context) -> str:
    return grouped(
        ["service_type", "pickup_borough"], base_with_zones_sql(ctx)
    )


def q_cbd_daily(ctx: Context) -> str:
    inner = grouped(
        ["service_type", "pickup_date", "pickup_weekday", "cbd_segment"],
        base_with_zones_sql(ctx),
        order=False,
    )
    return f"""
        SELECT *,
               CASE WHEN pickup_date < DATE '{CBD_FEE_START}'
                    THEN 'pre_fee' ELSE 'post_fee' END AS fee_period
        FROM ({inner})
        ORDER BY service_type, pickup_date, cbd_segment
    """


def _regroup(source: str, keys: list[str], extra_where: str = "") -> str:
    """Re-aggregate a stored table by summing its additive measures."""
    key_list = ", ".join(keys)
    sums = ",\n       ".join(f"sum({m}) AS {m}" for m in MEASURES)
    where = f"WHERE {extra_where}" if extra_where else ""
    inner = (
        f"SELECT {key_list},\n       {sums}\nFROM {source}\n{where}\n"
        f"GROUP BY {key_list}"
    )
    return f"SELECT *, {derived_sql()} FROM ({inner})"


def q_cbd_monthly(ctx: Context) -> str:
    source = (
        f"(SELECT *, month(pickup_date) AS pickup_month "
        f"FROM {ctx.output('cbd_daily')})"
    )
    inner = _regroup(source, ["service_type", "pickup_month", "cbd_segment"])
    return f"""
        SELECT * FROM ({inner})
        ORDER BY service_type, pickup_month, cbd_segment
    """


def q_cbd_launch(ctx: Context) -> str:
    """Thu-Sat before vs. after the fee; per-day means use calendar days."""
    (pre_a, pre_b), (post_a, post_b) = LAUNCH_PRE, LAUNCH_POST
    weekdays = ", ".join(str(d) for d in LAUNCH_WEEKDAYS)
    names = " ".join(f"WHEN {k} THEN '{v}'" for k, v in WEEKDAY_NAMES.items())
    pre_label = f"pre ({pre_a:%b} {pre_a.day}-{pre_b.day})"
    post_label = f"post ({post_a:%b} {post_a.day}-{post_b.day})"
    sums = ", ".join(f"sum(d.{m}) AS {m}" for m in MEASURES)
    return f"""
        WITH cal AS (
            SELECT CAST(g.d AS DATE) AS pickup_date,
                   isodow(g.d) AS pickup_weekday,
                   CASE WHEN CAST(g.d AS DATE) <= DATE '{pre_b}'
                        THEN '{pre_label}' ELSE '{post_label}' END AS period
            FROM generate_series(TIMESTAMP '{pre_a}', TIMESTAMP '{post_b}',
                                 INTERVAL 1 DAY) AS g(d)
            WHERE isodow(g.d) IN ({weekdays})
              AND (CAST(g.d AS DATE) <= DATE '{pre_b}'
                   OR CAST(g.d AS DATE) >= DATE '{post_a}')
        ),
        days AS (
            SELECT pickup_weekday, period, count(*) AS n_days
            FROM cal GROUP BY pickup_weekday, period
        ),
        agg AS (
            SELECT d.service_type, d.cbd_segment, c.pickup_weekday, c.period,
                   {sums}
            FROM {ctx.output('cbd_daily')} d
            JOIN cal c USING (pickup_date)
            GROUP BY d.service_type, d.cbd_segment, c.pickup_weekday,
                     c.period
        )
        SELECT agg.*, days.n_days,
               round(agg.n_trips / days.n_days, 1) AS trips_per_day,
               {derived_sql()},
               CASE agg.pickup_weekday {names} END AS weekday_name
        FROM agg JOIN days USING (pickup_weekday, period)
        ORDER BY service_type, cbd_segment, pickup_weekday, period DESC
    """


def q_correlations(ctx: Context) -> str:
    feats = CORRELATION_FEATURES
    pairs = list(itertools.combinations(feats, 2))
    aggs = ",\n       ".join(
        f"corr({a}, {b}) AS c{i}, regr_count({a}, {b}) AS n{i}"
        for i, (a, b) in enumerate(pairs)
    )
    structs = ", ".join(
        f"{{'var_x': '{a}', 'var_y': '{b}', 'corr': c{i}, 'n_pairs': n{i}}}"
        for i, (a, b) in enumerate(pairs)
    )
    return f"""
        WITH wide AS (
            SELECT service_type,
                   {aggs}
            FROM {base_sql(ctx)}
            GROUP BY service_type
        )
        SELECT service_type, var_x, var_y, round(corr, 4) AS corr, n_pairs
        FROM (
            SELECT service_type, unnest([{structs}], recursive := true)
            FROM wide
        )
        ORDER BY service_type, var_x, var_y
    """


@dataclass(frozen=True)
class Aggregate:
    name: str
    description: str
    query: Callable[[Context], str]
    trip_multiplier: int = 0
    depends_on: tuple[str, ...] = ()


AGGREGATES: tuple[Aggregate, ...] = (
    Aggregate(
        "volume_hourly",
        "service x month x weekday x hour, all measures",
        q_volume_hourly,
        1,
    ),
    Aggregate(
        "volume_daily",
        "service x date, all measures, holiday and fee-period flags",
        q_volume_daily,
        1,
    ),
    Aggregate(
        "zone_stats",
        "service x pickup/dropoff x zone, all measures, zone attributes",
        q_zone_stats,
        2,
    ),
    Aggregate(
        "zone_hourly",
        "service x pickup/dropoff x zone x day type x hour, light measures",
        q_zone_hourly,
        2,
    ),
    Aggregate(
        "od_flows",
        "service x pickup zone x dropoff zone, trips, fare, speed",
        q_od_flows,
        1,
    ),
    Aggregate(
        "histograms",
        "service x metric x fixed-width bin (last bin is overflow)",
        q_histograms,
    ),
    Aggregate(
        "quantiles",
        "service x metric: n, mean, min, p01-p99, max",
        q_quantiles,
    ),
    Aggregate(
        "fare_tip_payment",
        "service x payment_type, all measures",
        q_fare_tip_payment,
        1,
    ),
    Aggregate(
        "fare_tip_hourly",
        "service x day type x hour, all measures",
        q_fare_tip_hourly,
        1,
    ),
    Aggregate(
        "fare_tip_borough",
        "service x pickup borough, all measures",
        q_fare_tip_borough,
        1,
    ),
    Aggregate(
        "cbd_daily",
        "service x date x CBD segment, all measures, fee period",
        q_cbd_daily,
        1,
    ),
    Aggregate(
        "cbd_monthly",
        "service x month x CBD segment (re-aggregated from cbd_daily)",
        q_cbd_monthly,
        1,
        ("cbd_daily",),
    ),
    Aggregate(
        "cbd_launch",
        "Thu-Sat Jan 2-4 vs. Jan 9-25 by service x CBD segment x weekday",
        q_cbd_launch,
        depends_on=("cbd_daily",),
    ),
    Aggregate(
        "correlations",
        "service x feature pair: Pearson corr() and pair count",
        q_correlations,
    ),
)

BY_NAME = {a.name: a for a in AGGREGATES}


def resolve(names: list[str] | None) -> list[Aggregate]:
    """Requested aggregates plus their dependencies, in registry order."""
    if not names:
        return list(AGGREGATES)
    unknown = sorted(set(names) - set(BY_NAME))
    if unknown:
        raise ValueError(f"unknown aggregates: {unknown}")
    wanted = set(names)
    for name in names:
        wanted.update(BY_NAME[name].depends_on)
    return [a for a in AGGREGATES if a.name in wanted]


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raise_open_file_limit(target: int = 4096) -> int:
    """Raise this process's soft open-file limit (macOS defaults to 256).

    DuckDB keeps a handle per Parquet file per scan; a generous limit keeps
    multi-scan queries over the 36 monthly files from failing. Returns the
    soft limit in effect afterwards.
    """
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return -1
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    cap = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < cap:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (cap, hard))
            soft = cap
        except (ValueError, OSError) as exc:
            log.warning("Could not raise the open-file limit: %s", exc)
    return soft


def connect(
    db_path: Path,
    memory_limit: str,
    threads: int | None,
    spill_dir: Path,
) -> duckdb.DuckDBPyConnection:
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found; run validate.py")
    con = duckdb.connect(str(db_path), read_only=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    con.sql(f"SET memory_limit = {sql_literal(memory_limit)}")
    con.sql(f"SET temp_directory = {sql_literal(spill_dir)}")
    con.sql("SET preserve_insertion_order = false")
    if threads:
        con.sql(f"SET threads = {int(threads)}")
    return con


def build_one(
    con: duckdb.DuckDBPyConnection,
    agg: Aggregate,
    ctx: Context,
    total_trips: int,
) -> dict:
    """Write one aggregate atomically and return its manifest entry."""
    path = ctx.out_dir / f"{agg.name}.parquet"
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.unlink(missing_ok=True)
    started = time.monotonic()
    try:
        con.sql(
            f"COPY ({agg.query(ctx)}) TO {sql_literal(tmp)} "
            "(FORMAT parquet, COMPRESSION zstd)"
        )
        rel = f"read_parquet({sql_literal(tmp)})"
        rows = con.sql(f"SELECT count(*) FROM {rel}").fetchall()[0][0]
        trips = None
        if agg.trip_multiplier:
            trips = con.sql(f"SELECT sum(n_trips) FROM {rel}").fetchall()[0][0]
            expected = total_trips * agg.trip_multiplier
            if trips != expected:
                raise RuntimeError(
                    f"{agg.name}: n_trips sums to {trips:,}, expected "
                    f"{expected:,} ({agg.trip_multiplier} x {total_trips:,})"
                )
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    seconds = time.monotonic() - started
    entry = {
        "description": agg.description,
        "rows": int(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "seconds": round(seconds, 1),
        "reconciled_trips": int(trips) if trips is not None else None,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    log.info(
        "%-17s %9s rows %8.1f KiB %6.1f s%s",
        agg.name,
        f"{rows:,}",
        entry["bytes"] / 1024,
        seconds,
        "  trips reconciled" if trips is not None else "",
    )
    return entry


def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text()).get("tables", {})


def folder_size_mb(out_dir: Path) -> float:
    total = sum(
        p.stat().st_size
        for p in out_dir.iterdir()
        if p.is_file() and not p.name.endswith(".tmp")
    )
    return total / 1024**2


def run(
    db_path: Path,
    out_dir: Path,
    names: list[str] | None = None,
    exact_quantiles: bool = False,
    memory_limit: str = "4GB",
    threads: int | None = None,
) -> dict:
    ctx = Context(out_dir=out_dir, exact_quantiles=exact_quantiles)
    if not ctx.zones_path.exists():
        raise FileNotFoundError(
            f"{ctx.zones_path} not found; run python -m src.eda.zones"
        )
    aggregates = resolve(names)
    log.info("Open-file limit: %s", raise_open_file_limit())
    out_dir.mkdir(parents=True, exist_ok=True)
    spill_dir = REPO_ROOT / "data" / ".duckdb_spill_aggregates"
    manifest_path = out_dir / MANIFEST_NAME
    tables = load_manifest(manifest_path)
    con = connect(db_path, memory_limit, threads, spill_dir)
    try:
        total = con.sql(f"SELECT count(*) FROM {ctx.trips_view}").fetchall()
        total_trips = int(total[0][0])
        n_cbd = con.sql(
            f"SELECT count_if(is_cbd) FROM {ctx.zones}"
        ).fetchall()[0][0]
        log.info(
            "Source: %s validated trips, %d CBD zones",
            f"{total_trips:,}",
            n_cbd,
        )
        for agg in aggregates:
            tables[agg.name] = build_one(con, agg, ctx, total_trips)
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)

    size_mb = folder_size_mb(out_dir)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_trips": total_trips,
        "cbd_zones": int(n_cbd),
        "zones_sha256": sha256(ctx.zones_path),
        "quantile_method": (
            "quantile_cont" if exact_quantiles else "approx_quantile"
        ),
        "folder_size_mb": round(size_mb, 2),
        "tables": dict(sorted(tables.items())),
    }
    tmp = manifest_path.with_name(f"{manifest_path.name}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, manifest_path)
    level = logging.WARNING if size_mb > SIZE_BUDGET_MB else logging.INFO
    log.log(
        level,
        "data/aggregates: %.2f MB (budget %.0f MB)",
        size_mb,
        SIZE_BUDGET_MB,
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.eda.build_aggregates",
        description="Build the compact aggregate tables in data/aggregates.",
    )
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="build only these tables (dependencies are added)",
    )
    p.add_argument(
        "--exact-quantiles",
        action="store_true",
        help="quantile_cont instead of approx_quantile (needs more memory)",
    )
    p.add_argument("--memory-limit", default="4GB")
    p.add_argument("--threads", type=int)
    p.add_argument("--list", action="store_true", help="list tables and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args(argv)
    if args.list:
        for agg in AGGREGATES:
            print(f"{agg.name:<18} {agg.description}")
        return 0
    manifest = run(
        args.db_path.resolve(),
        args.out_dir.resolve(),
        args.only,
        args.exact_quantiles,
        args.memory_limit,
        args.threads,
    )
    return 0 if manifest["folder_size_mb"] <= SIZE_BUDGET_MB else 1


if __name__ == "__main__":
    raise SystemExit(main())
