"""Apply rule-based data hygiene to the harmonized layer and report on it.

Reads ``data/processed/harmonized/year=YYYY/month=MM/{service}.parquet``
(written by clean.py) and writes:
  data/processed/trips/...     rows that pass every rule (the analysis layer)
  data/processed/rejected/...  rows that fail, with the rule that removed
                               them plus a flag for every rule they fail
  reports/data_quality_report.md and reports/data_quality_report.json

Rules run in order. Each rejected row is attributed to the FIRST rule it
fails, so the per-rule counts add up exactly to the rows removed. Because a
bad record often fails several rules, the report also counts how many rows
fail each rule regardless of order.

Every input row lands in exactly one of the two outputs; the script checks
that kept + rejected equals the harmonized count for every file.

Flex Fare offset records (payment_type 0 with a negative fare_amount) are
real trips whose upfront price is settled outside the trip record: the
fare_amount only cancels the fixed surcharges and total_amount is a small
residual. They are exempt from invalid_fare and kept in the analysis layer
with fare_amount and total_amount set to NULL, so trip counts include them
and fare statistics exclude them. Rejected files keep the original amounts.

Run from the repository root:
    python -m src.processing.validate --months 1
    python -m src.processing.validate
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb

from src.ingestion.ingest import YEAR
from src.processing import clean
from src.processing.clean import CANONICAL_SCHEMA, SERVICES, sql_literal
from src.utils.config import STUDY_END, STUDY_START

log = logging.getLogger("urbanpulse.validate")

REPO_ROOT = clean.REPO_ROOT
DEFAULT_TRIPS_DIR = REPO_ROOT / "data" / "processed" / "trips"
DEFAULT_REJECTED_DIR = REPO_ROOT / "data" / "processed" / "rejected"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports"
REPORT_NAME = "data_quality_report"

CANONICAL_COLUMNS = [name for name, _ in CANONICAL_SCHEMA]
TRIP_KEY = [
    "pickup_datetime",
    "dropoff_datetime",
    "pickup_zone_id",
    "dropoff_zone_id",
]
DUPLICATE_RULE = "duplicate_trip"

FARE_OFFSET_COLUMN = "fare_offset"
FARE_OFFSET_CONDITION = "payment_type = 0 AND fare_amount < 0"
FARE_OFFSET_NULLED = ("fare_amount", "total_amount")


@dataclass(frozen=True)
class Thresholds:
    max_speed_mph: float = 100.0
    max_distance_miles: float = 100.0
    max_duration_minutes: float = 360.0
    max_total_amount: float = 1000.0


@dataclass(frozen=True)
class Zones:
    valid: tuple[int, ...]
    unknown: tuple[int, ...]


@dataclass(frozen=True)
class Rule:
    name: str
    group: str
    description: str
    condition: str


@dataclass(frozen=True)
class Settings:
    harmonized_dir: Path = clean.DEFAULT_OUT_DIR
    trips_dir: Path = DEFAULT_TRIPS_DIR
    rejected_dir: Path = DEFAULT_REJECTED_DIR
    raw_dir: Path = clean.DEFAULT_RAW_DIR
    db_path: Path = clean.DEFAULT_DB_PATH
    report_dir: Path = DEFAULT_REPORT_DIR
    memory_limit: str = "4GB"
    threads: int | None = None
    force: bool = False
    thresholds: Thresholds = field(default_factory=Thresholds)


class ValidateError(Exception):
    """A file could not be validated safely."""


def first_of_next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


# STUDY_END is the first day of the last study month, so the window ends
# at the start of the following month.
STUDY_END_EXCLUSIVE = first_of_next_month(STUDY_END)


def load_zones(raw_dir: Path) -> Zones:
    """Read valid and Unknown zone IDs from the TLC lookup."""
    path = raw_dir / "zones" / "taxi_zone_lookup.csv"
    if not path.exists():
        raise ValidateError(f"{path} not found; run ingest first")
    query = (
        "SELECT CAST(LocationID AS INTEGER), Borough FROM read_csv("
        f"{sql_literal(path)}, header = true, all_varchar = true)"
    )
    with duckdb.connect(":memory:") as con:
        rows = con.sql(query).fetchall()
    valid = tuple(sorted(zone for zone, _ in rows))
    unknown = tuple(
        sorted(
            zone for zone, borough in rows
            if (borough or "").strip().lower() == "unknown"
        )
    )
    return Zones(valid, unknown)


def build_rules(
    thresholds: Thresholds, zones: Zones, year: int, month: int
) -> list[Rule]:
    """Return the ordered rules for one source month."""
    month_start = date(year, month, 1)
    month_end = first_of_next_month(month_start)
    valid = ", ".join(str(zone) for zone in zones.valid)
    zone_checks = []
    for column in ("pickup_zone_id", "dropoff_zone_id"):
        zone_checks.append(f"{column} IS NULL OR {column} NOT IN ({valid})")
        if zones.unknown:
            unknown = ", ".join(str(zone) for zone in zones.unknown)
            zone_checks.append(f"{column} IN ({unknown})")
    unknown_text = (
        " or marked Unknown (zone "
        + ", ".join(str(zone) for zone in zones.unknown) + ")"
        if zones.unknown else ""
    )
    t = thresholds
    return [
        Rule(
            "missing_timestamp", "Null keys",
            "Pickup or dropoff timestamp is null",
            "pickup_datetime IS NULL OR dropoff_datetime IS NULL",
        ),
        Rule(
            "missing_zone", "Null keys",
            "Pickup or dropoff zone is null, not in the TLC zone lookup"
            + unknown_text,
            " OR ".join(zone_checks),
        ),
        Rule(
            "outside_study_year", "Timestamps",
            f"Pickup is outside the study window ({STUDY_START} to "
            f"{STUDY_END_EXCLUSIVE}, exclusive)",
            f"pickup_datetime < TIMESTAMP '{STUDY_START}' "
            f"OR pickup_datetime >= TIMESTAMP '{STUDY_END_EXCLUSIVE}'",
        ),
        Rule(
            "outside_source_month", "Timestamps",
            "Pickup is outside the month of the TLC file that reported it",
            f"pickup_datetime < TIMESTAMP '{month_start}' "
            f"OR pickup_datetime >= TIMESTAMP '{month_end}'",
        ),
        Rule(
            "dropoff_before_pickup", "Timestamps",
            "Dropoff is earlier than pickup",
            "dropoff_datetime < pickup_datetime",
        ),
        Rule(
            "non_positive_duration", "Timestamps",
            "Trip duration is zero or negative",
            "trip_duration_minutes <= 0",
        ),
        Rule(
            "excessive_duration", "Timestamps",
            f"Trip lasts longer than {t.max_duration_minutes:g} minutes",
            f"trip_duration_minutes > {t.max_duration_minutes}",
        ),
        Rule(
            "invalid_distance", "Financial and distance",
            "Trip distance is null or negative",
            "trip_distance IS NULL OR trip_distance < 0",
        ),
        Rule(
            "invalid_fare", "Financial and distance",
            "Fare or total amount is null or negative; Flex Fare offset "
            "records (payment_type 0, negative fare) are exempt and kept "
            "with both amounts set to NULL",
            f"NOT {FARE_OFFSET_COLUMN} AND (fare_amount IS NULL "
            "OR fare_amount < 0 OR total_amount IS NULL OR total_amount < 0)",
        ),
        Rule(
            "extreme_distance", "Physical outliers",
            f"Trip distance exceeds {t.max_distance_miles:g} miles",
            f"trip_distance > {t.max_distance_miles}",
        ),
        Rule(
            "extreme_total", "Physical outliers",
            f"Total amount exceeds ${t.max_total_amount:,.0f}",
            f"total_amount > {t.max_total_amount}",
        ),
        Rule(
            "excessive_speed", "Physical outliers",
            f"Average speed exceeds {t.max_speed_mph:g} mph",
            "trip_distance / NULLIF(trip_duration_minutes / 60.0, 0) "
            f"> {t.max_speed_mph}",
        ),
    ]


def duplicate_rule() -> Rule:
    return Rule(
        DUPLICATE_RULE, "Duplicates",
        "Repeats the trip key (pickup and dropoff time and zone) of a trip "
        "that passed every other rule; the first is kept",
        "",
    )


def rules_id(thresholds: Thresholds, zones: Zones) -> str:
    """Fingerprint the rule set, so changing a rule rebuilds outputs."""
    rules = build_rules(thresholds, zones, YEAR, 1) + [duplicate_rule()]
    text = json.dumps(
        {
            "rules": [asdict(rule) for rule in rules],
            "fare_offset": [FARE_OFFSET_CONDITION, *FARE_OFFSET_NULLED],
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def classify_sql(source: Path, rules: list[Rule]) -> str:
    """Return SQL adding the fare_offset marker, one flag per rule and the
    rejection_rule column."""
    flags = ",\n       ".join(
        f"coalesce(({rule.condition}), false) AS flag_{rule.name}"
        for rule in rules
    )
    first = " ".join(
        f"WHEN flag_{rule.name} THEN '{rule.name}'" for rule in rules
    )
    key = ", ".join(TRIP_KEY)
    order = ", ".join(CANONICAL_COLUMNS)
    return f"""
WITH source AS (
  SELECT *,
       coalesce(({FARE_OFFSET_CONDITION}), false) AS {FARE_OFFSET_COLUMN}
  FROM read_parquet({sql_literal(source)}, hive_partitioning = false)
),
flagged AS (
  SELECT *,
       {flags}
  FROM source
),
first_failure AS (
  SELECT *, CASE {first} END AS first_rule FROM flagged
)
SELECT * EXCLUDE (first_rule),
       CASE
         WHEN first_rule IS NULL AND row_number() OVER (
           PARTITION BY first_rule IS NULL, {key} ORDER BY {order}
         ) > 1 THEN '{DUPLICATE_RULE}'
         ELSE first_rule
       END AS rejection_rule
FROM first_failure"""


def partition_path(root: Path, service: str, month: int) -> Path:
    return clean.output_path(root, service, month)


def kept_columns_sql() -> str:
    """Canonical columns, with fare and total NULL for fare offset records."""
    return ", ".join(
        f"CASE WHEN {FARE_OFFSET_COLUMN} THEN NULL ELSE {column} END "
        f"AS {column}"
        if column in FARE_OFFSET_NULLED else column
        for column in CANONICAL_COLUMNS
    )


def count_fare_offsets(con, path: Path) -> int:
    """Kept rows whose amounts were set to NULL (rule 9 rejects all others)."""
    return con.sql(
        f"SELECT count(*) FROM read_parquet({sql_literal(path)}, "
        "hive_partitioning = false) WHERE fare_amount IS NULL"
    ).fetchall()[0][0]


def count_by(con, path: Path, rules: list[Rule]) -> tuple[dict, dict]:
    """Return (first-rule counts, any-rule counts) from a rejected file."""
    source = f"read_parquet({sql_literal(path)}, hive_partitioning = false)"
    by_rule = dict(
        con.sql(
            f"SELECT rejection_rule, count(*) FROM {source} GROUP BY 1"
        ).fetchall()
    )
    sums = ", ".join(
        f"coalesce(sum(CAST(flag_{rule.name} AS BIGINT)), 0)"
        for rule in rules
    )
    totals = con.sql(f"SELECT {sums} FROM {source}").fetchall()[0]
    flagged = {rule.name: int(n) for rule, n in zip(rules, totals)}
    flagged[DUPLICATE_RULE] = int(by_rule.get(DUPLICATE_RULE, 0))
    return {k: int(v) for k, v in by_rule.items()}, flagged


def validate_file(
    con: duckdb.DuckDBPyConnection,
    service: str,
    month: int,
    settings: Settings,
    zones: Zones,
    harmonized_manifest: dict,
    manifest: dict,
) -> tuple[str, dict]:
    src = partition_path(settings.harmonized_dir, service, month)
    rel = src.relative_to(settings.harmonized_dir).as_posix()
    source_entry = harmonized_manifest.get(rel)
    if source_entry is None or not src.exists():
        raise ValidateError(f"{rel} has not been harmonized; run clean.py")
    if src.stat().st_size != source_entry["size_bytes"]:
        raise ValidateError(f"{rel} differs from the clean manifest")

    kept_path = partition_path(settings.trips_dir, service, month)
    rejected_path = partition_path(settings.rejected_dir, service, month)
    fingerprint = {
        "source_written_at": source_entry["written_at"],
        "source_transform_id": source_entry.get("transform_id"),
        "rules_id": rules_id(settings.thresholds, zones),
    }
    entry = manifest.get(rel)
    if (
        not settings.force
        and entry is not None
        and kept_path.exists()
        and rejected_path.exists()
        and all(entry.get(k) == v for k, v in fingerprint.items())
    ):
        return "skipped", entry

    rules = build_rules(settings.thresholds, zones, YEAR, month)
    query = classify_sql(src, rules)
    columns = ", ".join(CANONICAL_COLUMNS)
    flag_columns = ", ".join(f"flag_{rule.name}" for rule in rules)
    outputs = {
        kept_path: (
            f"SELECT {kept_columns_sql()} FROM ({query}) "
            "WHERE rejection_rule IS NULL ORDER BY pickup_datetime"
        ),
        rejected_path: (
            f"SELECT {columns}, rejection_rule, {flag_columns}, "
            f"{FARE_OFFSET_COLUMN} "
            f"FROM ({query}) WHERE rejection_rule IS NOT NULL "
            "ORDER BY rejection_rule, pickup_datetime"
        ),
    }
    started = time.monotonic()
    temps = {}
    try:
        for path, select in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.tmp")
            temps[path] = tmp
            con.sql(
                f"COPY ({select}) TO {sql_literal(tmp)} "
                "(FORMAT parquet, COMPRESSION zstd)"
            )
        kept = clean.parquet_rows(con, temps[kept_path])
        rejected = clean.parquet_rows(con, temps[rejected_path])
        rows_in = source_entry["rows"]
        if kept + rejected != rows_in:
            raise ValidateError(
                f"{rel}: kept {kept:,} + rejected {rejected:,} does not "
                f"equal {rows_in:,} input rows"
            )
        by_rule, flagged = count_by(con, temps[rejected_path], rules)
        offsets = count_fare_offsets(con, temps[kept_path])
    except BaseException as exc:
        for tmp in temps.values():
            tmp.unlink(missing_ok=True)
        if isinstance(exc, duckdb.Error):
            raise ValidateError(f"{rel}: validation failed: {exc}") from exc
        raise

    for path, tmp in temps.items():
        os.replace(tmp, path)
    seconds = time.monotonic() - started
    entry = {
        "service": service,
        "month": month,
        **fingerprint,
        "rows_in": rows_in,
        "rows_kept": kept,
        "rows_rejected": rejected,
        "fare_offsets_kept": offsets,
        "rejected_by_rule": by_rule,
        "failing_any_order": flagged,
        "seconds": round(seconds, 1),
        "written_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    log.info(
        "%s %d-%02d: %s in, %s kept (%s fare offsets), %s rejected "
        "(%.2f%%), %.1fs",
        service,
        YEAR,
        month,
        f"{rows_in:,}",
        f"{kept:,}",
        f"{offsets:,}",
        f"{rejected:,}",
        100 * rejected / rows_in if rows_in else 0.0,
        seconds,
    )
    return "written", entry


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}%" if whole else "n/a"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a Markdown table; columns after the first are right-aligned."""
    widths = [
        max(len(str(row[i])) for row in [headers] + rows)
        for i in range(len(headers))
    ]

    def line(cells):
        padded = [
            str(cell).ljust(w) if i == 0 else str(cell).rjust(w)
            for i, (cell, w) in enumerate(zip(cells, widths))
        ]
        return "| " + " | ".join(padded) + " |"

    rule = [
        "-" * w if i == 0 else "-" * (w - 1) + ":"
        for i, w in enumerate(widths)
    ]
    return "\n".join(
        [line(headers), "| " + " | ".join(rule) + " |"]
        + [line(row) for row in rows]
    )


def build_report(
    entries: list[dict], thresholds: Thresholds, zones: Zones
) -> tuple[str, dict]:
    """Build the Markdown report and its JSON twin from manifest entries."""
    rules = build_rules(thresholds, zones, YEAR, 1) + [duplicate_rule()]
    services = [s for s in SERVICES if any(e["service"] == s for e in entries)]
    months = sorted({e["month"] for e in entries})

    def total(key, service=None):
        return sum(
            e[key] for e in entries
            if service is None or e["service"] == service
        )

    def rule_total(name, key="rejected_by_rule", service=None):
        return sum(
            e[key].get(name, 0) for e in entries
            if service is None or e["service"] == service
        )

    def offsets(service=None):
        return sum(
            e.get("fare_offsets_kept", 0) for e in entries
            if service is None or e["service"] == service
        )

    rows_in, kept = total("rows_in"), total("rows_kept")
    removed = total("rows_rejected")
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    month_text = (
        f"{YEAR}-{months[0]:02d} to {YEAR}-{months[-1]:02d}"
        f" ({len(months)} month{'s' if len(months) != 1 else ''})"
        if months else "none"
    )

    summary = [
        [
            s,
            f"{total('rows_in', s):,}",
            f"{total('rows_rejected', s):,}",
            f"{total('rows_kept', s):,}",
            _pct(total("rows_kept", s), total("rows_in", s)),
        ]
        for s in services
    ]
    summary.append([
        "**all**", f"**{rows_in:,}**", f"**{removed:,}**", f"**{kept:,}**",
        f"**{_pct(kept, rows_in)}**",
    ])

    waterfall, overlap = [], []
    for number, rule in enumerate(rules, 1):
        dropped = rule_total(rule.name)
        waterfall.append(
            [f"{number}. `{rule.name}`"]
            + [f"{rule_total(rule.name, service=s):,}" for s in services]
            + [f"{dropped:,}", _pct(dropped, rows_in)]
        )
        anywhere = rule_total(rule.name, "failing_any_order")
        overlap.append([
            f"`{rule.name}`", f"{anywhere:,}", f"{dropped:,}",
            f"{anywhere - dropped:,}",
        ])
    waterfall.append(
        ["**Total removed**"]
        + [f"**{total('rows_rejected', s):,}**" for s in services]
        + [f"**{removed:,}**", f"**{_pct(removed, rows_in)}**"]
    )

    monthly = []
    for month in months:
        row = [f"{YEAR}-{month:02d}"]
        for s in services:
            match = [
                e for e in entries
                if e["service"] == s and e["month"] == month
            ]
            row.append(
                f"{match[0]['rows_kept']:,}"
                f" ({_pct(match[0]['rows_kept'], match[0]['rows_in'])})"
                if match else "-"
            )
        monthly.append(row)

    rule_lines = "\n".join(
        f"{n}. **{r.name}** ({r.group}): {r.description}."
        for n, r in enumerate(rules, 1)
    )
    balanced = rows_in - removed == kept
    check = "PASS" if balanced else "FAIL"
    summary_table = _table(
        ["Service", "Initial rows", "Removed", "Final rows", "Retained"],
        summary,
    )
    waterfall_table = _table(
        ["Rule"] + services + ["Total", "% of initial"], waterfall
    )
    overlap_table = _table(
        ["Rule", "Failing rows", "Removed here", "Also caught earlier"],
        overlap,
    )
    monthly_table = _table(["Month"] + services, monthly)
    offset_rows = [
        [s, f"{offsets(s):,}", _pct(offsets(s), total("rows_kept", s))]
        for s in services
    ]
    offset_rows.append([
        "**all**", f"**{offsets():,}**", f"**{_pct(offsets(), kept)}**",
    ])
    offset_table = _table(
        ["Service", "Kept with NULL fare/total", "% of final rows"],
        offset_rows,
    )
    t = thresholds
    markdown = f"""# UrbanPulse NYC: Data Quality Report

Generated {generated} by `src/processing/validate.py` from the harmonized
TLC trip records: {month_text}; services: {", ".join(services)}.

## Summary

{summary_table}

Reconciliation: {rows_in:,} initial − {removed:,} removed = \
{kept:,} final → **{check}**

## Flex Fare offset records kept

Flex Fare trips (payment_type 0) whose fare_amount is negative are not
refunds: the fare only cancels the fixed surcharges and the upfront price is
settled outside the trip record. They pass every other rule as real trips,
so they are kept with fare_amount and total_amount set to NULL. Count them
in trip volumes; fare and total statistics skip them automatically.

{offset_table}

## Rows removed per rule

Rules run in order; each removed row is counted under the first rule it
fails, so this column adds up to the total removed.

{waterfall_table}

## Rows failing each rule in any order

Many bad records fail several rules. "Also caught earlier" counts rows that
fail this rule but were already removed by an earlier one.

{overlap_table}

## Final rows by month (share retained)

{monthly_table}

## Rule definitions

{rule_lines}

Settings used:
- Thresholds: speed {t.max_speed_mph:g} mph, distance \
{t.max_distance_miles:g} miles, duration {t.max_duration_minutes:g} minutes, \
total ${t.max_total_amount:,.0f}
- Valid zones: {len(zones.valid)} IDs from `taxi_zone_lookup.csv`
- Duplicate key: {", ".join(TRIP_KEY)}
"""
    payload = {
        "generated_at": generated,
        "months": months,
        "services": services,
        "thresholds": asdict(thresholds),
        "unknown_zone_ids": list(zones.unknown),
        "fare_offset": {
            "condition": FARE_OFFSET_CONDITION,
            "nulled_columns": list(FARE_OFFSET_NULLED),
        },
        "rules": [asdict(rule) for rule in rules],
        "totals": {
            "rows_in": rows_in,
            "rows_removed": removed,
            "rows_kept": kept,
            "fare_offsets_kept": offsets(),
            "reconciles": balanced,
        },
        "files": entries,
    }
    return markdown, payload


def write_catalog(settings: Settings) -> bool:
    views = {
        "trips": settings.trips_dir,
        "trips_rejected": settings.rejected_dir,
    }
    ok = True
    try:
        with duckdb.connect(str(settings.db_path)) as con:
            for name, root in views.items():
                glob = clean.repo_relative(root) + "/*/*/*.parquet"
                try:
                    con.sql(
                        f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM "
                        f"read_parquet({sql_literal(glob)}, "
                        "hive_partitioning = true, "
                        f"hive_types = {clean.HIVE_TYPES})"
                    )
                    log.info("Catalog view %s ready", name)
                except duckdb.Error as exc:
                    log.error("Catalog view %s not created: %s", name, exc)
                    ok = False
    except duckdb.IOException as exc:
        log.error(
            "Cannot open %s (open elsewhere?): %s", settings.db_path, exc
        )
        ok = False
    return ok


def configure_logging(log_path: Path) -> list[logging.Handler]:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"
    )
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path),
    ]
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for handler in handlers:
        handler.setFormatter(formatter)
        log.addHandler(handler)
    return handlers


def run(settings: Settings, services: list[str], months: list[int]) -> int:
    harmonized_manifest = clean.load_json(
        settings.harmonized_dir / "_manifest.json", "files"
    )
    if not harmonized_manifest:
        log.error("No clean manifest in %s; run clean.py first",
                  settings.harmonized_dir)
        return 2
    try:
        zones = load_zones(settings.raw_dir)
    except ValidateError as exc:
        log.error("%s", exc)
        return 2
    log.info(
        "Zone lookup: %d valid IDs; treated as missing: %s",
        len(zones.valid),
        ", ".join(map(str, zones.unknown)) or "none",
    )

    manifest_path = settings.trips_dir / "_manifest.json"
    manifest = clean.load_json(manifest_path, "files")
    spill_dir = settings.trips_dir.parent / ".duckdb_spill_validate"
    spill_dir.mkdir(parents=True, exist_ok=True)
    counts = {"written": 0, "skipped": 0, "failed": 0}
    try:
        with clean.connect(settings, spill_dir) as con:
            for service in services:
                for month in months:
                    rel = partition_path(
                        settings.harmonized_dir, service, month
                    ).relative_to(settings.harmonized_dir).as_posix()
                    try:
                        status, entry = validate_file(
                            con, service, month, settings, zones,
                            harmonized_manifest, manifest,
                        )
                    except ValidateError as exc:
                        log.error("FAILED: %s", exc)
                        counts["failed"] += 1
                        continue
                    counts[status] += 1
                    manifest[rel] = entry
                    clean.write_json(
                        manifest_path,
                        {"files": dict(sorted(manifest.items()))},
                    )
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)

    log.info(
        "Files: %d written, %d skipped (unchanged), %d failed",
        counts["written"], counts["skipped"], counts["failed"],
    )
    if not manifest:
        return 1

    current_rules = rules_id(settings.thresholds, zones)
    entries = [
        e for _, e in sorted(manifest.items())
        if e["rules_id"] == current_rules
    ]
    stale = len(manifest) - len(entries)
    if stale:
        log.warning(
            "%d files were validated with older rules and are left out of "
            "the report; rerun without --months to refresh them", stale,
        )
    markdown, payload = build_report(entries, settings.thresholds, zones)
    settings.report_dir.mkdir(parents=True, exist_ok=True)
    report_md = settings.report_dir / f"{REPORT_NAME}.md"
    report_md.write_text(markdown)
    clean.write_json(settings.report_dir / f"{REPORT_NAME}.json", payload)
    print("\n" + markdown)
    log.info("Report: %s", report_md)

    catalog_ok = write_catalog(settings)
    if counts["failed"] or not catalog_ok:
        return 1
    if not payload["totals"]["reconciles"]:
        log.error("Report totals do not reconcile")
        return 1
    log.info("Validated layer OK: %s", settings.trips_dir)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = Thresholds()
    parser = argparse.ArgumentParser(
        prog="python -m src.processing.validate",
        description="Validate harmonized trips and write a quality report.",
    )
    parser.add_argument(
        "--services", nargs="+", choices=SERVICES,
        help="services to process (default: all three)",
    )
    parser.add_argument(
        "--months", nargs="+", type=int, choices=range(1, 13),
        metavar="MONTH", help="months 1-12 to process (default: all twelve)",
    )
    parser.add_argument(
        "--max-speed-mph", type=float, default=defaults.max_speed_mph,
    )
    parser.add_argument(
        "--max-distance-miles", type=float,
        default=defaults.max_distance_miles,
    )
    parser.add_argument(
        "--max-duration-minutes", type=float,
        default=defaults.max_duration_minutes,
    )
    parser.add_argument(
        "--max-total-amount", type=float, default=defaults.max_total_amount,
    )
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--force", action="store_true",
        help="revalidate even if inputs and rules are unchanged",
    )
    parser.add_argument(
        "--harmonized-dir", type=Path, default=clean.DEFAULT_OUT_DIR,
    )
    parser.add_argument("--trips-dir", type=Path, default=DEFAULT_TRIPS_DIR)
    parser.add_argument(
        "--rejected-dir", type=Path, default=DEFAULT_REJECTED_DIR,
    )
    parser.add_argument("--raw-dir", type=Path, default=clean.DEFAULT_RAW_DIR)
    parser.add_argument("--db-path", type=Path, default=clean.DEFAULT_DB_PATH)
    parser.add_argument(
        "--report-dir", type=Path, default=DEFAULT_REPORT_DIR,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = Settings(
        harmonized_dir=args.harmonized_dir.resolve(),
        trips_dir=args.trips_dir.resolve(),
        rejected_dir=args.rejected_dir.resolve(),
        raw_dir=args.raw_dir.resolve(),
        db_path=args.db_path.resolve(),
        report_dir=args.report_dir.resolve(),
        memory_limit=args.memory_limit,
        threads=args.threads,
        force=args.force,
        thresholds=Thresholds(
            max_speed_mph=args.max_speed_mph,
            max_distance_miles=args.max_distance_miles,
            max_duration_minutes=args.max_duration_minutes,
            max_total_amount=args.max_total_amount,
        ),
    )
    services = [s for s in SERVICES if s in (args.services or SERVICES)]
    months = sorted(set(args.months or range(1, 13)))

    settings.trips_dir.mkdir(parents=True, exist_ok=True)
    handlers = configure_logging(settings.trips_dir / "_validate.log")
    try:
        with (settings.trips_dir / ".validate.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.error("Another validate run is using %s",
                          settings.trips_dir)
                return 2
            log.info(
                "Validating %d services x %d months (memory limit %s)",
                len(services), len(months), settings.memory_limit,
            )
            return run(settings, services, months)
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    sys.exit(main())
