"""Harmonize raw TLC trip files into one canonical, partitioned Parquet layer.

Reads ``data/raw/{yellow,green,hvfhv}/*.parquet`` out of core with DuckDB and
writes ``data/processed/harmonized/year=YYYY/month=MM/{service}.parquet``.

Design:
  * One canonical schema (``CANONICAL_SCHEMA``) and one column mapping per
    service (``SERVICE_MAPPINGS``). Every output column is CAST to its
    canonical type, so all 36 output files share an identical schema.
  * No rows are dropped here. Rule-based filtering belongs to validate.py, so
    its Data Quality Report can account for every raw row. Each output file's
    row count must equal the count recorded by ingest.py.
  * Partitions follow the TLC reporting month (the source file), not the
    pickup timestamp, so a stray timestamp such as a 2009 pickup in a 2025
    file cannot create a bogus partition. Once validate.py removes
    out-of-month pickups, the two coincide.
  * Each file is written to a temporary path, checked, then renamed. A
    manifest records the source SHA-256 and a fingerprint of the mapping SQL,
    so unchanged inputs are skipped and a changed mapping rebuilds.
  * DuckDB runs with a memory limit and a spill directory, so the ~20M-row
    HVFHV months never need to fit in RAM. Rows are sorted by pickup time,
    which lets later date-range queries skip whole row groups.

Also creates ``data/urbanpulse.duckdb`` with two views. Query them from the
repository root, because the views use repo-relative paths:
  trips_harmonized   the processed Parquet layer, with year/month columns
  raw_harmonized     the same mapping applied live to data/raw, for lineage

Run from the repository root:
    python -m src.processing.clean --months 1
    python -m src.processing.clean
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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from src.ingestion.ingest import SERVICE_PREFIXES, YEAR

log = logging.getLogger("urbanpulse.clean")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "processed" / "harmonized"
DEFAULT_DB_PATH = REPO_ROOT / "data" / "urbanpulse.duckdb"

SERVICES = ("yellow", "green", "hvfhv")

# Column order here is the column order of every output file.
CANONICAL_SCHEMA: list[tuple[str, str]] = [
    ("service_type", "VARCHAR"),
    ("provider_id", "VARCHAR"),
    ("pickup_datetime", "TIMESTAMP"),
    ("dropoff_datetime", "TIMESTAMP"),
    ("pickup_zone_id", "INTEGER"),
    ("dropoff_zone_id", "INTEGER"),
    ("passenger_count", "INTEGER"),
    ("payment_type", "INTEGER"),
    ("trip_distance", "DOUBLE"),
    ("trip_duration_minutes", "DOUBLE"),
    ("fare_amount", "DOUBLE"),
    ("tip_amount", "DOUBLE"),
    ("tolls_amount", "DOUBLE"),
    ("congestion_surcharge", "DOUBLE"),
    ("cbd_congestion_fee", "DOUBLE"),
    ("airport_fee", "DOUBLE"),
    ("total_amount", "DOUBLE"),
]

# HVFHV records no total, so it is rebuilt from the passenger-paid fields.
# driver_pay is excluded: it is what the driver earns, not what the rider
# pays. Unlike Yellow and Green, whose total_amount excludes cash tips,
# HVFHV tips are all in-app, so this total includes every tip.
HVFHV_TOTAL = (
    "round(base_passenger_fare + coalesce(tolls, 0) + coalesce(bcf, 0)"
    " + coalesce(sales_tax, 0) + coalesce(congestion_surcharge, 0)"
    " + coalesce(airport_fee, 0) + coalesce(cbd_congestion_fee, 0)"
    " + coalesce(tips, 0), 2)"
)

# Source expression for each canonical column. trip_duration_minutes is
# derived from the two timestamps for every service, so it is not listed.
SERVICE_MAPPINGS: dict[str, dict[str, str]] = {
    "yellow": {
        "service_type": "'yellow'",
        "provider_id": "VendorID",
        "pickup_datetime": "tpep_pickup_datetime",
        "dropoff_datetime": "tpep_dropoff_datetime",
        "pickup_zone_id": "PULocationID",
        "dropoff_zone_id": "DOLocationID",
        "passenger_count": "passenger_count",
        "payment_type": "payment_type",
        "trip_distance": "trip_distance",
        "fare_amount": "fare_amount",
        "tip_amount": "tip_amount",
        "tolls_amount": "tolls_amount",
        "congestion_surcharge": "congestion_surcharge",
        "cbd_congestion_fee": "cbd_congestion_fee",
        "airport_fee": "Airport_fee",
        "total_amount": "total_amount",
    },
    "green": {
        "service_type": "'green'",
        "provider_id": "VendorID",
        "pickup_datetime": "lpep_pickup_datetime",
        "dropoff_datetime": "lpep_dropoff_datetime",
        "pickup_zone_id": "PULocationID",
        "dropoff_zone_id": "DOLocationID",
        "passenger_count": "passenger_count",
        "payment_type": "payment_type",
        "trip_distance": "trip_distance",
        "fare_amount": "fare_amount",
        "tip_amount": "tip_amount",
        "tolls_amount": "tolls_amount",
        "congestion_surcharge": "congestion_surcharge",
        "cbd_congestion_fee": "cbd_congestion_fee",
        "airport_fee": "NULL",
        "total_amount": "total_amount",
    },
    "hvfhv": {
        "service_type": "'hvfhv'",
        "provider_id": "hvfhs_license_num",
        "pickup_datetime": "pickup_datetime",
        "dropoff_datetime": "dropoff_datetime",
        "pickup_zone_id": "PULocationID",
        "dropoff_zone_id": "DOLocationID",
        "passenger_count": "NULL",
        "payment_type": "NULL",
        "trip_distance": "trip_miles",
        "fare_amount": "base_passenger_fare",
        "tip_amount": "tips",
        "tolls_amount": "tolls",
        "congestion_surcharge": "congestion_surcharge",
        "cbd_congestion_fee": "cbd_congestion_fee",
        "airport_fee": "airport_fee",
        "total_amount": HVFHV_TOTAL,
    },
}

# year and month come from the source file name, e.g. ..._2025-01.parquet.
SOURCE_MONTH_PATTERN = r"_(\d{4})-(\d{2})\.parquet$"
HIVE_TYPES = "{'year': INTEGER, 'month': INTEGER}"


class CleanError(Exception):
    """A file could not be harmonized safely."""


@dataclass(frozen=True)
class Settings:
    raw_dir: Path = DEFAULT_RAW_DIR
    out_dir: Path = DEFAULT_OUT_DIR
    db_path: Path = DEFAULT_DB_PATH
    memory_limit: str = "4GB"
    threads: int | None = None
    force: bool = False


def sql_literal(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def select_sql(service: str, source: str) -> str:
    """Return the harmonizing SELECT for one service.

    ``source`` is a SQL expression accepted by read_parquet(): one quoted
    path, a quoted glob, or a list of quoted paths.
    """
    mapping = SERVICE_MAPPINGS[service]
    columns = []
    for name, dtype in CANONICAL_SCHEMA:
        if name == "trip_duration_minutes":
            expr = (
                f"date_diff('second', {mapping['pickup_datetime']}, "
                f"{mapping['dropoff_datetime']}) / 60.0"
            )
        else:
            expr = mapping[name]
        columns.append(f"CAST({expr} AS {dtype}) AS {name}")
    for group, name in ((1, "year"), (2, "month")):
        columns.append(
            "CAST(regexp_extract(filename, "
            f"{sql_literal(SOURCE_MONTH_PATTERN)}, {group}) AS INTEGER)"
            f" AS {name}"
        )
    return (
        "SELECT " + ",\n       ".join(columns)
        + f"\nFROM read_parquet({source}, filename = true)"
    )


def transform_id(service: str) -> str:
    """Fingerprint the mapping, so editing it invalidates old outputs."""
    text = select_sql(service, "'<source>'")
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def raw_path(raw_dir: Path, service: str, month: int) -> Path:
    name = f"{SERVICE_PREFIXES[service]}_{YEAR}-{month:02d}.parquet"
    return raw_dir / service / name


def output_path(out_dir: Path, service: str, month: int) -> Path:
    partition = out_dir / f"year={YEAR}" / f"month={month:02d}"
    return partition / f"{service}.parquet"


def parquet_rows(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    query = (
        "SELECT coalesce(sum(num_rows), 0) "
        f"FROM parquet_file_metadata({sql_literal(path)})"
    )
    return int(con.sql(query).fetchall()[0][0])


def load_json(path: Path, key: str) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())[key]


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def connect(settings: Settings, spill_dir: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.sql(f"SET memory_limit = {sql_literal(settings.memory_limit)}")
    con.sql(f"SET temp_directory = {sql_literal(spill_dir)}")
    con.sql("SET preserve_insertion_order = false")
    if settings.threads:
        con.sql(f"SET threads = {int(settings.threads)}")
    return con


def harmonize_file(
    con: duckdb.DuckDBPyConnection,
    service: str,
    month: int,
    settings: Settings,
    raw_manifest: dict,
    manifest: dict,
) -> tuple[str, dict]:
    """Harmonize one raw file, returning (status, manifest entry)."""
    src = raw_path(settings.raw_dir, service, month)
    dest = output_path(settings.out_dir, service, month)
    rel_src = f"{service}/{src.name}"
    rel_dest = dest.relative_to(settings.out_dir).as_posix()

    raw_entry = raw_manifest.get(rel_src)
    if raw_entry is None:
        raise CleanError(f"{rel_src} is not in the raw manifest; run ingest")
    if not src.exists() or src.stat().st_size != raw_entry["size_bytes"]:
        raise CleanError(
            f"{rel_src} is missing or differs from the raw manifest; "
            "run python -m src.ingestion.ingest --verify-only"
        )

    entry = manifest.get(rel_dest)
    current = {
        "source_sha256": raw_entry["sha256"],
        "transform_id": transform_id(service),
    }
    if (
        not settings.force
        and dest.exists()
        and entry is not None
        and all(entry.get(key) == value for key, value in current.items())
        and dest.stat().st_size == entry["size_bytes"]
    ):
        return "skipped", entry

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    tmp.unlink(missing_ok=True)
    query = select_sql(service, sql_literal(src))
    copy = (
        f"COPY (SELECT * EXCLUDE (year, month) FROM ({query}) "
        f"ORDER BY pickup_datetime) TO {sql_literal(tmp)} "
        "(FORMAT parquet, COMPRESSION zstd)"
    )
    started = time.monotonic()
    try:
        con.sql(copy)
    except duckdb.Error as exc:
        tmp.unlink(missing_ok=True)
        raise CleanError(f"{rel_src}: harmonizing failed: {exc}") from exc

    rows = parquet_rows(con, tmp)
    if rows != raw_entry["rows"]:
        tmp.unlink(missing_ok=True)
        raise CleanError(
            f"{rel_src}: wrote {rows:,} rows but the raw file has "
            f"{raw_entry['rows']:,}"
        )
    os.replace(tmp, dest)
    seconds = time.monotonic() - started
    entry = {
        "service": service,
        "source": rel_src,
        **current,
        "rows": rows,
        "size_bytes": dest.stat().st_size,
        "seconds": round(seconds, 1),
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    log.info(
        "%s -> %s: %s rows, %.1f MiB, %.1fs",
        src.name,
        rel_dest,
        f"{rows:,}",
        entry["size_bytes"] / 1024 ** 2,
        seconds,
    )
    return "written", entry


def repo_relative(path: Path) -> str:
    """Prefer repo-relative paths in views, so the repo can be moved."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def write_catalog(settings: Settings) -> bool:
    """Create or refresh the views in the project DuckDB database."""
    processed_glob = repo_relative(settings.out_dir) + "/*/*/*.parquet"
    raw_selects = []
    for service in SERVICES:
        service_dir = settings.raw_dir / service
        if any(service_dir.glob("*.parquet")):
            glob = repo_relative(service_dir) + "/*.parquet"
            raw_selects.append(select_sql(service, sql_literal(glob)))

    views = {
        "trips_harmonized": (
            f"SELECT * FROM read_parquet({sql_literal(processed_glob)}, "
            f"hive_partitioning = true, hive_types = {HIVE_TYPES})"
        ),
        "raw_harmonized": "\nUNION ALL\n".join(raw_selects),
    }
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    ok = True
    try:
        with duckdb.connect(str(settings.db_path)) as con:
            for name, body in views.items():
                if not body:
                    continue
                try:
                    con.sql(f"CREATE OR REPLACE VIEW {name} AS {body}")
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


def reconcile(manifest: dict, raw_manifest: dict) -> list[str]:
    """Compare harmonized row totals per service with the raw manifest."""
    problems = []
    for service in SERVICES:
        entries = [e for e in manifest.values() if e["service"] == service]
        if not entries:
            continue
        out_rows = sum(e["rows"] for e in entries)
        raw_rows = sum(raw_manifest[e["source"]]["rows"] for e in entries)
        months = len(entries)
        if out_rows == raw_rows:
            log.info(
                "Reconciled %-6s %2d months: %s raw rows = %s harmonized",
                service,
                months,
                f"{raw_rows:,}",
                f"{out_rows:,}",
            )
        else:
            problems.append(
                f"{service}: {raw_rows:,} raw rows, {out_rows:,} harmonized"
            )
    return problems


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
    raw_manifest = load_json(settings.raw_dir / "_manifest.json", "artifacts")
    if not raw_manifest:
        log.error("No raw manifest in %s; run ingest first", settings.raw_dir)
        return 2

    manifest_path = settings.out_dir / "_manifest.json"
    manifest = load_json(manifest_path, "files")
    spill_dir = settings.out_dir.parent / ".duckdb_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)

    counts = {"written": 0, "skipped": 0, "failed": 0}
    try:
        with connect(settings, spill_dir) as con:
            for service in services:
                for month in months:
                    rel = output_path(settings.out_dir, service, month)
                    rel = rel.relative_to(settings.out_dir).as_posix()
                    try:
                        status, entry = harmonize_file(
                            con, service, month, settings,
                            raw_manifest, manifest,
                        )
                    except CleanError as exc:
                        log.error("FAILED: %s", exc)
                        counts["failed"] += 1
                        continue
                    counts[status] += 1
                    manifest[rel] = entry
                    write_json(
                        manifest_path,
                        {"files": dict(sorted(manifest.items()))},
                    )
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)

    log.info(
        "Files: %d written, %d skipped (unchanged), %d failed",
        counts["written"],
        counts["skipped"],
        counts["failed"],
    )
    problems = reconcile(manifest, raw_manifest)
    for problem in problems:
        log.error("Row count mismatch: %s", problem)
    catalog_ok = True
    if counts["written"] + counts["skipped"]:
        catalog_ok = write_catalog(settings)
    if counts["failed"] or problems or not catalog_ok:
        return 1
    log.info("Harmonized layer OK: %s", settings.out_dir)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.processing.clean",
        description="Harmonize raw TLC trips into partitioned Parquet.",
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
        "--memory-limit", default="4GB",
        help="DuckDB memory cap; larger work spills to disk (default: 4GB)",
    )
    parser.add_argument(
        "--threads", type=int,
        help="DuckDB threads (default: all cores)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="rebuild outputs even if their inputs are unchanged",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = Settings(
        raw_dir=args.raw_dir.resolve(),
        out_dir=args.out_dir.resolve(),
        db_path=args.db_path.resolve(),
        memory_limit=args.memory_limit,
        threads=args.threads,
        force=args.force,
    )
    services = [s for s in SERVICES if s in (args.services or SERVICES)]
    months = sorted(set(args.months or range(1, 13)))

    settings.out_dir.mkdir(parents=True, exist_ok=True)
    handlers = configure_logging(settings.out_dir / "_clean.log")
    try:
        with (settings.out_dir / ".clean.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.error("Another clean run is using %s", settings.out_dir)
                return 2
            log.info(
                "Harmonizing %d services x %d months (memory limit %s)",
                len(services),
                len(months),
                settings.memory_limit,
            )
            return run(settings, services, months)
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    sys.exit(main())
