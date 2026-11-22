"""Build the zone x hour pickup demand panel (Week 4, Step 1).

Counts validated pickups per TLC pickup zone and naive local clock hour
out of core in DuckDB (one scan of the ``trips`` view), then left-joins
the counts onto the complete grid of 263 polygon zones (LocationID
1-263) x 8,760 hours of 2025, zero-filling empty hours. Zones 264
(Unknown) and 265 (Outside of NYC) are excluded from the panel but
counted, and panel + excluded trips are reconciled per service against
an independent ``count(*)`` of the view (second scan) before the panel
is published.

DST: TLC timestamps are naive local time. 2025-03-09 02:00 does not
exist on the clock (structural zero) and 2025-11-02 01:00 holds two
real hours. Both rows are kept so counts reconcile and are flagged with
``is_dst_transition`` so metric code can exclude them.

Outputs (local, rebuildable, git-ignored):
    data/features/panel/demand_panel.parquet
    data/features/panel/_manifest.json

The catalog is opened read-only with build_aggregates.connect (memory
cap + spill directory), so notebooks may keep it open during a build.

Run from the repo root:
    python -m src.features.build_panel
    python -m src.features.build_panel --memory-limit 2GB --threads 4
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from src.eda.build_aggregates import connect, raise_open_file_limit, sha256
from src.processing.clean import (
    DEFAULT_DB_PATH,
    REPO_ROOT,
    sql_literal,
    write_json,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "features" / "panel"
PANEL_FILENAME = "demand_panel.parquet"
MANIFEST_FILENAME = "_manifest.json"
DEFAULT_SOURCE = "trips"
DEFAULT_MEMORY_LIMIT = "4GB"
SPILL_DIR = REPO_ROOT / "data" / ".duckdb_spill_panel"
COUNTS_TABLE = "zone_hour_counts"

SERVICES = ("yellow", "green", "hvfhv")
ZONE_MIN = 1
ZONE_MAX = 263
UNKNOWN_ZONE = 264
OUTSIDE_NYC_ZONE = 265
EXCLUDED_ZONES = (UNKNOWN_ZONE, OUTSIDE_NYC_ZONE)
N_ZONES = ZONE_MAX - ZONE_MIN + 1
GRID_START = "2025-01-01 00:00:00"
GRID_END = "2026-01-01 00:00:00"
N_HOURS = 8_760
N_ROWS = N_ZONES * N_HOURS
DST_HOURS = {
    "spring_forward": "2025-03-09 02:00:00",
    "fall_back": "2025-11-02 01:00:00",
}
N_DST_ROWS = N_ZONES * len(DST_HOURS)

PANEL_COLUMNS = {
    "zone_id": "INTEGER",
    "pickup_hour": "TIMESTAMP",
    "yellow_trips": "INTEGER",
    "green_trips": "INTEGER",
    "hvfhv_trips": "INTEGER",
    "total_trips": "INTEGER",
    "is_dst_transition": "BOOLEAN",
}
SORT_ORDER = ("zone_id", "pickup_hour")

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PanelBuildError(RuntimeError):
    """Raised when the panel fails a coverage or reconciliation check."""


def _ts(value: str) -> str:
    return f"TIMESTAMP '{value}'"


def _service_counts() -> str:
    return ",\n    ".join(
        f"count(*) FILTER (WHERE service_type = '{s}') AS {s}_trips"
        for s in SERVICES
    )


_DST_LIST = ", ".join(_ts(v) for v in DST_HOURS.values())

COUNTS_SQL = f"""
CREATE OR REPLACE TEMP TABLE {COUNTS_TABLE} AS
SELECT
    pickup_zone_id AS zone_id,
    date_trunc('hour', pickup_datetime) AS pickup_hour,
    {_service_counts()},
    count(*) AS all_trips
FROM {{source}}
GROUP BY pickup_zone_id, date_trunc('hour', pickup_datetime)
"""

SOURCE_TOTALS_SQL = """
SELECT coalesce(service_type, '<null>') AS service_type, count(*) AS n
FROM {source}
GROUP BY coalesce(service_type, '<null>')
"""

COVERAGE_SQL = f"""
SELECT
    coalesce(sum(all_trips) FILTER (
        WHERE zone_id IS NULL
        OR zone_id NOT BETWEEN {ZONE_MIN} AND {OUTSIDE_NYC_ZONE}
    ), 0) AS bad_zone_trips,
    coalesce(sum(all_trips) FILTER (
        WHERE pickup_hour IS NULL
        OR pickup_hour < {_ts(GRID_START)}
        OR pickup_hour >= {_ts(GRID_END)}
    ), 0) AS out_of_grid_trips,
    coalesce(sum(
        all_trips - {" - ".join(f"{s}_trips" for s in SERVICES)}
    ), 0) AS unknown_service_trips
FROM {COUNTS_TABLE}
"""

EXCLUDED_SQL = f"""
SELECT
    zone_id,
    {", ".join(f"sum({s}_trips)" for s in SERVICES)},
    sum(all_trips)
FROM {COUNTS_TABLE}
WHERE zone_id IN ({", ".join(str(z) for z in EXCLUDED_ZONES)})
GROUP BY zone_id
"""

PANEL_SQL = f"""
COPY (
    WITH zones AS (
        SELECT CAST(z AS INTEGER) AS zone_id
        FROM range({ZONE_MIN}, {ZONE_MAX + 1}) AS t(z)
    ),
    hours AS (
        SELECT h AS pickup_hour
        FROM range(
            {_ts(GRID_START)}, {_ts(GRID_END)}, INTERVAL 1 HOUR
        ) AS t(h)
    )
    SELECT
        z.zone_id,
        h.pickup_hour,
        {", ".join(
            f"CAST(coalesce(c.{s}_trips, 0) AS INTEGER) AS {s}_trips"
            for s in SERVICES
        )},
        CAST(coalesce(c.all_trips, 0) AS INTEGER) AS total_trips,
        h.pickup_hour IN ({_DST_LIST}) AS is_dst_transition
    FROM zones AS z
    CROSS JOIN hours AS h
    LEFT JOIN {COUNTS_TABLE} AS c
        ON c.zone_id = z.zone_id AND c.pickup_hour = h.pickup_hour
    ORDER BY z.zone_id, h.pickup_hour
) TO {{path}} (FORMAT parquet, COMPRESSION zstd)
"""

PANEL_STATS_SQL = f"""
SELECT
    count(*) AS n_rows,
    count(DISTINCT zone_id) AS n_zones,
    min(zone_id) AS zone_min,
    max(zone_id) AS zone_max,
    count(DISTINCT pickup_hour) AS n_hours,
    CAST(min(pickup_hour) AS VARCHAR) AS hour_min,
    CAST(max(pickup_hour) AS VARCHAR) AS hour_max,
    count(DISTINCT (zone_id, pickup_hour)) AS n_cells,
    count_if(
        zone_id IS NULL OR pickup_hour IS NULL OR total_trips IS NULL
        OR {" OR ".join(f"{s}_trips IS NULL" for s in SERVICES)}
        OR is_dst_transition IS NULL
    ) AS null_rows,
    count_if(coalesce(
        least({", ".join(f"{s}_trips" for s in SERVICES)}) < 0, false
    )) AS negative_rows,
    count_if(coalesce(
        total_trips <> {" + ".join(f"{s}_trips" for s in SERVICES)}, false
    )) AS total_mismatch_rows,
    count_if(coalesce(is_dst_transition, false)) AS dst_rows,
    count(DISTINCT pickup_hour) FILTER (
        WHERE is_dst_transition
    ) AS dst_hours,
    count_if(coalesce(total_trips = 0, false)) AS zero_cells,
    {", ".join(f"sum({s}_trips) AS {s}_sum" for s in SERVICES)},
    sum(total_trips) AS total_sum,
    coalesce(sum(total_trips) FILTER (
        WHERE pickup_hour = {_ts(DST_HOURS["spring_forward"])}
    ), 0) AS spring_forward_trips,
    coalesce(sum(total_trips) FILTER (
        WHERE pickup_hour = {_ts(DST_HOURS["fall_back"])}
    ), 0) AS fall_back_trips
FROM read_parquet({{path}})
"""


def check_identifier(name: str) -> str:
    """Return ``name`` if it is a plain SQL identifier, else raise."""
    if not _IDENTIFIER.match(name):
        raise ValueError(f"not a plain SQL identifier: {name!r}")
    return name


def _source_totals(con: duckdb.DuckDBPyConnection, source: str) -> dict:
    rows = con.sql(SOURCE_TOTALS_SQL.format(source=source)).fetchall()
    totals = {s: 0 for s in SERVICES}
    other = {}
    for service, n in rows:
        if service in totals:
            totals[service] = int(n)
        else:
            other[service] = int(n)
    totals["all"] = sum(totals[s] for s in SERVICES) + sum(other.values())
    return {"by_service": totals, "other_service_types": other}


def _coverage(con: duckdb.DuckDBPyConnection) -> dict:
    row = con.sql(COVERAGE_SQL).fetchall()[0]
    keys = ("bad_zone_trips", "out_of_grid_trips", "unknown_service_trips")
    return {k: int(v) for k, v in zip(keys, row)}


def _excluded(con: duckdb.DuckDBPyConnection) -> dict:
    keys = (*SERVICES, "all")
    out = {str(z): {k: 0 for k in keys} for z in EXCLUDED_ZONES}
    for zone_id, *counts in con.sql(EXCLUDED_SQL).fetchall():
        out[str(zone_id)] = {k: int(v) for k, v in zip(keys, counts)}
    return out


def _panel_stats(con: duckdb.DuckDBPyConnection, path: Path) -> dict:
    rel = con.sql(PANEL_STATS_SQL.format(path=sql_literal(str(path))))
    row = rel.fetchall()[0]
    stats = {}
    for name, value in zip(rel.columns, row):
        stats[name] = value if isinstance(value, str) else int(value)
    describe = con.sql(
        f"DESCRIBE SELECT * FROM read_parquet({sql_literal(str(path))})"
    ).fetchall()
    stats["columns"] = {r[0]: r[1] for r in describe}
    return stats


def _pre_write_failures(coverage: dict, excluded: dict,
                        source: dict) -> list[str]:
    failures = []
    if coverage["bad_zone_trips"]:
        failures.append(
            f"{coverage['bad_zone_trips']:,} trips have a pickup zone "
            f"outside {ZONE_MIN}-{OUTSIDE_NYC_ZONE} or NULL"
        )
    if coverage["out_of_grid_trips"]:
        failures.append(
            f"{coverage['out_of_grid_trips']:,} trips fall outside the "
            f"hourly grid [{GRID_START}, {GRID_END})"
        )
    if coverage["unknown_service_trips"] or source["other_service_types"]:
        failures.append(
            "unexpected service_type values: "
            f"{source['other_service_types']}"
        )
    unknown = excluded[str(UNKNOWN_ZONE)]["all"]
    if unknown:
        failures.append(
            f"zone {UNKNOWN_ZONE} (Unknown) has {unknown:,} trips; "
            "validate.py missing_zone should have removed them"
        )
    return failures


def reconcile(panel: dict, excluded: dict, source: dict) -> dict:
    """Per-service reconciliation of panel + excluded vs. source view."""
    table = {}
    for key in (*SERVICES, "all"):
        kept = panel["total_sum" if key == "all" else f"{key}_sum"]
        excl = {z: excluded[str(z)][key] for z in EXCLUDED_ZONES}
        view = source["by_service"][key]
        table[key] = {
            "trips_view": view,
            "panel": kept,
            **{f"zone_{z}": n for z, n in excl.items()},
            "difference": view - kept - sum(excl.values()),
        }
    return table


def _post_write_failures(panel: dict, recon: dict) -> list[str]:
    failures = []
    expected = {
        "n_rows": N_ROWS,
        "n_zones": N_ZONES,
        "zone_min": ZONE_MIN,
        "zone_max": ZONE_MAX,
        "n_hours": N_HOURS,
        "n_cells": N_ROWS,
        "null_rows": 0,
        "negative_rows": 0,
        "total_mismatch_rows": 0,
        "dst_rows": N_DST_ROWS,
        "dst_hours": len(DST_HOURS),
    }
    for key, want in expected.items():
        if panel[key] != want:
            failures.append(f"{key} = {panel[key]:,}, expected {want:,}")
    if panel["columns"] != PANEL_COLUMNS:
        failures.append(f"schema {panel['columns']} != {PANEL_COLUMNS}")
    for key, row in recon.items():
        if row["difference"]:
            failures.append(
                f"{key}: trips view {row['trips_view']:,} != panel + "
                f"excluded (difference {row['difference']:,})"
            )
    return failures


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_panel(
    con: duckdb.DuckDBPyConnection,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    source: str = DEFAULT_SOURCE,
    db_path: Path | None = None,
) -> dict:
    """Build, reconcile and atomically publish the panel; return manifest.

    The panel is only moved into place (and the manifest only written)
    when every check passes, so a failed build leaves any previous
    panel + manifest pair untouched.
    """
    source = check_identifier(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = output_dir / PANEL_FILENAME
    tmp_path = panel_path.with_name(f"{panel_path.name}.tmp")
    started = time.perf_counter()
    try:
        con.sql(COUNTS_SQL.format(source=source))
        coverage = _coverage(con)
        excluded = _excluded(con)
        source_totals = _source_totals(con, source)
        failures = _pre_write_failures(coverage, excluded, source_totals)
        if failures:
            raise PanelBuildError("; ".join(failures))
        con.sql(PANEL_SQL.format(path=sql_literal(str(tmp_path))))
        stats = _panel_stats(con, tmp_path)
        recon = reconcile(stats, excluded, source_totals)
        failures = _post_write_failures(stats, recon)
        if failures:
            raise PanelBuildError("; ".join(failures))
        os.replace(tmp_path, panel_path)
    finally:
        tmp_path.unlink(missing_ok=True)
        con.sql(f"DROP TABLE IF EXISTS {COUNTS_TABLE}")

    manifest = {
        "name": "demand_panel",
        "built_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "build_seconds": round(time.perf_counter() - started, 1),
        "source": {
            "db_path": _relative(db_path) if db_path else None,
            "view": source,
        },
        "panel": {
            "path": _relative(panel_path),
            "bytes": panel_path.stat().st_size,
            "sha256": sha256(panel_path),
            "rows": stats["n_rows"],
            "zones": stats["n_zones"],
            "hours": stats["n_hours"],
            "zone_range": [ZONE_MIN, ZONE_MAX],
            "excluded_zones": list(EXCLUDED_ZONES),
            "grid_start": GRID_START,
            "grid_end_exclusive": GRID_END,
            "first_hour": stats["hour_min"],
            "last_hour": stats["hour_max"],
            "time_basis": "naive TLC local clock time",
            "sort_order": list(SORT_ORDER),
            "columns": PANEL_COLUMNS,
            "target": "total_trips",
            "zero_trip_cells": stats["zero_cells"],
            "zero_trip_share": round(stats["zero_cells"] / N_ROWS, 6),
        },
        "dst": {
            "flag_column": "is_dst_transition",
            "hours": DST_HOURS,
            "rows_flagged": stats["dst_rows"],
            "trips": {
                "spring_forward": stats["spring_forward_trips"],
                "fall_back": stats["fall_back_trips"],
            },
            "metric_policy": "exclude flagged rows from all metrics",
        },
        "reconciliation": {"status": "PASS", "by_service": recon},
    }
    write_json(output_dir / MANIFEST_FILENAME, manifest)
    return manifest


def format_summary(manifest: dict) -> str:
    """Human-readable build summary for the terminal."""
    panel = manifest["panel"]
    zones = [f"zone_{z}" for z in EXCLUDED_ZONES]
    header = ["service", "trips_view", "panel_1_263", *zones, "diff"]
    rows = [
        [key, r["trips_view"], r["panel"], *(r[z] for z in zones),
         r["difference"]]
        for key, r in manifest["reconciliation"]["by_service"].items()
    ]
    widths = [max(len(header[0]), *(len(r[0]) for r in rows))]
    widths += [
        max(len(header[i]), *(len(f"{r[i]:,}") for r in rows))
        for i in range(1, len(header))
    ]
    lines = [
        f"Demand panel: {panel['path']}",
        f"  rows {panel['rows']:,} = {panel['zones']} zones x "
        f"{panel['hours']:,} hours "
        f"({panel['first_hour']} .. {panel['last_hour']})",
        f"  zero-trip cells {panel['zero_trip_cells']:,} "
        f"({panel['zero_trip_share']:.2%})",
        f"  DST rows flagged {manifest['dst']['rows_flagged']} | trips "
        f"spring-forward hour {manifest['dst']['trips']['spring_forward']:,}"
        f", fall-back hour {manifest['dst']['trips']['fall_back']:,}",
        f"  build {manifest['build_seconds']} s, "
        f"{panel['bytes'] / 2**20:.1f} MiB",
        "",
        "  ".join(h.rjust(w) for h, w in zip(header, widths)),
    ]
    for r in rows:
        cells = [r[0].rjust(widths[0])]
        cells += [f"{v:,}".rjust(w) for v, w in zip(r[1:], widths[1:])]
        lines.append("  ".join(cells))
    lines += ["", f"Reconciliation: {manifest['reconciliation']['status']}"]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument(
        "--memory-limit", default=DEFAULT_MEMORY_LIMIT,
        help="DuckDB memory cap; larger work spills to disk (default: 4GB)",
    )
    parser.add_argument(
        "--threads", type=int, help="DuckDB threads (default: all cores)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    db_path = args.db_path.resolve()
    raise_open_file_limit()
    con = connect(db_path, args.memory_limit, args.threads, SPILL_DIR)
    try:
        manifest = build_panel(
            con, args.output_dir.resolve(), args.source, db_path=db_path
        )
    except PanelBuildError as exc:
        print(f"[FAIL] panel not published: {exc}", file=sys.stderr)
        return 1
    finally:
        con.close()
        shutil.rmtree(SPILL_DIR, ignore_errors=True)
    print(format_summary(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
