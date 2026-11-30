"""Profile the pipeline's heaviest DuckDB queries and the app's data loading.

Pipeline (DuckDB 2.0 JSON profiling, one run per query):
    trips count       SELECT count(*) FROM trips (the reconciliation count in
                      build_aggregates.run and anomalies)
    trips by service  build_panel.SOURCE_TOTALS_SQL (a full scan)
    aggregates        the build_aggregates queries with the longest recorded
                      build time in data/aggregates/_manifest.json (top 3)
    panel counts      build_panel.COUNTS_SQL (zone x hour x service counts)
    hash sample       anomalies.sample_sql (deterministic trip sample)

Every query is the real builder's SQL, run as CREATE TEMP TABLE ... AS so
the result stays inside DuckDB: no rows are copied into Python and no
Parquet file is written. Times therefore exclude the COPY ... TO parquet
that build_aggregates adds. The catalog is opened read-only with
build_aggregates.connect; its spill directory and the JSON profile file
live in a system temp folder that is removed afterwards.

App (app/data.py): every cached loader over the committed inputs, timed
cold (st.cache_data cleared) and warm (median of repeated cached calls),
plus check_all over all sources.

Outputs (committed): reports/tables/duckdb_profile.csv and .md.

Run from the repo root (the catalog views use repo-relative paths):
    python -m src.profiling.profile_queries
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src.eda import build_aggregates as ba
from src.features import build_panel as bp
from src.models import anomalies as an
from src.processing.clean import DEFAULT_DB_PATH, REPO_ROOT, sql_literal

TABLES_DIR = REPO_ROOT / "reports" / "tables"
CSV_NAME = "duckdb_profile.csv"
MD_NAME = "duckdb_profile.md"
SINK = "profile_sink"
TOP_AGGREGATES = 3
FALLBACK_AGGREGATES = ("od_flows", "zone_hourly", "zone_stats")
TOP_OPERATORS = 3
WARM_REPEATS = 5
MB = 1024**2

COLUMNS = [
    "kind", "name", "builder", "wall_s", "duckdb_s", "cpu_s",
    "rows_scanned", "row_groups_scanned", "row_groups_total",
    "bytes_read_mb", "peak_memory_mb", "spill_mb", "rows_out",
    "threads", "memory_limit", "top_operators",
    "file", "size_kb", "cold_ms", "warm_ms",
]


class ProfileError(RuntimeError):
    """Raised when a profile cannot be produced."""


# ----------------------------------------------------------------- plan
def heaviest_aggregates(agg_dir: Path, k: int = TOP_AGGREGATES) -> list:
    """Aggregate names with the longest recorded build time (manifest)."""
    path = Path(agg_dir) / ba.MANIFEST_NAME
    if not path.exists():
        return list(FALLBACK_AGGREGATES[:k])
    tables = json.loads(path.read_text()).get("tables", {})
    timed = [
        (float(t["seconds"]), name) for name, t in tables.items()
        if name in ba.BY_NAME and t.get("seconds") is not None
    ]
    if not timed:
        return list(FALLBACK_AGGREGATES[:k])
    return [name for _, name in sorted(timed, reverse=True)[:k]]


def sink(select: str) -> str:
    return f"CREATE OR REPLACE TEMP TABLE {SINK} AS {select}"


def plan(con, ctx: ba.Context, aggregates: list, sample_size: int) -> list:
    """(name, builder, statement, result table) in run order."""
    view = ctx.trips_view
    steps = [
        ("trips count", "count(*) as in build_aggregates.run",
         sink(f"SELECT count(*) AS n FROM {view}"), SINK),
        ("trips by service", "build_panel.SOURCE_TOTALS_SQL",
         sink(bp.SOURCE_TOTALS_SQL.format(source=view)), SINK),
    ]
    for name in aggregates:
        steps.append((
            f"aggregate {name}", f"build_aggregates.q_{name}",
            sink(ba.BY_NAME[name].query(ctx)), SINK,
        ))
    steps.append((
        "panel counts", "build_panel.COUNTS_SQL",
        bp.COUNTS_SQL.format(source=view), bp.COUNTS_TABLE,
    ))
    counts = an.service_counts(con, view)
    buckets = an.prefilter_buckets(counts, sample_size)
    steps.append((
        "hash sample", "anomalies.sample_sql",
        sink(an.sample_sql(buckets, sample_size, view)), SINK,
    ))
    return steps


# -------------------------------------------------------------- profiling
def operators(node: dict) -> list[dict]:
    """Flatten the JSON operator tree (DuckDB 2.0 layout)."""
    out = [node]
    for child in node.get("children", []):
        out += operators(child)
    return out


def top_operators(profile: dict, k: int = TOP_OPERATORS) -> str:
    nodes = [
        n for root in profile.get("operator", []) for n in operators(root)
    ]
    total = sum(float(n.get("timing", 0)) for n in nodes)
    if total <= 0:
        return ""
    ranked = sorted(nodes, key=lambda n: float(n.get("timing", 0)),
                    reverse=True)[:k]
    parts = []
    for n in ranked:
        label = n["type"]
        func = n.get("extra_info", {}).get("Function")
        if func:
            label += f" ({func})"
        parts.append(f"{label} {100 * float(n['timing']) / total:.0f}%")
    return "; ".join(parts)


def profile_statement(con, statement: str, profile_path: Path) -> dict:
    """Run one statement under JSON profiling; return its profile dict."""
    profile_path.unlink(missing_ok=True)
    con.sql("SET enable_profiling = 'json'")
    con.sql(f"SET profiling_output = {sql_literal(profile_path)}")
    started = time.perf_counter()
    try:
        con.sql(statement)
        wall = time.perf_counter() - started
        if not profile_path.exists():
            raise ProfileError("DuckDB wrote no profile")
        profile = json.loads(profile_path.read_text())
    finally:
        con.sql("PRAGMA disable_profiling")
    profile["wall_s"] = wall
    return profile


def pipeline_row(name, builder, profile, rows_out, settings) -> dict:
    q, sysinfo = profile.get("query", {}), profile.get("system", {})
    io = profile.get("io", {})
    return {
        "kind": "duckdb", "name": name, "builder": builder,
        "wall_s": round(profile["wall_s"], 3),
        "duckdb_s": round(float(q.get("total_time", float("nan"))), 3),
        "cpu_s": round(float(q.get("cpu_time", float("nan"))), 3),
        "rows_scanned": int(q.get("total_rows_scanned", 0)),
        "row_groups_scanned": int(q.get("total_row_groups_scanned", 0)),
        "row_groups_total": int(q.get("total_row_groups_to_scan", 0)),
        "bytes_read_mb": round(float(io.get("total_bytes_read", 0)) / MB, 1),
        "peak_memory_mb": round(
            float(sysinfo.get("peak_buffer_memory", 0)) / MB, 1
        ),
        "spill_mb": round(float(sysinfo.get("peak_temp_dir_size", 0)) / MB, 1),
        "rows_out": int(rows_out),
        "threads": settings["threads"],
        "memory_limit": settings["memory_limit"],
        "top_operators": top_operators(profile),
    }


def profile_pipeline(db_path, agg_dir, aggregates, sample_size,
                     memory_limit, threads, log=print) -> dict:
    """Profile every planned query on the read-only catalog."""
    ba.raise_open_file_limit()
    work = Path(tempfile.mkdtemp(prefix="urbanpulse_profile_"))
    rows = []
    try:
        con = ba.connect(Path(db_path), memory_limit, threads,
                         work / "spill")
        try:
            threads_now, limit_now = con.sql(
                "SELECT current_setting('threads'), "
                "current_setting('memory_limit')"
            ).fetchall()[0]
            settings = {"threads": int(threads_now),
                        "memory_limit": str(limit_now)}
            ctx = ba.Context(out_dir=Path(agg_dir))
            trips = con.sql(
                f"SELECT count(*) FROM {ctx.trips_view}"
            ).fetchall()[0][0]
            for name, builder, statement, table in plan(
                con, ctx, aggregates, sample_size
            ):
                profile = profile_statement(con, statement,
                                            work / "profile.json")
                (n,) = con.sql(f"SELECT count(*) FROM {table}").fetchall()[0]
                con.sql(f"DROP TABLE IF EXISTS {table}")
                rows.append(pipeline_row(name, builder, profile, n, settings))
                log(f"  {name:<28}{rows[-1]['wall_s']:>8.2f} s", flush=True)
        finally:
            con.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"rows": rows, "settings": settings, "trips": int(trips),
            "work_dir": work}


# ------------------------------------------------------------ app loading
def profile_app(root: Path = REPO_ROOT, repeats: int = WARM_REPEATS) -> list:
    """Cold and warm (cached) time of every app/data.py loader."""
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import streamlit as st

    from app import data

    logging.getLogger("streamlit").setLevel(logging.ERROR)
    rows = []
    st.cache_data.clear()
    try:
        for name, loader in data.LOADERS.items():
            path = Path(root) / data.SOURCES[name].relpath
            started = time.perf_counter()
            loader(root)
            cold = time.perf_counter() - started
            warm = []
            for _ in range(repeats):
                started = time.perf_counter()
                loader(root)
                warm.append(time.perf_counter() - started)
            rows.append(app_row(name, data.SOURCES[name].relpath,
                                path.stat().st_size, cold, warm))
        st.cache_data.clear()
        started = time.perf_counter()
        problems = data.check_all(root)
        cold = time.perf_counter() - started
        warm = []
        for _ in range(repeats):
            started = time.perf_counter()
            data.check_all(root)
            warm.append(time.perf_counter() - started)
        if problems:
            raise ProfileError(f"app inputs fail check_all: {problems[0]}")
        size = sum(r["size_kb"] for r in rows) * 1024
        rows.append(app_row("all sources (check_all)", "", size, cold, warm))
    finally:
        st.cache_data.clear()
    return rows


def app_row(name, relpath, size_bytes, cold, warm) -> dict:
    return {
        "kind": "app_loader", "name": name, "file": relpath,
        "size_kb": round(size_bytes / 1024, 1),
        "cold_ms": round(1000 * cold, 1),
        "warm_ms": round(1000 * statistics.median(warm), 3),
    }


# ---------------------------------------------------------------- outputs
def to_markdown(result: dict) -> str:
    s = result["settings"]
    lines = [
        "# DuckDB query and app load profile (Week 7)",
        "",
        f"Generated {result['generated_at']} by "
        "`python -m src.profiling.profile_queries` on "
        f"{result['machine']}; DuckDB {duckdb.__version__}, "
        f"{s['threads']} threads, memory limit {s['memory_limit']}. "
        f"Catalog: `{result['db']}` opened read-only "
        f"({result['trips']:,} validated trips).",
        "",
        "## Pipeline queries (DuckDB JSON profiling)",
        "",
        "| Query | Builder | Wall (s) | DuckDB (s) | CPU (s) "
        "| Rows scanned | Row groups | Read (MB) | Peak memory (MB) "
        "| Spill (MB) | Rows out | Top operators (share of operator time) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in result["pipeline"]:
        lines.append(
            f"| {r['name']} | `{r['builder']}` | {r['wall_s']:.2f} "
            f"| {r['duckdb_s']:.2f} | {r['cpu_s']:.2f} "
            f"| {r['rows_scanned']:,} "
            f"| {r['row_groups_scanned']:,} / {r['row_groups_total']:,} "
            f"| {r['bytes_read_mb']:,.1f} | {r['peak_memory_mb']:,.1f} "
            f"| {r['spill_mb']:,.1f} | {r['rows_out']:,} "
            f"| {r['top_operators']} |"
        )
    lines += [
        "",
        "Each query is the real builder's SQL, run once as CREATE TEMP "
        "TABLE ... AS on the read-only catalog, so results stay in DuckDB: "
        "times exclude writing Parquet (build_aggregates adds COPY ... TO) "
        "and copying rows into Python. Wall = Python perf_counter around "
        "the statement; DuckDB and CPU = the profile's query total_time "
        "and cpu_time (CPU sums all threads). Aggregates profiled: the "
        "longest recorded builds in data/aggregates/_manifest.json. The "
        "spill directory and profile file were in a system temp folder, "
        "removed afterwards.",
        "",
        "## App data loading (app/data.py, @st.cache_data)",
        "",
        "| Source | File | Size (KB) | Cold (ms) | Warm (ms) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in result["app"]:
        file = f"`{r['file']}`" if r["file"] else ""
        lines.append(
            f"| {r['name']} | {file} | {r['size_kb']:,.1f} "
            f"| {r['cold_ms']:,.1f} | {r['warm_ms']:,.3f} |"
        )
    lines += [
        "",
        "Cold = first call in the process after st.cache_data.clear(): "
        "it reads and checks the file and includes first-use costs (disk "
        f"read, library warm-up). Warm = median of {result['repeats']} "
        "cached calls. The check_all row clears the cache again and loads "
        "all sources once more, with the files already in the OS file "
        "cache, which is closer to a Streamlit server restart. Measured "
        "outside a Streamlit server, over the committed inputs.",
    ]
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_outputs(result: dict, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(result["pipeline"] + result["app"], columns=COLUMNS)
    paths = {"csv": out_dir / CSV_NAME, "md": out_dir / MD_NAME}
    _atomic_write(paths["csv"], frame.to_csv(index=False, lineterminator="\n"))
    _atomic_write(paths["md"], to_markdown(result))
    return paths


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def run(db_path=DEFAULT_DB_PATH, agg_dir=ba.DEFAULT_OUT_DIR,
        app_root=REPO_ROOT, aggregates=None, sample_size=an.SAMPLE_SIZE,
        memory_limit="4GB", threads=None, repeats=WARM_REPEATS,
        log=print) -> dict:
    started = time.perf_counter()
    names = list(aggregates) if aggregates else heaviest_aggregates(agg_dir)
    unknown = sorted(set(names) - set(ba.BY_NAME))
    if unknown:
        raise ProfileError(f"unknown aggregates {unknown}")
    log("DuckDB queries:", flush=True)
    pipe = profile_pipeline(db_path, agg_dir, names, sample_size,
                            memory_limit, threads, log)
    log("App loaders ...", flush=True)
    app_rows = profile_app(app_root, repeats)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "machine": f"{platform.platform(terse=True)}, "
                   f"{os.cpu_count()} CPU cores",
        "db": _relative(db_path),
        "trips": pipe["trips"],
        "settings": pipe["settings"],
        "pipeline": pipe["rows"],
        "app": app_rows,
        "repeats": repeats,
        "work_dir": pipe["work_dir"],
        "seconds": round(time.perf_counter() - started, 1),
    }


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m src.profiling.profile_queries",
                                description=__doc__.splitlines()[0])
    p.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--agg-dir", type=Path, default=ba.DEFAULT_OUT_DIR)
    p.add_argument("--app-root", type=Path, default=REPO_ROOT)
    p.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    p.add_argument("--aggregates", nargs="+", metavar="NAME",
                   help="aggregates to profile (default: 3 slowest builds)")
    p.add_argument("--sample-size", type=int, default=an.SAMPLE_SIZE)
    p.add_argument("--memory-limit", default="4GB")
    p.add_argument("--threads", type=int)
    p.add_argument("--repeats", type=int, default=WARM_REPEATS)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        result = run(
            args.db_path.resolve(), args.agg_dir.resolve(),
            args.app_root.resolve(), args.aggregates, args.sample_size,
            args.memory_limit, args.threads, args.repeats,
        )
    except (ProfileError, FileNotFoundError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    paths = write_outputs(result, args.out_dir.resolve())
    print(to_markdown(result))
    print(f"Wrote {_relative(paths['csv'])} and {_relative(paths['md'])} "
          f"in {result['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
