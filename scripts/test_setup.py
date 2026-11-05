"""Week 1 verification: query remote TLC Parquet + zone lookup with DuckDB.

Run from the project root:  python -m scripts.test_setup
"""
import sys
import time

import duckdb
import polars as pl

from src.utils.config import (
    DATASETS,
    TLC_BASE_URL,
    ZONE_LOOKUP_URL,
    study_months,
    trip_url,
)

con = duckdb.connect()


def one(query: str) -> tuple:
    """Run a query and return its first row (DuckDB 2.0-safe)."""
    return con.sql(query).fetchall()[0]


def frame(query: str) -> pl.DataFrame:
    """Run a query and return the result as a Polars DataFrame."""
    return con.sql(query).pl()


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> int:
    if TLC_BASE_URL.startswith("http"):
        con.sql("INSTALL httpfs")
        con.sql("LOAD httpfs")
    print(f"DuckDB {duckdb.__version__} | source: {TLC_BASE_URL}")
    failures = []

    header("1. Taxi Zone Lookup CSV")
    zones = frame(f"SELECT * FROM read_csv_auto('{ZONE_LOOKUP_URL}')")
    print(f"rows={zones.height}  columns={zones.columns}")
    print(zones.head(5))
    if zones.height < 260:
        failures.append("zone lookup has fewer rows than expected (~265)")

    sample_month = study_months()[0]
    header(f"2. Trip Parquet schema + sample records ({sample_month})")
    for name, meta in DATASETS.items():
        src = f"read_parquet('{trip_url(name, sample_month)}')"
        pc = meta["pickup_col"]
        t0 = time.perf_counter()
        try:
            cols = con.sql(f"DESCRIBE SELECT * FROM {src}").fetchall()
            (n_rows,) = one(f"SELECT COUNT(*) FROM {src}")
            lo, hi = one(f"SELECT MIN({pc}), MAX({pc}) FROM {src}")
            sample = frame(f"SELECT * FROM {src} LIMIT 3")
        except duckdb.Error as exc:
            failures.append(f"{name}: {exc}")
            print(f"[FAIL] {name}: {exc}")
            continue
        print(f"\n[{name}] rows={n_rows:,}  columns={len(cols)}  "
              f"pickup range={lo} -> {hi}  ({time.perf_counter() - t0:.1f}s)")
        print("schema:", ", ".join(f"{c[0]}:{c[1]}" for c in cols))
        print(sample)

    header("3. Join test: top 5 yellow pickup zones")
    try:
        print(frame(f"""
            SELECT z.Borough, z.Zone, COUNT(*) AS trips
            FROM read_parquet('{trip_url("yellow", sample_month)}') t
            JOIN read_csv_auto('{ZONE_LOOKUP_URL}') z
              ON t.PULocationID = z.LocationID
            GROUP BY ALL ORDER BY trips DESC LIMIT 5
        """))
    except duckdb.Error as exc:
        failures.append(f"join test: {exc}")
        print(f"[FAIL] join test: {exc}")

    header("4. Study window availability (reads Parquet footers only)")
    months = study_months()
    grand_total = 0
    for name in DATASETS:
        total, missing = 0, []
        for month in months:
            try:
                (n,) = one(f"SELECT COUNT(*) FROM read_parquet('{trip_url(name, month)}')")
                total += n
            except duckdb.Error:
                missing.append(month)
        grand_total += total
        status = "OK" if not missing else f"MISSING {missing}"
        print(f"{name:<7} {len(months) - len(missing):>2}/{len(months)} months  "
              f"rows={total:>13,}  {status}")
        if missing:
            failures.append(f"{name} missing months: {missing}")
    print(f"{'TOTAL':<7} {'':>13}  rows={grand_total:>13,}")

    header("RESULT")
    if failures:
        for f in failures:
            print(f"[FAIL] {f}")
        return 1
    print("[PASS] Environment can query TLC Parquet + zone lookup via DuckDB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
