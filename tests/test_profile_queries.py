"""Tests for src/profiling/profile_queries.py on a tiny synthetic catalog.

The catalog is the nine-trip Parquet layer of tests/test_build_aggregates
(a ``trips`` view over hive-partitioned files, like the real catalog); the
app inputs are the synthetic repository of tests/test_app_data.
"""

from __future__ import annotations

import json

import duckdb
import pandas as pd
import pytest

from app import data
from src.eda import build_aggregates as ba
from src.eda.build_aggregates import sha256
from src.profiling import profile_queries as pq
from tests.test_app_data import root  # noqa: F401  (fixture)
from tests.test_build_aggregates import write_catalog, write_zones

AGGREGATES = ["volume_daily", "zone_stats"]
SAMPLE = 2


def quiet(*args, **kwargs):
    pass


@pytest.fixture
def catalog(tmp_path):
    db = write_catalog(tmp_path)
    agg = tmp_path / "data" / "aggregates"
    write_zones(agg)
    return db, agg


@pytest.fixture
def result(catalog, root):  # noqa: F811
    db, agg = catalog
    return pq.run(db, agg, root, aggregates=AGGREGATES, sample_size=SAMPLE,
                  memory_limit="256MB", threads=2, repeats=2, log=quiet)


def fingerprint(paths):
    return {p.name: sha256(p) for p in paths if p.is_file()}


def test_heaviest_aggregates_from_manifest(tmp_path):
    assert pq.heaviest_aggregates(tmp_path) == list(pq.FALLBACK_AGGREGATES)
    tables = {"od_flows": 9.0, "zone_hourly": 30.5, "quantiles": 12.0,
              "histograms": 3.0, "not_a_table": 99.0}
    (tmp_path / ba.MANIFEST_NAME).write_text(json.dumps({
        "tables": {k: {"seconds": v} for k, v in tables.items()},
    }))
    assert pq.heaviest_aggregates(tmp_path) == [
        "zone_hourly", "quantiles", "od_flows",
    ]
    assert pq.heaviest_aggregates(tmp_path, k=1) == ["zone_hourly"]


def test_profile_statement_reads_duckdb_profile(catalog, tmp_path):
    db, _ = catalog
    con = ba.connect(db, "256MB", 2, tmp_path / "spill")
    path = tmp_path / "profile.json"
    try:
        profile = pq.profile_statement(
            con, pq.sink("SELECT service_type, count(*) FROM trips "
                         "GROUP BY service_type"), path,
        )
        assert profile["query"]["total_rows_scanned"] == 9
        assert profile["wall_s"] > 0
        top = pq.top_operators(profile)
        assert "TABLE_SCAN (READ_PARQUET)" in top and top.count("%") <= 3
        path.unlink()
        con.sql("SELECT 1").fetchall()
        assert not path.exists()
    finally:
        con.close()


def test_run_profiles_every_planned_query(catalog, result):
    names = [r["name"] for r in result["pipeline"]]
    assert names == [
        "trips count", "trips by service",
        *(f"aggregate {a}" for a in AGGREGATES),
        "panel counts", "hash sample",
    ]
    by_name = {r["name"]: r for r in result["pipeline"]}
    assert by_name["trips by service"]["rows_scanned"] == 9
    assert by_name["trips by service"]["rows_out"] == 3
    db, agg = catalog
    ctx = ba.Context(out_dir=agg)
    with duckdb.connect(str(db), read_only=True) as con:
        want = con.sql(
            f"SELECT count(*) FROM ({ba.BY_NAME['zone_stats'].query(ctx)})"
        ).fetchall()[0][0]
        per_service = con.sql(
            "SELECT count(*) FROM trips GROUP BY service_type"
        ).fetchall()
    assert by_name["aggregate zone_stats"]["rows_out"] == want
    assert by_name["hash sample"]["rows_out"] == sum(
        min(SAMPLE, n) for (n,) in per_service
    )
    assert result["trips"] == 9
    for r in result["pipeline"]:
        assert r["threads"] == 2 and r["wall_s"] >= 0
        assert r["top_operators"]


def test_run_is_read_only_and_cleans_up(catalog, root, tmp_path):  # noqa: F811
    db, agg = catalog
    trips = list((tmp_path / "data" / "processed" / "trips").rglob("*"))
    before = (fingerprint([db]), fingerprint(agg.iterdir()),
              fingerprint(trips))
    out = pq.run(db, agg, root, aggregates=AGGREGATES, sample_size=SAMPLE,
                 memory_limit="256MB", threads=2, repeats=1, log=quiet)
    assert (fingerprint([db]), fingerprint(agg.iterdir()),
            fingerprint(trips)) == before
    assert not out["work_dir"].exists()
    with duckdb.connect(str(db), read_only=True) as con:
        tables = con.sql("SELECT table_name FROM duckdb_tables()").fetchall()
    assert tables == []


def test_app_loader_timings(result):
    names = [r["name"] for r in result["app"]]
    assert names == [*data.LOADERS, "all sources (check_all)"]
    for r in result["app"]:
        assert r["kind"] == "app_loader"
        assert r["cold_ms"] > 0 and r["warm_ms"] >= 0
        assert r["size_kb"] > 0
    files = {r["name"]: r["file"] for r in result["app"]}
    assert files["forecast_test"] == data.SOURCES["forecast_test"].relpath


def test_write_outputs(result, tmp_path):
    paths = pq.write_outputs(result, tmp_path / "tables")
    frame = pd.read_csv(paths["csv"])
    assert list(frame.columns) == pq.COLUMNS
    assert frame["kind"].value_counts().to_dict() == {
        "app_loader": len(data.LOADERS) + 1,
        "duckdb": 4 + len(AGGREGATES),
    }
    md = paths["md"].read_text()
    assert "## Pipeline queries (DuckDB JSON profiling)" in md
    assert "| aggregate zone_stats | `build_aggregates.q_zone_stats` |" in md
    assert "## App data loading (app/data.py, @st.cache_data)" in md
    assert md.endswith("\n") and not md.endswith("\n\n")
    assert sorted(p.name for p in (tmp_path / "tables").iterdir()) == [
        pq.CSV_NAME, pq.MD_NAME,
    ]


def test_main_and_failures(catalog, root, tmp_path, capsys):  # noqa: F811
    db, agg = catalog
    out = tmp_path / "out"
    args = ["--db-path", str(db), "--agg-dir", str(agg),
            "--app-root", str(root), "--out-dir", str(out),
            "--aggregates", *AGGREGATES, "--sample-size", str(SAMPLE),
            "--memory-limit", "256MB", "--threads", "2", "--repeats", "1"]
    assert pq.main(args) == 0
    assert "DuckDB query and app load profile" in capsys.readouterr().out
    assert (out / pq.CSV_NAME).is_file() and (out / pq.MD_NAME).is_file()
    missing = ["--db-path", str(tmp_path / "none.duckdb")] + args[2:]
    assert pq.main(missing) == 1
    assert "[FAIL]" in capsys.readouterr().err
    with pytest.raises(pq.ProfileError, match="unknown"):
        pq.run(db, agg, root, aggregates=["nope"], log=quiet)
