"""Build the model-ready Parquet feature store (Week 4, Step 2).

Features are computed once in DuckDB over the continuous zone x hour
panel (window functions partitioned by zone, ordered by hour), then the
rows are split by time. Lags in validation and test may reach back into
earlier periods, which is legitimate for 1-hour-ahead forecasting: every
feature of hour t uses only target values from hours <= t - 1.

Features (ordered as in ``FEATURE_COLUMNS`` and the manifest):
    lags        lag_{1,2,3,24,48,168}h of total_trips             int32
    rolling     roll_{mean,std}_{3,24,168}h over hours t-w..t-1   float32
                (shift before rolling; sample std, ddof = 1)
    calendar    hour 0-23, day_of_week 0 = Mon .. 6 = Sun, month,
                is_weekend, is_holiday (US federal holidays 2025)   int32
    zone        zone_id, borough_code, service_zone_code, is_cbd    int32
No CBD fee-period feature: the fee began 2025-01-05, inside the dropped
168-hour warm-up, so it would be constant in every split.

Outputs (local, rebuildable, git-ignored):
    data/features/{train,validation,test}.parquet
    data/features/_manifest.json  (split boundaries, ordered feature
                                    columns, dtypes, category codes)

Run from the repo root after build_panel:
    python -m src.features.build_features
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from src.eda.build_aggregates import (
    HOLIDAYS_2025,
    raise_open_file_limit,
    sha256,
)
from src.features.build_panel import (
    DEFAULT_OUTPUT_DIR as DEFAULT_PANEL_DIR,
    MANIFEST_FILENAME as PANEL_MANIFEST,
    N_ROWS,
    N_ZONES,
    PANEL_FILENAME,
    ZONE_MAX,
    ZONE_MIN,
)
from src.models.metrics import (
    DST_FLAG,
    FEATURES_DIR,
    MAPE_NOTE,
    PROTOCOL,
    SPLITS,
    TARGET,
    WARMUP_HOURS,
    split_hours,
    split_path,
)
from src.processing.clean import REPO_ROOT, sql_literal, write_json

DEFAULT_ZONES_PATH = REPO_ROOT / "data" / "aggregates" / "zones.parquet"
MANIFEST_FILENAME = "_manifest.json"
FEATURES_TABLE = "feature_rows"
EXPECTED_CBD_ZONES = 38

LAGS = (1, 2, 3, 24, 48, 168)
WINDOWS = (3, 24, 168)

LAG_FEATURES = [f"lag_{h}h" for h in LAGS]
ROLLING_FEATURES = [
    f"roll_{stat}_{w}h" for w in WINDOWS for stat in ("mean", "std")
]
CALENDAR_FEATURES = [
    "hour", "day_of_week", "month", "is_weekend", "is_holiday",
]
ZONE_FEATURES = ["zone_id", "borough_code", "service_zone_code", "is_cbd"]
FEATURE_COLUMNS = (
    LAG_FEATURES + ROLLING_FEATURES + CALENDAR_FEATURES + ZONE_FEATURES
)
CATEGORICAL_FEATURES = [
    "hour", "day_of_week", "month",
    "zone_id", "borough_code", "service_zone_code",
]
STORE_COLUMNS = ["zone_id", "pickup_hour", TARGET, DST_FLAG] + [
    c for c in FEATURE_COLUMNS if c != "zone_id"
]
COLUMN_TYPES = {
    "zone_id": "INTEGER",
    "pickup_hour": "TIMESTAMP",
    TARGET: "INTEGER",
    DST_FLAG: "BOOLEAN",
    **{c: "INTEGER" for c in LAG_FEATURES},
    **{c: "FLOAT" for c in ROLLING_FEATURES},
    **{c: "INTEGER" for c in CALENDAR_FEATURES},
    **{c: "INTEGER" for c in ZONE_FEATURES},
}


class FeatureBuildError(RuntimeError):
    """Raised when inputs or outputs fail a feature-store check."""


def check_panel(panel_dir: Path) -> dict:
    """Require a reconciled panel whose file still matches its manifest."""
    manifest_path = panel_dir / PANEL_MANIFEST
    panel_path = panel_dir / PANEL_FILENAME
    if not (manifest_path.exists() and panel_path.exists()):
        raise FeatureBuildError(
            f"{panel_dir} has no panel; run python -m "
            "src.features.build_panel"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest["reconciliation"]["status"] != "PASS":
        raise FeatureBuildError("panel manifest status is not PASS")
    if manifest["panel"]["rows"] != N_ROWS:
        raise FeatureBuildError(
            f"panel has {manifest['panel']['rows']:,} rows, expected "
            f"{N_ROWS:,}"
        )
    digest = sha256(panel_path)
    if digest != manifest["panel"]["sha256"]:
        raise FeatureBuildError(
            "panel file changed since it was reconciled; rebuild it"
        )
    return {"path": panel_path, "sha256": digest}


def zone_codes(con: duckdb.DuckDBPyConnection, zones_path: Path) -> dict:
    """Deterministic integer codes for borough and service_zone."""
    if not zones_path.exists():
        raise FeatureBuildError(
            f"{zones_path} not found; run python -m src.eda.zones"
        )
    rows = con.sql(
        "SELECT CAST(LocationID AS INTEGER), borough, service_zone, "
        "coalesce(is_cbd, false) "
        f"FROM read_parquet({sql_literal(zones_path)}) "
        f"WHERE LocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}"
    ).fetchall()
    ids = {r[0] for r in rows}
    if len(rows) != N_ZONES or ids != set(range(ZONE_MIN, ZONE_MAX + 1)):
        raise FeatureBuildError(
            f"zones.parquet has {len(rows)} rows / {len(ids)} distinct ids "
            f"in {ZONE_MIN}-{ZONE_MAX}; expected {N_ZONES}"
        )
    if any(r[1] is None or r[2] is None for r in rows):
        raise FeatureBuildError("zones 1-263 need borough and service_zone")
    n_cbd = sum(bool(r[3]) for r in rows)
    if n_cbd != EXPECTED_CBD_ZONES:
        raise FeatureBuildError(
            f"{n_cbd} CBD zones, expected {EXPECTED_CBD_ZONES}"
        )
    return {
        "borough_code": {
            v: i for i, v in enumerate(sorted({r[1] for r in rows}))
        },
        "service_zone_code": {
            v: i for i, v in enumerate(sorted({r[2] for r in rows}))
        },
    }


def _case(column: str, mapping: dict) -> str:
    whens = " ".join(
        f"WHEN {sql_literal(k)} THEN {v}" for k, v in mapping.items()
    )
    return f"CAST(CASE {column} {whens} END AS INTEGER)"


def features_sql(panel_path: Path, zones_path: Path, codes: dict) -> str:
    lags = ",\n    ".join(
        f"CAST(lag(p.{TARGET}, {h}) OVER w AS INTEGER) AS lag_{h}h"
        for h in LAGS
    )
    rolls = ",\n    ".join(
        f"CAST(CASE WHEN count(p.{TARGET}) OVER r{w} = {w} "
        f"THEN {fn}(p.{TARGET}) OVER r{w} END AS FLOAT) AS roll_{stat}_{w}h"
        for w in WINDOWS
        for stat, fn in (("mean", "avg"), ("std", "stddev_samp"))
    )
    windows = ",\n       ".join(
        f"r{w} AS (PARTITION BY p.zone_id ORDER BY p.pickup_hour "
        f"ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING)"
        for w in WINDOWS
    )
    holidays = ", ".join(f"DATE '{d}'" for d in sorted(HOLIDAYS_2025))
    return f"""
CREATE OR REPLACE TEMP TABLE {FEATURES_TABLE} AS
SELECT
    p.zone_id,
    p.pickup_hour,
    p.{TARGET},
    p.{DST_FLAG},
    {lags},
    {rolls},
    CAST(hour(p.pickup_hour) AS INTEGER) AS hour,
    CAST(isodow(p.pickup_hour) - 1 AS INTEGER) AS day_of_week,
    CAST(month(p.pickup_hour) AS INTEGER) AS month,
    CAST(isodow(p.pickup_hour) >= 6 AS INTEGER) AS is_weekend,
    CAST(CAST(p.pickup_hour AS DATE) IN ({holidays}) AS INTEGER)
        AS is_holiday,
    {_case("z.borough", codes["borough_code"])} AS borough_code,
    {_case("z.service_zone", codes["service_zone_code"])}
        AS service_zone_code,
    CAST(coalesce(z.is_cbd, false) AS INTEGER) AS is_cbd
FROM read_parquet({sql_literal(panel_path)}) AS p
JOIN read_parquet({sql_literal(zones_path)}) AS z
    ON CAST(z.LocationID AS INTEGER) = p.zone_id
WINDOW w AS (PARTITION BY p.zone_id ORDER BY p.pickup_hour),
       {windows}
"""


def _split_where(split: str) -> str:
    start, end = SPLITS[split]
    return (
        f"pickup_hour >= TIMESTAMP '{start:%Y-%m-%d %H:%M:%S}' "
        f"AND pickup_hour < TIMESTAMP '{end:%Y-%m-%d %H:%M:%S}'"
    )


def split_stats(con: duckdb.DuckDBPyConnection, path: Path) -> dict:
    rel = f"read_parquet({sql_literal(path)})"
    any_null = " OR ".join(f"{c} IS NULL" for c in STORE_COLUMNS)
    row = con.sql(
        "SELECT count(*), count(DISTINCT zone_id), "
        "count(DISTINCT pickup_hour), "
        "CAST(min(pickup_hour) AS VARCHAR), "
        "CAST(max(pickup_hour) AS VARCHAR), "
        f"count_if({any_null}), count_if(coalesce({DST_FLAG}, false)), "
        f"count_if(coalesce({TARGET} = 0, false)), sum({TARGET}) "
        f"FROM {rel}"
    ).fetchall()[0]
    keys = (
        "rows", "zones", "hours", "first_hour", "last_hour", "null_rows",
        "dst_rows", "zero_target_rows", "target_sum",
    )
    stats = {k: (v if isinstance(v, str) else int(v or 0))
             for k, v in zip(keys, row)}
    described = con.sql(f"DESCRIBE SELECT * FROM {rel}").fetchall()
    stats["columns"] = {r[0]: r[1] for r in described}
    return stats


def _split_failures(split: str, stats: dict) -> list[str]:
    start, end = SPLITS[split]
    want = {
        "rows": split_hours(split) * N_ZONES,
        "zones": N_ZONES,
        "hours": split_hours(split),
        "null_rows": 0,
        "first_hour": f"{start:%Y-%m-%d %H:%M:%S}",
    }
    failures = [
        f"{split}: {k} = {stats[k]}, expected {v}"
        for k, v in want.items() if stats[k] != v
    ]
    if stats["last_hour"] >= f"{end:%Y-%m-%d %H:%M:%S}":
        failures.append(f"{split}: last hour {stats['last_hour']} leaks")
    if list(stats["columns"].items()) != list(
        {c: COLUMN_TYPES[c] for c in STORE_COLUMNS}.items()
    ):
        failures.append(f"{split}: schema {stats['columns']}")
    return failures


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_features(
    panel_dir: Path = DEFAULT_PANEL_DIR,
    zones_path: Path = DEFAULT_ZONES_PATH,
    output_dir: Path = FEATURES_DIR,
) -> dict:
    """Compute, check and atomically publish all three splits."""
    started = time.perf_counter()
    panel_dir, output_dir = Path(panel_dir), Path(output_dir)
    zones_path = Path(zones_path)
    panel = check_panel(panel_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = {s: split_path(s, output_dir).with_suffix(".parquet.tmp")
           for s in SPLITS}
    con = duckdb.connect()
    try:
        codes = zone_codes(con, zones_path)
        con.sql(features_sql(panel["path"], zones_path, codes))
        (n,) = con.sql(f"SELECT count(*) FROM {FEATURES_TABLE}").fetchall()[0]
        if n != N_ROWS:
            raise FeatureBuildError(f"feature rows {n:,} != {N_ROWS:,}")
        stats, failures = {}, []
        for split in SPLITS:
            con.sql(
                f"COPY (SELECT {', '.join(STORE_COLUMNS)} "
                f"FROM {FEATURES_TABLE} WHERE {_split_where(split)} "
                "ORDER BY pickup_hour, zone_id) "
                f"TO {sql_literal(tmp[split])} "
                "(FORMAT parquet, COMPRESSION zstd)"
            )
            stats[split] = split_stats(con, tmp[split])
            failures += _split_failures(split, stats[split])
        if failures:
            raise FeatureBuildError("; ".join(failures))
        for split in SPLITS:
            os.replace(tmp[split], split_path(split, output_dir))
    finally:
        for path in tmp.values():
            path.unlink(missing_ok=True)
        con.close()

    splits = {}
    for split, (start, end) in SPLITS.items():
        path = split_path(split, output_dir)
        s = stats[split]
        splits[split] = {
            "path": _relative(path),
            "start": f"{start:%Y-%m-%d %H:%M:%S}",
            "end_exclusive": f"{end:%Y-%m-%d %H:%M:%S}",
            "hours": s["hours"],
            "rows": s["rows"],
            "dst_rows": s["dst_rows"],
            "zero_target_share": round(s["zero_target_rows"] / s["rows"], 6),
            "target_sum": s["target_sum"],
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    manifest = {
        "name": "feature_store",
        "built_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "build_seconds": round(time.perf_counter() - started, 1),
        "inputs": {
            "panel": _relative(panel["path"]),
            "panel_sha256": panel["sha256"],
            "zones": _relative(zones_path),
            "zones_sha256": sha256(zones_path),
        },
        "target": TARGET,
        "horizon_hours": 1,
        "key_columns": ["zone_id", "pickup_hour"],
        "dst_flag": DST_FLAG,
        "store_columns": STORE_COLUMNS,
        "feature_columns": FEATURE_COLUMNS,
        "feature_groups": {
            "lag": LAG_FEATURES,
            "rolling": ROLLING_FEATURES,
            "calendar": CALENDAR_FEATURES,
            "zone": ZONE_FEATURES,
        },
        "categorical_features": CATEGORICAL_FEATURES,
        "column_types": {c: COLUMN_TYPES[c] for c in STORE_COLUMNS},
        "category_codes": codes,
        "definitions": {
            "lag_kh": f"{TARGET} of the same zone k hours earlier",
            "roll_stat_wh": (
                "mean / sample std (ddof = 1) of the same zone's "
                f"{TARGET} over hours t-w .. t-1 (current hour excluded)"
            ),
            "day_of_week": "0 = Monday .. 6 = Sunday",
            "is_weekend": "Saturday or Sunday",
            "is_holiday": "US federal holiday 2025 (HOLIDAYS_2025)",
            "time_basis": "naive TLC local clock time",
        },
        "holidays": [str(d) for d in sorted(HOLIDAYS_2025)],
        "warmup_hours": WARMUP_HOURS,
        "splits": splits,
        "protocol": PROTOCOL,
        "mape_note": MAPE_NOTE,
    }
    write_json(output_dir / MANIFEST_FILENAME, manifest)
    return manifest


def format_summary(manifest: dict) -> str:
    lines = [
        f"Feature store: {len(manifest['feature_columns'])} features, "
        f"target {manifest['target']}, built in "
        f"{manifest['build_seconds']} s",
        "",
        f"{'split':<11}{'start':>21}{'end (excl.)':>21}"
        f"{'hours':>7}{'rows':>12}{'dst':>5}{'zero %':>8}{'MiB':>7}",
    ]
    for name, s in manifest["splits"].items():
        lines.append(
            f"{name:<11}{s['start']:>21}{s['end_exclusive']:>21}"
            f"{s['hours']:>7,}{s['rows']:>12,}{s['dst_rows']:>5}"
            f"{100 * s['zero_target_share']:>8.2f}"
            f"{s['bytes'] / 2**20:>7.1f}"
        )
    lines += ["", "Features: " + ", ".join(manifest["feature_columns"])]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL_DIR)
    parser.add_argument(
        "--zones-path", type=Path, default=DEFAULT_ZONES_PATH
    )
    parser.add_argument("--output-dir", type=Path, default=FEATURES_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raise_open_file_limit()
    try:
        manifest = build_features(
            args.panel_dir.resolve(),
            args.zones_path.resolve(),
            args.output_dir.resolve(),
        )
    except FeatureBuildError as exc:
        print(f"[FAIL] feature store not published: {exc}", file=sys.stderr)
        return 1
    print(format_summary(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
