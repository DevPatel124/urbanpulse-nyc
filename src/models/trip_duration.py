"""Trip-duration regression from pre-trip information (Week 5, Step 4).

Sample: deterministic hash sample of SAMPLE_SIZE validated trips with
pickup inside the modelling window (metrics.SPLITS, 2025-01-08 to
2026-01-01): rows whose hash(trip key) falls in a fraction of the hash
buckets (pre-filter), then ORDER BY hash LIMIT. Trips are split by
pickup time with the same boundaries as the demand models.

Features, all known when the trip is requested (no trip_distance, fare,
drop-off time or month):
    pickup_zone_id, dropoff_zone_id      categorical (1-265)
    pickup_borough, dropoff_borough      categorical codes
    pickup_cbd, dropoff_cbd, same_zone   0/1
    centroid_distance_mi                 Haversine distance between the
                                         zones' polygon centroids
                                         (NaN for zone 265, which has no
                                         polygon)
    hour, day_of_week                    categorical (pickup clock time)
    is_holiday                           US federal holiday 2025
    service                              categorical (green, hvfhv,
                                         yellow)

Models: LightGBM (L2 and L1 objectives x the three demand profiles = 6
configurations, early stopping on validation MAE, refit on train +
validation with the early-stopped tree count, test once) vs an OD-median
baseline: median duration per (pickup zone, drop-off zone) from train
for validation scoring and from train + validation for test scoring,
falling back to the global median for unseen pairs. MAE, RMSE, MAPE
(minutes; every duration is > 0).

Outputs:
    models/trip_duration_lightgbm.txt (registered in models/_manifest.json)
    reports/tables/duration_metrics.csv / .md

Run from the repo root:
    python -m src.models.trip_duration
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.eda.build_aggregates import (
    DEFAULT_OUT_DIR as AGG_DIR,
    HOLIDAYS_2025,
    connect,
    raise_open_file_limit,
    sha256,
)
from src.models import anomalies as an
from src.models import baselines as bl
from src.models import train_demand as td
from src.models.metrics import SPLITS, compute_metrics
from src.processing.clean import DEFAULT_DB_PATH, REPO_ROOT, write_json

SAMPLE_SIZE = 500_000
TARGET = "duration_min"
MODEL_NAME = "trip_duration_lightgbm"
MODEL_FILE = "trip_duration_lightgbm.txt"
METRICS_CSV = "duration_metrics.csv"
METRICS_MD = "duration_metrics.md"
ZONES_FILE = "zones.parquet"
GEOJSON_FILE = "taxi_zones.geojson"
SEED = td.SEED
MAX_ROUNDS = 1500
EARLY_STOPPING_ROUNDS = td.EARLY_STOPPING_ROUNDS
EARTH_RADIUS_MI = 3958.7613
SERVICE_CODES = {"green": 0, "hvfhv": 1, "yellow": 2}
OBJECTIVES = {"l2": "regression", "l1": "regression_l1"}
OBJECTIVE_LABEL = {"l2": "L2", "l1": "L1"}
FEATURES = [
    "pickup_zone_id", "dropoff_zone_id", "pickup_borough",
    "dropoff_borough", "pickup_cbd", "dropoff_cbd", "same_zone",
    "centroid_distance_mi", "hour", "day_of_week", "is_holiday", "service",
]
CATEGORICAL = [
    "pickup_zone_id", "dropoff_zone_id", "pickup_borough",
    "dropoff_borough", "hour", "day_of_week", "service",
]
EVAL_SPLITS = ("validation", "test")
REPORT_METRICS = ("MAE", "RMSE", "MAPE")


class DurationError(RuntimeError):
    """Raised when inputs are missing or a check fails."""


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ------------------------------------------------------------------ zones
def haversine_mi(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=np.float64))
        for v in (lat1, lon1, lat2, lon2)
    )
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def zone_table(agg_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Borough, CBD flag and polygon centroid (lat/lon) per LocationID.

    Centroids are computed in NY State Plane feet (EPSG:2263) from
    taxi_zones.geojson and converted to WGS84 for the Haversine formula.
    """
    agg_dir = Path(agg_dir)
    zones_path, geo_path = agg_dir / ZONES_FILE, agg_dir / GEOJSON_FILE
    for path in (zones_path, geo_path):
        if not path.exists():
            raise DurationError(
                f"{path} not found; run python -m src.eda.zones"
            )
    zones = pd.read_parquet(zones_path, columns=[
        "LocationID", "borough", "is_cbd",
    ])
    zones = zones.rename(columns={"LocationID": "zone_id"})
    zones["zone_id"] = zones["zone_id"].astype(int)
    zones["is_cbd"] = zones["is_cbd"].eq(True).astype(int)
    geo = gpd.read_file(geo_path)[["LocationID", "geometry"]]
    points = geo.geometry.to_crs("EPSG:2263").centroid.to_crs("EPSG:4326")
    cent = pd.DataFrame({
        "zone_id": geo["LocationID"].astype(int).to_numpy(),
        "lat": points.y.to_numpy(), "lon": points.x.to_numpy(),
    }).drop_duplicates("zone_id")
    zones = zones.merge(cent, on="zone_id", how="left")
    boroughs = sorted(zones["borough"].fillna("Unknown").unique())
    codes = {b: i for i, b in enumerate(boroughs)}
    zones["borough_code"] = zones["borough"].fillna("Unknown").map(codes)
    return zones, {
        "borough_codes": codes,
        "zones_sha256": sha256(zones_path),
        "geojson_sha256": sha256(geo_path),
        "zones_with_centroid": int(zones["lat"].notna().sum()),
    }


def add_features(trips: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    z = zones.set_index("zone_id")
    out = trips.copy()
    pu, do = out["pickup_zone_id"], out["dropoff_zone_id"]
    unknown = sorted((set(pu) | set(do)) - set(z.index))
    if unknown:
        raise DurationError(f"zones.parquet lacks zones {unknown}")
    out["pickup_borough"] = pu.map(z["borough_code"]).astype(int)
    out["dropoff_borough"] = do.map(z["borough_code"]).astype(int)
    out["pickup_cbd"] = pu.map(z["is_cbd"]).astype(int)
    out["dropoff_cbd"] = do.map(z["is_cbd"]).astype(int)
    out["same_zone"] = (pu == do).astype(int)
    out["centroid_distance_mi"] = haversine_mi(
        pu.map(z["lat"]), pu.map(z["lon"]),
        do.map(z["lat"]), do.map(z["lon"]),
    )
    ts = out["pickup_datetime"]
    out["hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.day_of_week.astype(int)
    out["is_holiday"] = pd.Index(ts.dt.date).isin(
        list(HOLIDAYS_2025)
    ).astype(int)
    out["service"] = out["service_type"].map(SERVICE_CODES)
    if out["service"].isna().any():
        raise DurationError("unknown service_type in sample")
    out["service"] = out["service"].astype(int)
    out["split"] = assign_split(ts)
    return out


def assign_split(ts: pd.Series) -> np.ndarray:
    split = np.full(len(ts), "", dtype=object)
    for name, (start, end) in SPLITS.items():
        split[((ts >= start) & (ts < end)).to_numpy()] = name
    if (split == "").any():
        raise DurationError("sampled trips outside the split window")
    return split


# --------------------------------------------------------------- sampling
def window_sql() -> str:
    start, end = SPLITS["train"][0], SPLITS["test"][1]
    return (
        f"pickup_datetime >= TIMESTAMP '{start:%Y-%m-%d %H:%M:%S}' "
        f"AND pickup_datetime < TIMESTAMP '{end:%Y-%m-%d %H:%M:%S}'"
    )


def sample_sql(buckets: int, sample_size: int,
               trips_view: str = "trips") -> str:
    return f"""
WITH hashed AS (
    SELECT service_type, pickup_datetime, pickup_zone_id, dropoff_zone_id,
           trip_duration_minutes, hash({an.TRIP_KEY}) AS h
    FROM {trips_view}
    WHERE {window_sql()}
)
SELECT service_type, pickup_datetime,
       CAST(pickup_zone_id AS INTEGER) AS pickup_zone_id,
       CAST(dropoff_zone_id AS INTEGER) AS dropoff_zone_id,
       trip_duration_minutes AS {TARGET}, h AS trip_hash
FROM hashed
WHERE h % {an.HASH_BUCKETS} < {int(buckets)}
ORDER BY h, pickup_datetime, pickup_zone_id, dropoff_zone_id, service_type
LIMIT {int(sample_size)}
"""


def sample_trips(con, sample_size: int = SAMPLE_SIZE,
                 trips_view: str = "trips") -> tuple[pd.DataFrame, dict]:
    (count,) = con.sql(
        f"SELECT count(*) FROM {trips_view} WHERE {window_sql()}"
    ).fetchall()[0]
    count = int(count)
    if count == 0:
        raise DurationError("no validated trips in the modelling window")
    buckets = min(an.HASH_BUCKETS, int(np.ceil(
        an.HASH_BUCKETS * an.PREFILTER_MARGIN * sample_size / count
    )))
    df = con.sql(sample_sql(buckets, sample_size, trips_view)).df()
    want = min(sample_size, count)
    if len(df) != want:
        raise DurationError(f"sampled {len(df):,} trips, expected {want:,}")
    return df, {"window_trips": count, "buckets": buckets}


# --------------------------------------------------------------- baseline
def od_median(fit: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Median duration per OD pair from ``fit``; global median fallback."""
    keys = ["pickup_zone_id", "dropoff_zone_id"]
    med = fit.groupby(keys)[TARGET].median().rename("od")
    pred = frame[keys].merge(med, left_on=keys, right_index=True,
                             how="left")["od"]
    return pred.fillna(float(fit[TARGET].median())).to_numpy(np.float64)


# ---------------------------------------------------------------- LightGBM
def configs() -> list[tuple[str, str]]:
    return [(o, p) for o in OBJECTIVES for p in td.PROFILES["lightgbm"]]


def params(objective: str, profile: str, threads: int | None = None):
    out = {
        **td.BASE_PARAMS["lightgbm"],
        "objective": OBJECTIVES[objective],
        **td.PROFILES["lightgbm"][profile],
    }
    if threads:
        out["num_threads"] = int(threads)
    return out


def _dataset(frame, reference=None):
    return lgb.Dataset(
        frame[FEATURES], label=frame[TARGET].to_numpy(np.float64),
        categorical_feature=CATEGORICAL, reference=reference,
        free_raw_data=True,
    )


def fit(objective, profile, train, validation=None, n_trees=None,
        max_rounds=MAX_ROUNDS, threads=None):
    """Early-stopped (validation) or fixed-size fit; (booster, trees)."""
    if (validation is None) == (n_trees is None):
        raise ValueError("give validation (early stopping) or n_trees")
    p = params(objective, profile, threads)
    dtrain = _dataset(train)
    if validation is None:
        return lgb.train(p, dtrain, num_boost_round=n_trees), n_trees
    booster = lgb.train(
        p, dtrain, num_boost_round=max_rounds,
        valid_sets=[_dataset(validation, dtrain)],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(
            EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False,
        )],
    )
    return booster, int(booster.best_iteration) or booster.current_iteration()


def predict(booster, frame, n_trees) -> np.ndarray:
    raw = booster.predict(frame[FEATURES], num_iteration=n_trees)
    return np.clip(np.asarray(raw, dtype=np.float64), 0.0, None)


def score(frame, pred) -> dict:
    return compute_metrics(frame[TARGET].to_numpy(), pred)


def tune(train, validation, max_rounds, threads, grid=None, log=print):
    results = []
    for objective, profile in grid or configs():
        started = time.perf_counter()
        booster, n = fit(objective, profile, train, validation,
                         max_rounds=max_rounds, threads=threads)
        pred = predict(booster, validation, n)
        s = score(validation, pred)
        results.append({
            "objective": objective, "profile": profile, "n_trees": n,
            "stopped_early": booster.current_iteration() < max_rounds,
            "seconds": round(time.perf_counter() - started, 1),
            **s,
        })
        log(f"  {objective:<4}{profile:<12}{n:>6,} trees  val MAE "
            f"{s['MAE']:7.3f}  MAPE {s['MAPE']:6.2f}%  "
            f"{results[-1]['seconds']:6.1f} s", flush=True)
    best = min(results, key=lambda r: (r["MAE"], r["objective"],
                                       r["profile"]))
    for r in results:
        r["selected"] = r is best
    return best, results


# -------------------------------------------------------------------- run
def run(
    db_path: Path = DEFAULT_DB_PATH,
    agg_dir: Path = AGG_DIR,
    models_dir: Path = td.MODELS_DIR,
    tables_dir: Path = bl.TABLES_DIR,
    sample_size: int = SAMPLE_SIZE,
    max_rounds: int = MAX_ROUNDS,
    threads: int | None = None,
    memory_limit: str = "4GB",
    grid: list[tuple[str, str]] | None = None,
    trips_view: str = "trips",
    log=print,
) -> dict:
    started = time.perf_counter()
    zones, zone_meta = zone_table(agg_dir)
    raise_open_file_limit()
    spill = REPO_ROOT / "data" / ".duckdb_spill_duration"
    try:
        con = connect(Path(db_path), memory_limit, threads, spill)
    except FileNotFoundError as exc:
        raise DurationError(str(exc)) from exc
    try:
        sample, meta = sample_trips(con, sample_size, trips_view)
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)
    data = add_features(sample, zones)
    frames = {s: data[data["split"] == s].reset_index(drop=True)
              for s in SPLITS}
    if any(len(f) == 0 for f in frames.values()):
        raise DurationError("a split has no sampled trips")
    train, val, test = frames["train"], frames["validation"], frames["test"]
    train_val = pd.concat([train, val], ignore_index=True)

    rows = []
    base_val = score(val, od_median(train, val))
    base_test = score(test, od_median(train_val, test))
    label = "OD-median baseline (global median fallback)"
    rows.append(bl._row("od_median", label, "validation", "train",
                        base_val))
    rows.append(bl._row("od_median", label, "test", "train+validation",
                        base_test))

    log("LightGBM duration search (validation MAE):", flush=True)
    best, search = tune(train, val, max_rounds, threads, grid, log)
    final, n_trees = fit(best["objective"], best["profile"], train_val,
                         n_trees=best["n_trees"], threads=threads)
    test_pred = predict(final, test, n_trees)
    test_scores = score(test, test_pred)
    lgb_label = (
        f"LightGBM ({OBJECTIVE_LABEL[best['objective']]}, "
        f"{best['profile']} profile, {n_trees:,} trees)"
    )
    rows.append(bl._row("lightgbm", lgb_label, "validation", "train",
                        best))
    rows.append(bl._row("lightgbm", lgb_label, "test", "train+validation",
                        test_scores))

    path = td.save_model("lightgbm", final, Path(models_dir) / MODEL_FILE)
    again = predict(td.load_model("lightgbm", path), test, n_trees)
    if not np.allclose(again, test_pred, rtol=1e-6, atol=1e-6):
        raise DurationError(f"{path.name} does not reproduce its test run")
    entry = model_entry(path, best, search, n_trees, rows, frames, meta,
                        zone_meta, sample_size, max_rounds)
    manifest = register(models_dir, entry)
    tables = write_tables(rows, search, entry, tables_dir)
    return {
        "rows": rows, "search": search, "entry": entry,
        "manifest": manifest, "tables": tables, "frames": frames,
        "test_pred": test_pred, "meta": meta,
        "seconds": round(time.perf_counter() - started, 1),
    }


def model_entry(path, best, search, n_trees, rows, frames, meta, zone_meta,
                sample_size, max_rounds) -> dict:
    size = path.stat().st_size
    by = {(r["model"], r["split"]): r for r in rows}
    return {
        "task": "trip_duration",
        "library": "lightgbm",
        "library_version": importlib.metadata.version("lightgbm"),
        "path": _relative(path),
        "format": "lightgbm_text",
        "bytes": size,
        "sha256": sha256(path),
        "commit": size < td.COMMIT_LIMIT_BYTES,
        "label": by[("lightgbm", "validation")]["label"],
        "target": "trip_duration_minutes",
        "features": FEATURES,
        "categorical_features": CATEGORICAL,
        "encodings": {
            "service": SERVICE_CODES,
            "borough": zone_meta["borough_codes"],
            "day_of_week": "0 = Monday .. 6 = Sunday",
            "centroid_distance_mi": "Haversine between polygon centroids "
                                    "(EPSG:2263 centroid -> WGS84); NaN "
                                    "for zones without a polygon",
        },
        "objective": best["objective"],
        "profile": best["profile"],
        "params": params(best["objective"], best["profile"]),
        "best_iteration": n_trees,
        "max_rounds": max_rounds,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": "validation MAE",
        "sample": {
            "size": sample_size,
            "window_trips": meta["window_trips"],
            "hash_key": an.TRIP_KEY,
            "prefilter_buckets": meta["buckets"],
            "hash_buckets": an.HASH_BUCKETS,
            "rows_by_split": {s: int(len(f)) for s, f in frames.items()},
        },
        "inputs_sha256": {
            "zones": zone_meta["zones_sha256"],
            "geojson": zone_meta["geojson_sha256"],
        },
        "metrics": {
            m: {s: {k: by[(m, s)][k] for k in bl.CSV_COLUMNS[3:]}
                for s in EVAL_SPLITS}
            for m in ("lightgbm", "od_median")
        },
        "search": search,
        "trained_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


def register(models_dir: Path, entry: dict) -> dict:
    """Add/replace the duration entry; every other entry is kept."""
    path = Path(models_dir) / td.MODELS_MANIFEST
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.setdefault("models", {})[MODEL_NAME] = entry
    manifest["models"] = dict(sorted(manifest["models"].items()))
    manifest["updated_at"] = entry["trained_at"]
    write_json(path, manifest)
    return manifest


def metrics_markdown(rows, search, entry) -> str:
    by = {(r["model"], r["split"]): r for r in rows}
    head = ["Model"] + [f"{s.title()} {m}" for s in EVAL_SPLITS
                        for m in REPORT_METRICS]
    lines = [
        "# Trip-duration regression (pre-trip features)",
        "",
        f"Deterministic hash sample of {entry['sample']['size']:,} "
        "validated trips (pickup 2025-01-08 to 2025-12-31), split by "
        "pickup time like the demand models: "
        + ", ".join(f"{s} {n:,}" for s, n in
                    entry["sample"]["rows_by_split"].items())
        + ". Target: trip duration in minutes. Features: "
        + ", ".join(FEATURES) + " (no trip distance, fare, drop-off time "
        "or month).",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|",
    ]
    for model in ("od_median", "lightgbm"):
        cells = [by[(model, "validation")]["label"]]
        for s in EVAL_SPLITS:
            r = by[(model, s)]
            cells += [bl._fmt(r["MAE"]), bl._fmt(r["RMSE"]),
                      bl._fmt(r["MAPE"], pct=True)]
        lines.append("| " + " | ".join(cells) + " |")
    gain = 100 * (1 - by[("lightgbm", "test")]["MAE"]
                  / by[("od_median", "test")]["MAE"])
    lines += [
        "",
        "MAE and RMSE in minutes. Protocol: LightGBM objective, profile "
        "and tree count chosen on validation MAE (train-only fit); the "
        "test row refits on train + validation and scores test once. "
        "The OD-median baseline uses train medians for validation and "
        "train + validation medians for test.",
        "",
        f"Test MAE, LightGBM vs OD median: {gain:.1f}% lower.",
        "",
        "## LightGBM search (validation)",
        "",
        "| Objective | Profile | Trees | MAE | RMSE | MAPE | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in search:
        mark = " (selected)" if r["selected"] else ""
        lines.append(
            f"| {OBJECTIVE_LABEL[r['objective']]}{mark} | {r['profile']} | "
            f"{r['n_trees']:,} | {bl._fmt(r['MAE'])} | "
            f"{bl._fmt(r['RMSE'])} | {bl._fmt(r['MAPE'], pct=True)} | "
            f"{r['seconds']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def write_tables(rows, search, entry, tables_dir: Path) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=bl.CSV_COLUMNS)
    frame[list(bl.METRIC_NAMES)] = frame[list(bl.METRIC_NAMES)].round(4)
    csv, md = tables_dir / METRICS_CSV, tables_dir / METRICS_MD
    frame.to_csv(csv, index=False, lineterminator="\n")
    md.write_text(metrics_markdown(rows, search, entry))
    return {"csv": csv, "md": md}


def format_summary(result: dict) -> str:
    e = result["entry"]
    lines = ["", f"{'model':<50}{'split':<11}{'n':>8}{'MAE':>8}"
                 f"{'RMSE':>8}{'MAPE':>9}"]
    for r in result["rows"]:
        lines.append(
            f"{r['label']:<50}{r['split']:<11}{r['n']:>8,}{r['MAE']:>8.3f}"
            f"{r['RMSE']:>8.3f}{r['MAPE']:>8.2f}%"
        )
    status = "commit" if e["commit"] else "git-ignore (>= 10 MB)"
    lines += [
        f"Sample by split: {e['sample']['rows_by_split']}",
        f"{e['path']}: {e['bytes'] / 1e6:.2f} MB -> {status}",
        f"Total {result['seconds']} s",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--agg-dir", type=Path, default=AGG_DIR)
    parser.add_argument("--models-dir", type=Path, default=td.MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=bl.TABLES_DIR)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--memory-limit", default="4GB")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(
            args.db_path.resolve(), args.agg_dir.resolve(),
            args.models_dir.resolve(), args.tables_dir.resolve(),
            args.sample_size, args.max_rounds, args.threads,
            args.memory_limit,
        )
    except DurationError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
