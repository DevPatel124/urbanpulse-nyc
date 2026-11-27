"""Demand-spike and anomalous-trip detection (Week 5, Step 3).

Demand spikes (zone-hour level)
    Residual r = actual - forecast of the overall demand winner
    (models/_manifest.json). Per zone, location and scale come strictly
    from validation residuals: median and MAD. Test zone-hours are scored
    with the one-sided modified z-score (Iglewicz & Hoaglin)
        z = 0.6745 * (r - median) / max(MAD, MAD_FLOOR)
    and flagged when z >= Z_THRESHOLD and actual > forecast. MAD_FLOOR
    (1 trip) guards near-empty zones (e.g. 103-105, 199) whose MAD is 0:
    there a flag needs at least 3.5 / 0.6745 = 5.2 trips above the
    zone's typical residual. DST transition hours are not scored.
    Consecutive flagged hours of one zone form an event.

Anomalous trips (trip level)
    Per service, a deterministic sample of exactly SAMPLE_SIZE validated
    trips: rows whose hash(trip key) falls in a per-service fraction
    (pre-filter), then ORDER BY hash LIMIT. No seeded SAMPLE / random().
    Features: duration (min), distance (mi), speed (mph) and fare per
    mile (fare / max(distance, 0.1 mi)); all on log1p scale. Flex Fare
    offset rows (fare NULL) have no fare feature: they get the robust
    z-score on the other three and no Isolation Forest score.
      * Isolation Forest per service: 200 trees, contamination 0.01,
        fixed seed, fit and scored on that service's sample.
      * Robust z per feature: two-sided |modified z| >= Z_THRESHOLD on
        any feature (median / MAD of the same sample).
    Reported: flag rates, method agreement, typical flagged profiles.

Outputs:
    data/aggregates/demand_spikes.parquet (+ _manifest.json)   app
    data/aggregates/anomalous_trips.parquet (+ _manifest.json) exports
    reports/tables/demand_spike_events.csv, trip_anomaly_summary.csv,
    trip_anomaly_profiles.csv, anomaly_report.md

Run from the repo root after src.models.evaluate:
    python -m src.models.anomalies
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.eda.build_aggregates import (
    DEFAULT_OUT_DIR as AGG_DIR,
    HOLIDAYS_2025,
    MANIFEST_NAME as AGG_MANIFEST,
    SIZE_BUDGET_MB,
    connect,
    raise_open_file_limit,
    sha256,
)
from src.models import baselines as bl
from src.models import train_demand as td
from src.models.metrics import (
    DST_FLAG,
    PREDICTION,
    PREDICTIONS_DIR,
    TARGET,
    load_predictions,
    prediction_path,
)
from src.processing.clean import (
    DEFAULT_DB_PATH,
    REPO_ROOT,
    sql_literal,
    write_json,
)

ZONES_FILE = "zones.parquet"
SPIKES_NAME = "demand_spikes"
TRIPS_NAME = "anomalous_trips"
EVENTS_CSV = "demand_spike_events.csv"
TRIP_SUMMARY_CSV = "trip_anomaly_summary.csv"
TRIP_PROFILES_CSV = "trip_anomaly_profiles.csv"
REPORT_MD = "anomaly_report.md"

Z_THRESHOLD = 3.5
Z_CONST = 0.6745
MAD_FLOOR = 1.0
TRIP_MAD_FLOOR = 1e-3
SERVICES = ("yellow", "green", "hvfhv")
SAMPLE_SIZE = 150_000
PREFILTER_MARGIN = 3.0
HASH_BUCKETS = 1_000_000
CONTAMINATION = 0.01
N_TREES = 200
SEED = 627
MIN_DISTANCE = 0.1
TRIP_FEATURES = ("duration_min", "distance_mi", "speed_mph", "fare_per_mile")
FEATURE_LABEL = {
    "duration_min": "duration",
    "distance_mi": "distance",
    "speed_mph": "speed",
    "fare_per_mile": "fare per mile",
}
TOP_EVENTS = 15
TOP_DAYS = 10
TRIP_KEY = (
    "service_type, provider_id, pickup_datetime, dropoff_datetime, "
    "pickup_zone_id, dropoff_zone_id, trip_distance, fare_amount"
)


class AnomalyError(RuntimeError):
    """Raised when inputs are missing or a check fails."""


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def modified_z(x, median, mad, floor):
    return Z_CONST * (np.asarray(x) - median) / np.maximum(mad, floor)


# ---------------------------------------------------------- demand spikes
def demand_winner(models_dir: Path) -> str:
    path = Path(models_dir) / td.MODELS_MANIFEST
    if not path.exists():
        raise AnomalyError(f"{path} not found; run train_demand")
    winner = json.loads(path.read_text()).get("demand_winner", {})
    if not winner.get("complete"):
        raise AnomalyError("demand winner incomplete; train both libraries")
    return winner["model"]


def zone_scale(validation: pd.DataFrame) -> pd.DataFrame:
    """Per-zone median and MAD of validation residuals (DST dropped)."""
    data = validation.loc[~validation[DST_FLAG].to_numpy()]
    resid = data[TARGET].to_numpy(np.float64) - data[PREDICTION].to_numpy()
    frame = pd.DataFrame({"zone_id": data["zone_id"].to_numpy(),
                          "resid": resid})
    median = frame.groupby("zone_id")["resid"].median()
    mad = (frame["resid"] - frame["zone_id"].map(median)).abs().groupby(
        frame["zone_id"]
    ).median()
    out = pd.DataFrame({"median": median, "mad": mad}).reset_index()
    out["mad_used"] = np.maximum(out["mad"], MAD_FLOOR)
    out["floored"] = out["mad"] < MAD_FLOOR
    return out


def score_spikes(test: pd.DataFrame, scale: pd.DataFrame) -> pd.DataFrame:
    """One-sided modified z of test residuals with validation scale."""
    data = test.loc[~test[DST_FLAG].to_numpy()].reset_index(drop=True)
    missing = set(data["zone_id"]) - set(scale["zone_id"])
    if missing:
        raise AnomalyError(f"no validation scale for zones {sorted(missing)}")
    s = scale.set_index("zone_id")
    out = data[["zone_id", "pickup_hour", TARGET, PREDICTION]].copy()
    out["residual"] = out[TARGET].to_numpy(np.float64) - out[PREDICTION]
    z = modified_z(
        out["residual"], out["zone_id"].map(s["median"]).to_numpy(),
        out["zone_id"].map(s["mad"]).to_numpy(), MAD_FLOOR,
    )
    out["z"] = z
    out["flag"] = (out["z"] >= Z_THRESHOLD) & (out["residual"] > 0)
    return out


def spike_events(scored: pd.DataFrame) -> pd.DataFrame:
    """Runs of consecutive flagged hours per zone, largest excess first."""
    flagged = scored.loc[scored["flag"]].sort_values(
        ["zone_id", "pickup_hour"]
    ).reset_index(drop=True)
    if flagged.empty:
        flagged["event_id"] = pd.Series(dtype="int64")
        return flagged, pd.DataFrame(columns=[
            "event_id", "zone_id", "start", "end", "hours", "actual",
            "predicted", "excess_trips", "peak_z", "peak_hour", "holiday",
        ])
    gap = flagged.groupby("zone_id")["pickup_hour"].diff()
    new = gap.isna() | (gap != pd.Timedelta(hours=1))
    flagged["run"] = new.cumsum()
    peak = flagged.loc[flagged.groupby("run")["z"].idxmax(),
                       ["run", "pickup_hour", "z"]]
    events = flagged.groupby("run").agg(
        zone_id=("zone_id", "first"), start=("pickup_hour", "min"),
        end=("pickup_hour", "max"), hours=("pickup_hour", "size"),
        actual=(TARGET, "sum"), predicted=(PREDICTION, "sum"),
        excess_trips=("residual", "sum"),
    ).join(peak.set_index("run").rename(
        columns={"pickup_hour": "peak_hour", "z": "peak_z"}
    ))
    events["holiday"] = [
        holiday_name(s, e) for s, e in zip(events["start"], events["end"])
    ]
    events = events.sort_values(
        ["excess_trips", "start", "zone_id"], ascending=[False, True, True]
    ).reset_index()
    events["event_id"] = np.arange(1, len(events) + 1)
    flagged["event_id"] = flagged["run"].map(
        events.set_index("run")["event_id"]
    )
    events = events[[
        "event_id", "zone_id", "start", "end", "hours", "actual",
        "predicted", "excess_trips", "peak_z", "peak_hour", "holiday",
    ]]
    return flagged.drop(columns="run"), events


def holiday_name(start, end) -> str:
    days = pd.date_range(pd.Timestamp(start).normalize(),
                         pd.Timestamp(end).normalize(), freq="D")
    names = [HOLIDAYS_2025[d.date()] for d in days
             if d.date() in HOLIDAYS_2025]
    return "; ".join(names)


def spike_days(scored: pd.DataFrame) -> pd.DataFrame:
    """Flagged zone-hours per test date, with federal holidays."""
    data = scored.assign(
        day=scored["pickup_hour"].dt.normalize(),
        excess=scored["residual"].where(scored["flag"], 0.0),
    )
    out = data.groupby("day").agg(
        flagged=("flag", "sum"), zone_hours=("flag", "size"),
        excess_trips=("excess", "sum"),
    ).reset_index()
    out["holiday"] = [
        HOLIDAYS_2025.get(d.date(), "") for d in out["day"]
    ]
    return out.sort_values(["flagged", "day"], ascending=[False, True])


def detect_spikes(predictions_dir: Path, winner: str) -> dict:
    val = load_predictions(winner, "validation", predictions_dir)
    test = load_predictions(winner, "test", predictions_dir)
    scale = zone_scale(val)
    scored = score_spikes(test, scale)
    flagged, events = spike_events(scored)
    return {
        "winner": winner,
        "scale": scale,
        "scored": scored,
        "flagged": flagged,
        "events": events,
        "days": spike_days(scored),
        "sources": {
            split: prediction_path(winner, split, predictions_dir)
            for split in ("validation", "test")
        },
    }


# ---------------------------------------------------------- trip anomalies
def service_counts(con, trips_view: str = "trips") -> dict[str, int]:
    rows = con.sql(
        f"SELECT service_type, count(*) FROM {trips_view} "
        "GROUP BY service_type"
    ).fetchall()
    counts = {s: int(n) for s, n in rows}
    missing = [s for s in SERVICES if not counts.get(s)]
    if missing:
        raise AnomalyError(f"no validated trips for {missing}")
    return counts


def prefilter_buckets(counts: dict, sample_size: int) -> dict[str, int]:
    """Hash buckets (of HASH_BUCKETS) kept per service before LIMIT."""
    return {
        s: min(HASH_BUCKETS, int(np.ceil(
            HASH_BUCKETS * PREFILTER_MARGIN * sample_size / counts[s]
        )))
        for s in SERVICES
    }


def sample_sql(buckets: dict, sample_size: int,
               trips_view: str = "trips") -> str:
    cases = " ".join(
        f"WHEN {sql_literal(s)} THEN {b}" for s, b in buckets.items()
    )
    services = ", ".join(sql_literal(s) for s in SERVICES)
    return f"""
WITH hashed AS (
    SELECT service_type, pickup_datetime, dropoff_datetime,
           pickup_zone_id, dropoff_zone_id, payment_type,
           trip_duration_minutes, trip_distance, fare_amount,
           hash({TRIP_KEY}) AS h
    FROM {trips_view}
    WHERE service_type IN ({services})
),
kept AS (
    SELECT * FROM hashed
    WHERE h % {HASH_BUCKETS} < CASE service_type {cases} END
)
SELECT service_type, pickup_datetime, dropoff_datetime,
       pickup_zone_id, dropoff_zone_id, payment_type,
       trip_duration_minutes AS duration_min,
       trip_distance AS distance_mi,
       trip_distance / (trip_duration_minutes / 60.0) AS speed_mph,
       fare_amount AS fare_usd,
       fare_amount / greatest(trip_distance, {MIN_DISTANCE})
           AS fare_per_mile,
       h AS trip_hash
FROM kept
QUALIFY row_number() OVER (
    PARTITION BY service_type
    ORDER BY h, pickup_datetime, dropoff_datetime, pickup_zone_id,
             dropoff_zone_id, trip_distance
) <= {int(sample_size)}
ORDER BY service_type, trip_hash
"""


def sample_trips(con, sample_size: int = SAMPLE_SIZE,
                 trips_view: str = "trips") -> tuple[pd.DataFrame, dict]:
    counts = service_counts(con, trips_view)
    buckets = prefilter_buckets(counts, sample_size)
    df = con.sql(sample_sql(buckets, sample_size, trips_view)).df()
    got = df["service_type"].value_counts().to_dict()
    for s in SERVICES:
        want = min(sample_size, counts[s])
        if got.get(s, 0) != want:
            raise AnomalyError(
                f"{s}: sampled {got.get(s, 0):,} trips, expected {want:,}"
            )
    return df, {"counts": counts, "buckets": buckets}


def score_service(df: pd.DataFrame) -> pd.DataFrame:
    """Isolation Forest + robust z for one service's sample."""
    out = df.reset_index(drop=True).copy()
    logs = {f: np.log1p(out[f].to_numpy(np.float64)) for f in TRIP_FEATURES}
    zs = {}
    for f, x in logs.items():
        ok = np.isfinite(x)
        med = np.median(x[ok])
        mad = np.median(np.abs(x[ok] - med))
        z = np.full(len(x), np.nan)
        z[ok] = modified_z(x[ok], med, mad, TRIP_MAD_FLOOR)
        zs[f] = z
        out[f"z_{f}"] = z
    zmat = np.column_stack([np.abs(zs[f]) for f in TRIP_FEATURES])
    zfill = np.where(np.isnan(zmat), -np.inf, zmat)
    best = zfill.argmax(axis=1)
    out["z_max"] = zfill.max(axis=1)
    out["z_feature"] = [TRIP_FEATURES[i] for i in best]
    signed = np.column_stack([zs[f] for f in TRIP_FEATURES])
    out["z_direction"] = np.where(
        signed[np.arange(len(out)), best] >= 0, "high", "low"
    )
    out["z_flag"] = out["z_max"] >= Z_THRESHOLD
    complete = np.column_stack(list(logs.values()))
    has_all = np.isfinite(complete).all(axis=1)
    out["if_score"] = np.nan
    out["if_flag"] = False
    if has_all.sum() >= 2:
        forest = IsolationForest(
            n_estimators=N_TREES, contamination=CONTAMINATION,
            random_state=SEED,
        )
        forest.fit(complete[has_all])
        out.loc[has_all, "if_score"] = -forest.score_samples(
            complete[has_all]
        )
        out.loc[has_all, "if_flag"] = forest.predict(complete[has_all]) == -1
    out["if_eligible"] = has_all
    out["method"] = np.select(
        [out["if_flag"] & out["z_flag"], out["if_flag"], out["z_flag"]],
        ["both", "isolation_forest", "robust_z"], default="",
    )
    return out


def detect_trip_anomalies(sample: pd.DataFrame) -> pd.DataFrame:
    parts = [
        score_service(sample[sample["service_type"] == s]) for s in SERVICES
    ]
    return pd.concat(parts, ignore_index=True)


def trip_summary(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SERVICES:
        d = scored[scored["service_type"] == s]
        both = int((d["if_flag"] & d["z_flag"]).sum())
        either = int((d["if_flag"] | d["z_flag"]).sum())
        n_if, n_z = int(d["if_flag"].sum()), int(d["z_flag"].sum())
        row = {
            "service_type": s,
            "sampled": len(d),
            "if_eligible": int(d["if_eligible"].sum()),
            "no_fare": int(d["fare_usd"].isna().sum()),
            "if_flagged": n_if,
            "z_flagged": n_z,
            "both": both,
            "either": either,
            "if_rate_pct": 100 * n_if / max(int(d["if_eligible"].sum()), 1),
            "z_rate_pct": 100 * n_z / len(d),
            "jaccard": both / either if either else float("nan"),
            "if_also_z_pct": 100 * both / n_if if n_if else float("nan"),
            "z_also_if_pct": 100 * both / n_z if n_z else float("nan"),
        }
        z = d[d["z_flag"]]
        for f in TRIP_FEATURES:
            for direction in ("high", "low"):
                row[f"z_{f}_{direction}"] = int(
                    ((z["z_feature"] == f) & (z["z_direction"] == direction))
                    .sum()
                )
        rows.append(row)
    return pd.DataFrame(rows)


def trip_profiles(scored: pd.DataFrame) -> pd.DataFrame:
    """Median features of all sampled vs flagged trips per method."""
    groups = {
        "all sampled": lambda d: d,
        "isolation_forest": lambda d: d[d["if_flag"]],
        "robust_z": lambda d: d[d["z_flag"]],
        "both": lambda d: d[d["if_flag"] & d["z_flag"]],
    }
    rows = []
    for s in SERVICES:
        d = scored[scored["service_type"] == s]
        for name, pick in groups.items():
            g = pick(d)
            rows.append({
                "service_type": s, "group": name, "n": len(g),
                **{f"median_{f}": float(g[f].median()) if len(g) else
                   float("nan") for f in TRIP_FEATURES},
                "median_fare_usd": float(g["fare_usd"].median())
                if g["fare_usd"].notna().any() else float("nan"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- exports
def _write_parquet(frame: pd.DataFrame, select: str, tail: str,
                   path: Path) -> dict:
    tmp = path.with_name(f"{path.name}.tmp")
    con = duckdb.connect()
    try:
        con.register("export_df", frame)
        con.sql(
            f"COPY (SELECT {select} FROM export_df {tail}) TO "
            f"{sql_literal(tmp)} (FORMAT parquet, COMPRESSION zstd)"
        )
        schema = {
            r[0]: r[1] for r in con.sql(
                f"DESCRIBE SELECT * FROM read_parquet({sql_literal(tmp)})"
            ).fetchall()
        }
    finally:
        con.close()
    return {"tmp": tmp, "path": path, "schema": schema}


def check_budget(agg_dir: Path, pending: list[dict]) -> float:
    names = {p["path"].name for p in pending} | {
        f"{SPIKES_NAME}_manifest.json", f"{TRIPS_NAME}_manifest.json",
    }
    others = sum(
        p.stat().st_size for p in Path(agg_dir).iterdir()
        if p.is_file() and not p.name.endswith(".tmp")
        and p.name not in names
    )
    total = (others + sum(p["tmp"].stat().st_size for p in pending))
    total_mb = total / 1024**2
    if total_mb > SIZE_BUDGET_MB:
        for p in pending:
            p["tmp"].unlink(missing_ok=True)
        raise AnomalyError(
            f"data/aggregates would be {total_mb:.1f} MB "
            f"(budget {SIZE_BUDGET_MB:.0f} MB)"
        )
    return total_mb


SPIKE_SELECT = (
    "CAST(zone_id AS SMALLINT) AS zone_id, pickup_hour, "
    f"CAST({TARGET} AS INTEGER) AS actual, "
    f"CAST(round({PREDICTION}, 2) AS FLOAT) AS predicted, "
    "CAST(round(residual, 2) AS FLOAT) AS residual, "
    "CAST(round(z, 3) AS FLOAT) AS z, "
    "CAST(event_id AS INTEGER) AS event_id"
)
SPIKE_TAIL = "ORDER BY pickup_hour, zone_id"
TRIP_SELECT = (
    "service_type, method, pickup_datetime, "
    "CAST(pickup_zone_id AS SMALLINT) AS pickup_zone_id, "
    "CAST(dropoff_zone_id AS SMALLINT) AS dropoff_zone_id, "
    "CAST(duration_min AS FLOAT) AS duration_min, "
    "CAST(distance_mi AS FLOAT) AS distance_mi, "
    "CAST(speed_mph AS FLOAT) AS speed_mph, "
    "CAST(fare_usd AS FLOAT) AS fare_usd, "
    "CAST(fare_per_mile AS FLOAT) AS fare_per_mile, "
    "CAST(round(if_score, 4) AS FLOAT) AS if_score, if_flag, "
    "CAST(round(z_max, 3) AS FLOAT) AS z_max, z_feature, z_direction, "
    "z_flag"
)
TRIP_TAIL = (
    "WHERE method <> '' "
    "ORDER BY service_type, if_score DESC NULLS LAST, z_max DESC"
)


def write_exports(spikes: dict, trips: pd.DataFrame, trip_meta: dict,
                  agg_dir: Path) -> dict:
    agg_dir = Path(agg_dir)
    agg_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        _write_parquet(spikes["flagged"], SPIKE_SELECT, SPIKE_TAIL,
                       agg_dir / f"{SPIKES_NAME}.parquet"),
        _write_parquet(trips, TRIP_SELECT, TRIP_TAIL,
                       agg_dir / f"{TRIPS_NAME}.parquet"),
    ]
    total_mb = check_budget(agg_dir, pending)
    for p in pending:
        p["tmp"].replace(p["path"])
    scored, scale = spikes["scored"], spikes["scale"]
    spike_manifest = {
        "name": SPIKES_NAME,
        "description": "Test-period (Nov-Dec 2025) zone-hours flagged as "
                       "demand spikes: actual pickups far above the "
                       "overall demand winner's 1-hour-ahead forecast",
        "built_at": _now(),
        "path": _relative(pending[0]["path"]),
        "rows": int(len(spikes["flagged"])),
        "columns": pending[0]["schema"],
        "rule": {
            "residual": "actual - predicted",
            "z": f"{Z_CONST} * (residual - zone median) / max(zone MAD, "
                 f"{MAD_FLOOR})",
            "flag": f"z >= {Z_THRESHOLD} and actual > predicted",
            "scale_from": "validation residuals (Sep-Oct 2025) per zone",
            "scored_on": "test zone-hours, DST transition hour excluded",
            "event": "consecutive flagged hours of one zone; event_id "
                     "ranks events by excess trips (1 = largest)",
        },
        "forecast_model": spikes["winner"],
        "scored_zone_hours": int(len(scored)),
        "flagged_zone_hours": int(scored["flag"].sum()),
        "flag_rate_pct": round(100 * scored["flag"].mean(), 4),
        "events": int(len(spikes["events"])),
        "zones_with_mad_floor": int(scale["floored"].sum()),
        "source_sha256": {
            split: sha256(path) for split, path in spikes["sources"].items()
        },
        "bytes": pending[0]["path"].stat().st_size,
        "sha256": sha256(pending[0]["path"]),
    }
    exported = trips[trips["method"] != ""]
    trip_manifest = {
        "name": TRIPS_NAME,
        "description": (
            "Validated trips flagged by Isolation Forest and/or per-feature "
            "robust z-score, from a deterministic sample of "
            f"{trip_meta['sample_size']} trips per service"
        ),
        "built_at": _now(),
        "path": _relative(pending[1]["path"]),
        "rows": int(len(exported)),
        "rows_by_method": exported["method"].value_counts().to_dict(),
        "columns": pending[1]["schema"],
        "sample": {
            "size_per_service": trip_meta["sample_size"],
            "validated_trips": trip_meta["counts"],
            "hash_key": TRIP_KEY,
            "prefilter_buckets": trip_meta["buckets"],
            "hash_buckets": HASH_BUCKETS,
            "duckdb_version": duckdb.__version__,
        },
        "features": {
            "duration_min": "trip_duration_minutes",
            "distance_mi": "trip_distance",
            "speed_mph": "distance / (duration / 60)",
            "fare_per_mile": (
                f"fare / max(distance, {MIN_DISTANCE}); NULL for Flex Fare "
                "offset rows (no fare)"
            ),
            "scale": "log1p for both methods",
        },
        "isolation_forest": {
            "n_estimators": N_TREES, "contamination": CONTAMINATION,
            "random_state": SEED,
            "fit": "per service on its sample, rows with all four features",
            "if_score": "negated score_samples (higher = more anomalous)",
        },
        "robust_z": {
            "rule": (
                f"|{Z_CONST} * (log1p(x) - median) / MAD| >= {Z_THRESHOLD} "
                "on any feature"
            ),
            "z_feature": "feature with the largest |z|",
        },
        "bytes": pending[1]["path"].stat().st_size,
        "sha256": sha256(pending[1]["path"]),
        "aggregates_folder_mb": round(total_mb, 2),
    }
    spike_manifest["aggregates_folder_mb"] = round(total_mb, 2)
    write_json(agg_dir / f"{SPIKES_NAME}_manifest.json", spike_manifest)
    write_json(agg_dir / f"{TRIPS_NAME}_manifest.json", trip_manifest)
    return {"spikes": spike_manifest, "trips": trip_manifest}


# ---------------------------------------------------------------- report
def _md(head, body) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] * len(head)) + "|",
        *("| " + " | ".join(str(c) for c in row) + " |" for row in body),
    ]


def report_markdown(spikes, trips_summary, profiles, zones, meta) -> str:
    scored, scale, events = spikes["scored"], spikes["scale"], spikes["events"]
    names = zones.set_index("zone_id")
    floored = scale.loc[scale["floored"], "zone_id"].tolist()

    def zone(z):
        if z in names.index:
            return f"{names.loc[z, 'zone']} ({names.loc[z, 'borough']})"
        return str(z)

    lines = [
        "# Anomaly detection (Week 5)",
        "",
        "## Demand spikes (test period, Nov-Dec 2025)",
        "",
        f"Forecast: {spikes['winner']} (overall demand winner). Residual = "
        "actual - forecast. Per zone, median and MAD of validation "
        f"residuals; z = {Z_CONST} x (residual - median) / max(MAD, "
        f"{MAD_FLOOR:g} trip). Flag: z >= {Z_THRESHOLD} and actual > "
        "forecast. DST transition hour not scored.",
        "",
        f"- Scored zone-hours: {len(scored):,}; flagged: "
        f"{int(scored['flag'].sum()):,} "
        f"({100 * scored['flag'].mean():.2f}%) in {len(events):,} events.",
        f"- Zones on the MAD floor (validation MAD < {MAD_FLOOR:g}): "
        f"{len(floored)}"
        + (f" ({', '.join(str(z) for z in floored)})" if floored else "")
        + ".",
        "",
        f"### Top {TOP_EVENTS} events by excess trips",
        "",
    ]
    lines += _md(
        ["#", "Zone", "Start", "Hours", "Actual", "Forecast", "Excess",
         "Peak z", "Holiday"],
        [[e.event_id, zone(e.zone_id), f"{e.start:%a %Y-%m-%d %H:%M}",
          e.hours, f"{e.actual:,.0f}", f"{e.predicted:,.0f}",
          f"{e.excess_trips:,.0f}", f"{e.peak_z:.1f}", e.holiday or "-"]
         for e in events.head(TOP_EVENTS).itertuples()],
    )
    lines += ["", f"### Top {TOP_DAYS} days by flagged zone-hours", ""]
    lines += _md(
        ["Date", "Flagged zone-hours", "Share", "Excess trips", "Holiday"],
        [[f"{d.day:%a %Y-%m-%d}", f"{d.flagged:,}",
          f"{100 * d.flagged / d.zone_hours:.2f}%",
          f"{d.excess_trips:,.0f}", d.holiday or "-"]
         for d in spikes["days"].head(TOP_DAYS).itertuples()],
    )
    lines += [
        "",
        "## Anomalous trips",
        "",
        f"Deterministic hash sample of {meta['sample_size']:,} validated "
        "trips per service (pre-filter on hash buckets, then ORDER BY hash "
        "LIMIT). Features on log1p scale: duration, distance, speed, fare "
        f"per mile (fare / max(distance, {MIN_DISTANCE} mi)). Isolation "
        f"Forest: {N_TREES} trees, contamination {CONTAMINATION}, seed "
        f"{SEED}, rows with all four features. Robust z: |z| >= "
        f"{Z_THRESHOLD} on any feature. Flex Fare offset rows (no fare) "
        "get the z-score on the other three features only.",
        "",
    ]
    lines += _md(
        ["Service", "Sampled", "No fare", "IF flagged", "z flagged", "Both",
         "Jaccard", "IF also z", "z also IF"],
        [[r.service_type, f"{r.sampled:,}", f"{r.no_fare:,}",
          f"{r.if_flagged:,} ({r.if_rate_pct:.2f}%)",
          f"{r.z_flagged:,} ({r.z_rate_pct:.2f}%)", f"{r.both:,}",
          f"{r.jaccard:.2f}", f"{r.if_also_z_pct:.1f}%",
          f"{r.z_also_if_pct:.1f}%"]
         for r in trips_summary.itertuples()],
    )
    lines += ["", "### What triggered the z-score flags", ""]
    trig_head = ["Service"] + [
        f"{FEATURE_LABEL[f]} {d}" for f in TRIP_FEATURES
        for d in ("high", "low")
    ]
    lines += _md(trig_head, [
        [r["service_type"]] + [
            f"{r[f'z_{f}_{d}']:,}" for f in TRIP_FEATURES
            for d in ("high", "low")
        ]
        for r in trips_summary.to_dict("records")
    ])
    lines += ["", "### Typical profiles (medians)", ""]
    lines += _md(
        ["Service", "Group", "n", "Duration (min)", "Distance (mi)",
         "Speed (mph)", "Fare per mile ($)", "Fare ($)"],
        [[p.service_type, p.group, f"{p.n:,}",
          f"{p.median_duration_min:.1f}", f"{p.median_distance_mi:.2f}",
          f"{p.median_speed_mph:.1f}", f"{p.median_fare_per_mile:.2f}",
          f"{p.median_fare_usd:.2f}"]
         for p in profiles.itertuples()],
    )
    return "\n".join(lines).replace(" nan", " n/a") + "\n"


def load_zones(agg_dir: Path) -> pd.DataFrame:
    path = Path(agg_dir) / ZONES_FILE
    if not path.exists():
        raise AnomalyError(f"{path} not found; run python -m src.eda.zones")
    con = duckdb.connect()
    try:
        return con.sql(
            "SELECT CAST(LocationID AS INTEGER) AS zone_id, borough, zone "
            f"FROM read_parquet({sql_literal(path)})"
        ).df()
    finally:
        con.close()


def write_report(spikes, summary, profiles, zones, meta,
                 tables_dir: Path) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "events": tables_dir / EVENTS_CSV,
        "summary": tables_dir / TRIP_SUMMARY_CSV,
        "profiles": tables_dir / TRIP_PROFILES_CSV,
        "report": tables_dir / REPORT_MD,
    }
    events = spikes["events"].merge(zones, on="zone_id", how="left")
    events = events.round({"predicted": 2, "excess_trips": 2, "peak_z": 3})
    events.to_csv(paths["events"], index=False, lineterminator="\n")
    summary.round(4).to_csv(paths["summary"], index=False,
                            lineterminator="\n")
    profiles.round(4).to_csv(paths["profiles"], index=False,
                             lineterminator="\n")
    paths["report"].write_text(
        report_markdown(spikes, summary, profiles, zones, meta)
    )
    return paths


# -------------------------------------------------------------------- run
def run(
    db_path: Path = DEFAULT_DB_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
    models_dir: Path = td.MODELS_DIR,
    tables_dir: Path = bl.TABLES_DIR,
    agg_dir: Path = AGG_DIR,
    sample_size: int = SAMPLE_SIZE,
    memory_limit: str = "4GB",
    threads: int | None = None,
    trips_view: str = "trips",
) -> dict:
    started = time.perf_counter()
    agg_manifest = Path(agg_dir) / AGG_MANIFEST
    before = agg_manifest.read_bytes() if agg_manifest.exists() else None
    zones = load_zones(agg_dir)
    winner = demand_winner(models_dir)
    try:
        spikes = detect_spikes(predictions_dir, winner)
    except FileNotFoundError as exc:
        raise AnomalyError(str(exc)) from exc
    spike_seconds = round(time.perf_counter() - started, 1)

    raise_open_file_limit()
    spill = REPO_ROOT / "data" / ".duckdb_spill_anomalies"
    try:
        con = connect(Path(db_path), memory_limit, threads, spill)
    except FileNotFoundError as exc:
        raise AnomalyError(str(exc)) from exc
    try:
        sample, meta = sample_trips(con, sample_size, trips_view)
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)
    meta["sample_size"] = sample_size
    sample_seconds = round(time.perf_counter() - started - spike_seconds, 1)
    trips = detect_trip_anomalies(sample)
    summary = trip_summary(trips)
    profiles = trip_profiles(trips)
    manifests = write_exports(spikes, trips, meta, agg_dir)
    tables = write_report(spikes, summary, profiles, zones, meta, tables_dir)
    after = agg_manifest.read_bytes() if agg_manifest.exists() else None
    if after != before:
        raise AnomalyError(f"{agg_manifest} changed; it is not ours")
    return {
        "spikes": spikes,
        "trips": trips,
        "summary": summary,
        "profiles": profiles,
        "manifests": manifests,
        "tables": tables,
        "zones": zones,
        "meta": meta,
        "seconds": {
            "spikes": spike_seconds,
            "sample": sample_seconds,
            "total": round(time.perf_counter() - started, 1),
        },
    }


def format_summary(result: dict) -> str:
    s = result["manifests"]["spikes"]
    lines = [
        f"Demand spikes ({s['forecast_model']} residuals): "
        f"{s['flagged_zone_hours']:,} of {s['scored_zone_hours']:,} test "
        f"zone-hours ({s['flag_rate_pct']:.2f}%), {s['events']:,} events, "
        f"{s['zones_with_mad_floor']} zones on the MAD floor",
        "Top events:",
    ]
    names = result["zones"].set_index("zone_id")
    for e in result["spikes"]["events"].head(5).itertuples():
        name = names.loc[e.zone_id, "zone"] if e.zone_id in names.index \
            else e.zone_id
        lines.append(
            f"  #{e.event_id} {name}: {e.start:%a %Y-%m-%d %H:%M}, "
            f"{e.hours} h, +{e.excess_trips:,.0f} trips, peak z "
            f"{e.peak_z:.1f} {e.holiday}"
        )
    lines.append("Top days:")
    for d in result["spikes"]["days"].head(5).itertuples():
        lines.append(
            f"  {d.day:%a %Y-%m-%d}: {d.flagged:,} flagged zone-hours "
            f"{d.holiday}"
        )
    lines += ["", "Trip anomalies (per service):"]
    for r in result["summary"].itertuples():
        lines.append(
            f"  {r.service_type:<7}{r.sampled:>9,} sampled  IF "
            f"{r.if_rate_pct:5.2f}%  z {r.z_rate_pct:5.2f}%  both "
            f"{r.both:>5,}  Jaccard {r.jaccard:.2f}"
        )
    t = result["manifests"]["trips"]
    sec = result["seconds"]
    lines += [
        "",
        f"Exports: {s['path']} ({s['rows']:,} rows), {t['path']} "
        f"({t['rows']:,} rows); data/aggregates now "
        f"{t['aggregates_folder_mb']:.2f} MB",
        f"Report: {_relative(result['tables']['report'])}",
        f"Seconds: spikes {sec['spikes']}, trip sample {sec['sample']}, "
        f"total {sec['total']}",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument(
        "--predictions-dir", type=Path, default=PREDICTIONS_DIR
    )
    parser.add_argument("--models-dir", type=Path, default=td.MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=bl.TABLES_DIR)
    parser.add_argument("--agg-dir", type=Path, default=AGG_DIR)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(
            args.db_path.resolve(), args.predictions_dir.resolve(),
            args.models_dir.resolve(), args.tables_dir.resolve(),
            args.agg_dir.resolve(), args.sample_size, args.memory_limit,
            args.threads,
        )
    except AnomalyError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
