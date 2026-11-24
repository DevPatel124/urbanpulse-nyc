"""Split boundaries, evaluation protocol and metrics (Week 4 onwards).

Single source of truth shared by the Week 4 baselines and the Week 5
LightGBM / XGBoost models, so every model is split, fitted and scored
identically.

Splits (naive TLC local time, end exclusive). Train starts after a
168-hour warm-up so every lag and rolling window exists:
    train       2025-01-08 00:00 -> 2025-09-01 00:00   (5,664 hours)
    validation  2025-09-01 00:00 -> 2025-11-01 00:00   (1,464 hours)
    test        2025-11-01 00:00 -> 2026-01-01 00:00   (1,464 hours)

Protocol: tune on validation only; for the test result, refit the chosen
configuration on train + validation and score test once. DST transition
rows are excluded from every metric.

Metrics, pooled over all zone-hours of a split:
    MAE, RMSE                 trips per zone-hour
    MAPE (%)                  only zone-hours with actual > 0
    WAPE (%)                  sum |error| / sum actual

Per-zone-hour predictions (Week 5) are stored one file per model and
split in data/predictions/<model>_<split>.parquet (git-ignored) with
PREDICTION_COLUMNS, so evaluate.py and anomalies.py read every model the
same way.
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.processing.clean import REPO_ROOT, sql_literal

FEATURES_DIR = REPO_ROOT / "data" / "features"
TARGET = "total_trips"
DST_FLAG = "is_dst_transition"
WARMUP_HOURS = 168

SPLITS: dict[str, tuple[datetime, datetime]] = {
    "train": (datetime(2025, 1, 8), datetime(2025, 9, 1)),
    "validation": (datetime(2025, 9, 1), datetime(2025, 11, 1)),
    "test": (datetime(2025, 11, 1), datetime(2026, 1, 1)),
}

PROTOCOL = {
    "tune_on": "validation",
    "final_fit_on": ["train", "validation"],
    "score_once_on": "test",
    "metric_rows": f"{DST_FLAG} == False",
    "metric_pooling": "all zone-hours of the split",
}

METRIC_NAMES = ("MAE", "RMSE", "MAPE", "WAPE")
MAPE_NOTE = (
    "MAPE is computed only on zone-hours with actual > 0 (zero-demand "
    "hours have no defined percentage error); WAPE = sum|error| / sum "
    "actual covers all zone-hours. DST transition hours "
    "(2025-03-09 02:00, 2025-11-02 01:00) are excluded from all metrics."
)


def split_hours(split: str) -> int:
    """Number of clock hours in a split."""
    start, end = SPLITS[split]
    return int((end - start).total_seconds() // 3600)


def split_path(split: str, features_dir: Path = FEATURES_DIR) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; use one of {SPLITS}")
    return Path(features_dir) / f"{split}.parquet"


def load_split(
    split: str,
    columns: list[str] | None = None,
    features_dir: Path = FEATURES_DIR,
) -> pd.DataFrame:
    """Read one split of the feature store (float32/int32 preserved)."""
    path = split_path(split, features_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run python -m src.features.build_features"
        )
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    con = duckdb.connect()
    try:
        return con.sql(
            f"SELECT {cols} FROM read_parquet({sql_literal(path)})"
        ).df()
    finally:
        con.close()


def compute_metrics(y_true, y_pred, exclude=None) -> dict:
    """MAE, RMSE, MAPE (actual > 0) and WAPE, pooled over kept rows.

    ``exclude`` is an optional boolean mask of rows to drop (the DST
    transition flag). MAPE and WAPE are percentages.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError(f"shape mismatch: {y.shape} vs {p.shape}")
    if exclude is not None:
        keep = ~np.asarray(exclude, dtype=bool)
        if keep.shape != y.shape:
            raise ValueError("exclude mask does not match y_true")
        y, p = y[keep], p[keep]
    if y.size == 0:
        raise ValueError("no rows left to score")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("y_true and y_pred must be finite")
    abs_err = np.abs(p - y)
    nonzero = y > 0
    total = y.sum()
    return {
        "n": int(y.size),
        "n_nonzero": int(nonzero.sum()),
        "MAE": float(abs_err.mean()),
        "RMSE": float(math.sqrt(np.mean((p - y) ** 2))),
        "MAPE": (
            float(100.0 * np.mean(abs_err[nonzero] / y[nonzero]))
            if nonzero.any() else float("nan")
        ),
        "WAPE": (
            float(100.0 * abs_err.sum() / total)
            if total > 0 else float("nan")
        ),
    }


def evaluate(frame: pd.DataFrame, y_pred) -> dict:
    """Score predictions for a feature-store frame under the protocol."""
    return compute_metrics(
        frame[TARGET].to_numpy(), y_pred, exclude=frame[DST_FLAG].to_numpy()
    )


PREDICTIONS_DIR = REPO_ROOT / "data" / "predictions"
PREDICTION = "prediction"
PREDICTION_COLUMNS = ["zone_id", "pickup_hour", TARGET, DST_FLAG, PREDICTION]
PREDICTION_SPLITS = ("validation", "test")


def prediction_path(
    model: str, split: str, predictions_dir: Path = PREDICTIONS_DIR
) -> Path:
    if split not in PREDICTION_SPLITS:
        raise ValueError(f"predictions are kept for {PREDICTION_SPLITS}")
    return Path(predictions_dir) / f"{model}_{split}.parquet"


def save_predictions(
    frame: pd.DataFrame,
    y_pred,
    model: str,
    split: str,
    predictions_dir: Path = PREDICTIONS_DIR,
) -> Path:
    """Write keys, actual, DST flag and prediction (atomic, zstd).

    Rows keep the feature-store order (hour, then zone); DST rows are
    kept and flagged so the file lines up 1:1 with the split.
    """
    pred = np.asarray(y_pred, dtype=np.float64)
    if pred.shape != (len(frame),) or not np.isfinite(pred).all():
        raise ValueError(f"{model} {split}: bad prediction array")
    path = prediction_path(model, split, predictions_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    out = frame[PREDICTION_COLUMNS[:-1]].reset_index(drop=True)
    out[PREDICTION] = pred
    con = duckdb.connect()
    try:
        con.register("pred_df", out)
        con.sql(
            "COPY (SELECT CAST(zone_id AS INTEGER) AS zone_id, pickup_hour, "
            f"CAST({TARGET} AS INTEGER) AS {TARGET}, {DST_FLAG}, "
            f"CAST({PREDICTION} AS DOUBLE) AS {PREDICTION} FROM pred_df "
            "ORDER BY pickup_hour, zone_id) "
            f"TO {sql_literal(tmp)} (FORMAT parquet, COMPRESSION zstd)"
        )
    finally:
        con.close()
    os.replace(tmp, path)
    return path


def load_predictions(
    model: str, split: str, predictions_dir: Path = PREDICTIONS_DIR
) -> pd.DataFrame:
    path = prediction_path(model, split, predictions_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; train {model} first")
    con = duckdb.connect()
    try:
        return con.sql(
            f"SELECT * FROM read_parquet({sql_literal(path)})"
        ).df()
    finally:
        con.close()
