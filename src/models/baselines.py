"""Baseline forecasts and the baseline metrics table (Week 4, Step 3).

Models (1-hour-ahead total pickups per zone-hour):
    persistence_1h   previous hour (lag_1h)
    seasonal_24h     same hour yesterday (lag_24h)
    seasonal_168h    same hour last week (lag_168h)
    ridge            scikit-learn Ridge in a Pipeline: standardised
                     lag/rolling features (log1p-transformed when the
                     target is log1p), is_holiday as 0/1, one-hot
                     hour, day_of_week, borough_code, service_zone_code.
                     zone_id and month are not used (month 9-12 never
                     occurs in train). Predictions are clipped at 0.

Protocol (src/models/metrics.py): the Ridge alpha and target transform
(raw vs log1p) are chosen on validation only, by validation MAE (same
ranking as WAPE within a split). The test score comes from refitting the
chosen configuration on train + validation and scoring test once. DST
transition rows are dropped from fitting and from every metric. Naive
baselines need no fitting.

Outputs (committed):
    reports/tables/baseline_metrics.csv   long format, one row per
                                          model x split
    reports/tables/baseline_metrics.md    report table + Ridge tuning
Outputs (local, git-ignored; Week 5):
    data/predictions/ridge_{validation,test}.parquet
        selected Ridge per zone-hour: validation from the train-only
        fit, test from the train + validation refit. Naive forecasts are
        not saved (they are the lag columns of the feature store).

Run from the repo root after build_features:
    python -m src.models.baselines
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.eda.build_aggregates import sha256
from src.features.build_features import (
    LAG_FEATURES,
    MANIFEST_FILENAME,
    ROLLING_FEATURES,
)
from src.models.metrics import (
    DST_FLAG,
    FEATURES_DIR,
    MAPE_NOTE,
    METRIC_NAMES,
    PREDICTIONS_DIR,
    SPLITS,
    TARGET,
    evaluate,
    load_split,
    save_predictions,
    split_path,
)
from src.processing.clean import REPO_ROOT

TABLES_DIR = REPO_ROOT / "reports" / "tables"
CSV_NAME = "baseline_metrics.csv"
MD_NAME = "baseline_metrics.md"

NAIVE_MODELS = {
    "persistence_1h": ("Persistence (previous hour)", "lag_1h"),
    "seasonal_24h": ("Seasonal naive (same hour yesterday)", "lag_24h"),
    "seasonal_168h": ("Seasonal naive (same hour last week)", "lag_168h"),
}
RIDGE_NUMERIC = LAG_FEATURES + ROLLING_FEATURES
RIDGE_BINARY = ["is_holiday"]
RIDGE_ONEHOT = ["hour", "day_of_week", "borough_code", "service_zone_code"]
RIDGE_COLUMNS = RIDGE_NUMERIC + RIDGE_BINARY + RIDGE_ONEHOT
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
TRANSFORMS = ("raw", "log1p")
CSV_COLUMNS = [
    "model", "label", "split", "fit_on", "n", "n_nonzero", *METRIC_NAMES,
]


class BaselineError(RuntimeError):
    """Raised when the feature store does not match its manifest."""


def check_store(features_dir: Path) -> dict:
    """Require all split files, unchanged since build_features wrote them."""
    manifest_path = Path(features_dir) / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise BaselineError(
            f"{manifest_path} not found; run python -m "
            "src.features.build_features"
        )
    manifest = json.loads(manifest_path.read_text())
    missing = sorted(set(RIDGE_COLUMNS) - set(manifest["feature_columns"]))
    if missing:
        raise BaselineError(f"feature store lacks {missing}")
    for split in SPLITS:
        path = split_path(split, features_dir)
        entry = manifest["splits"].get(split)
        if entry is None or not path.exists():
            raise BaselineError(f"{split} split missing; rebuild features")
        if sha256(path) != entry["sha256"]:
            raise BaselineError(f"{path.name} changed since it was built")
    return manifest


def make_ridge(alpha: float, transform: str):
    """Ridge pipeline for a raw or log1p target.

    log1p fits on log1p(y), predicts expm1, and also log1p-transforms the
    lag/rolling inputs before scaling (log-log model). With count-scale
    inputs a log-space linear model extrapolates exponentially for the
    busiest zones (airports, Midtown), which made the log1p variant
    blow up on the real data.

    One-hot drops the first level of each category (with an intercept,
    full dummy sets are exactly collinear); every level occurs in train,
    so an unseen level is an error rather than a silent all-zero row.
    """
    if transform not in TRANSFORMS:
        raise ValueError(f"transform must be one of {TRANSFORMS}")
    numeric = StandardScaler()
    if transform == "log1p":
        numeric = Pipeline([
            ("log1p", FunctionTransformer(
                np.log1p, feature_names_out="one-to-one"
            )),
            ("standardise", StandardScaler()),
        ])
    features = ColumnTransformer(
        [
            ("scale", numeric, RIDGE_NUMERIC),
            ("binary", "passthrough", RIDGE_BINARY),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="error",
                    sparse_output=False,
                ),
                RIDGE_ONEHOT,
            ),
        ],
        sparse_threshold=0.0,
    )
    model = Pipeline([("features", features), ("ridge", Ridge(alpha=alpha))])
    if transform == "raw":
        return model
    return TransformedTargetRegressor(
        regressor=model,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def design(frame: pd.DataFrame) -> pd.DataFrame:
    """Ridge inputs as float64.

    Ridge solves in its input dtype. The design has exact collinearities
    (roll_mean_3h is the mean of lag_1h..lag_3h; EWR is both a borough
    and a service zone), so float32 Cholesky is ill-conditioned at small
    alphas. float64 costs ~0.75 GB for train + validation.
    """
    return frame[RIDGE_COLUMNS].astype(np.float64)


def fit_ridge(frames: list[pd.DataFrame], alpha: float, transform: str):
    """Fit on the given splits, dropping DST transition rows."""
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[~data[DST_FLAG].to_numpy()]
    model = make_ridge(alpha, transform)
    model.fit(design(data), data[TARGET].to_numpy(dtype=np.float64))
    return model


def predict(model, frame: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(design(frame)), 0.0, None)


def _tune(train, validation, alphas):
    """Grid search; also returns the selected config's validation
    predictions (train-only fit), so saving them needs no extra fit."""
    grid, preds = [], {}
    for transform in TRANSFORMS:
        for alpha in alphas:
            model = fit_ridge([train], alpha, transform)
            pred = predict(model, validation)
            scores = evaluate(validation, pred)
            grid.append({"transform": transform, "alpha": alpha, **scores})
            preds[(transform, alpha)] = pred
    best = min(grid, key=lambda g: (g["MAE"], g["transform"], g["alpha"]))
    return best, grid, preds[(best["transform"], best["alpha"])]


def tune_ridge(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    alphas: tuple[float, ...] = ALPHAS,
) -> tuple[dict, list[dict]]:
    """Grid over transform x alpha, scored on validation only."""
    best, grid, _ = _tune(train, validation, alphas)
    return best, grid


def _row(model: str, label: str, split: str, fit_on: str,
         scores: dict) -> dict:
    return {
        "model": model, "label": label, "split": split, "fit_on": fit_on,
        **{k: scores[k] for k in ("n", "n_nonzero", *METRIC_NAMES)},
    }


def ridge_label(best: dict) -> str:
    target = "log1p target" if best["transform"] == "log1p" else "raw target"
    return f"Ridge ({target}, alpha = {best['alpha']:g})"


def run(
    features_dir: Path = FEATURES_DIR,
    alphas: tuple[float, ...] = ALPHAS,
    predictions_dir: Path | None = None,
) -> dict:
    """Score every baseline under the protocol; return rows + tuning.

    With ``predictions_dir`` the selected Ridge's validation and test
    predictions are also written there (save_predictions).
    """
    started = time.perf_counter()
    check_store(features_dir)
    frames = {
        s: load_split(s, features_dir=features_dir) for s in SPLITS
    }
    rows = []
    for model, (label, column) in NAIVE_MODELS.items():
        for split in ("validation", "test"):
            frame = frames[split]
            scores = evaluate(frame, frame[column].to_numpy(np.float64))
            rows.append(_row(model, label, split, "none", scores))

    best, grid, val_pred = _tune(
        frames["train"], frames["validation"], alphas
    )
    label = ridge_label(best)
    rows.append(_row("ridge", label, "validation", "train", best))
    final = fit_ridge(
        [frames["train"], frames["validation"]],
        best["alpha"],
        best["transform"],
    )
    test_pred = predict(final, frames["test"])
    test_scores = evaluate(frames["test"], test_pred)
    rows.append(_row("ridge", label, "test", "train+validation",
                     test_scores))
    saved = {}
    if predictions_dir is not None:
        for split, pred in (("validation", val_pred), ("test", test_pred)):
            saved[split] = save_predictions(
                frames[split], pred, "ridge", split, predictions_dir
            )
    return {
        "rows": rows,
        "tuning": grid,
        "best": {"transform": best["transform"], "alpha": best["alpha"]},
        "predictions": saved,
        "seconds": round(time.perf_counter() - started, 1),
    }


def _fmt(value: float, pct: bool = False) -> str:
    if value != value:
        return "n/a"
    return f"{value:.2f}%" if pct else f"{value:.3f}"


def to_markdown(result: dict) -> str:
    """Report-ready table: one row per model, validation and test."""
    by_key = {(r["model"], r["split"]): r for r in result["rows"]}
    models = list(dict.fromkeys(r["model"] for r in result["rows"]))
    head = ["Model"] + [
        f"{s.title()} {m}" for s in ("validation", "test")
        for m in METRIC_NAMES
    ]
    lines = [
        "# Baseline metrics: 1-hour-ahead pickups per zone-hour",
        "",
        "Target: total pickups (Yellow + Green + HVFHV) per taxi zone "
        "(263 zones) and hour. Validation = Sep-Oct 2025, test = Nov-Dec "
        "2025. MAE and RMSE in trips per zone-hour.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|",
    ]
    for model in models:
        cells = [by_key[(model, "validation")]["label"]]
        for split in ("validation", "test"):
            r = by_key[(model, split)]
            cells += [
                _fmt(r["MAE"]), _fmt(r["RMSE"]),
                _fmt(r["MAPE"], pct=True), _fmt(r["WAPE"], pct=True),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    val = by_key[(models[0], "validation")]
    test = by_key[(models[0], "test")]
    lines += [
        "",
        f"Scored zone-hours: validation {val['n']:,} "
        f"({val['n_nonzero']:,} with actual > 0), test {test['n']:,} "
        f"({test['n_nonzero']:,} with actual > 0).",
        "",
        f"Note: {MAPE_NOTE}",
        "",
        "Protocol: Ridge alpha and target transform were chosen on "
        "validation MAE only; the test row refits that configuration on "
        "train + validation and scores the test set once. Naive "
        "baselines need no fitting. Negative Ridge predictions are "
        "clipped at 0.",
        "",
        "## Ridge tuning (validation)",
        "",
        "| Target | Alpha | MAE | RMSE | MAPE | WAPE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    best = result["best"]
    for g in result["tuning"]:
        mark = " (selected)" if (
            g["transform"] == best["transform"]
            and g["alpha"] == best["alpha"]
        ) else ""
        lines.append(
            f"| {g['transform']}{mark} | {g['alpha']:g} | {_fmt(g['MAE'])} "
            f"| {_fmt(g['RMSE'])} | {_fmt(g['MAPE'], pct=True)} "
            f"| {_fmt(g['WAPE'], pct=True)} |"
        )
    return "\n".join(lines) + "\n"


def write_tables(result: dict, tables_dir: Path = TABLES_DIR) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / CSV_NAME
    md_path = tables_dir / MD_NAME
    frame = pd.DataFrame(result["rows"], columns=CSV_COLUMNS)
    frame[list(METRIC_NAMES)] = frame[list(METRIC_NAMES)].round(4)
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    md_path.write_text(to_markdown(result))
    return {"csv": csv_path, "md": md_path}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument(
        "--predictions-dir", type=Path, default=PREDICTIONS_DIR
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(
            args.features_dir.resolve(),
            predictions_dir=args.predictions_dir.resolve(),
        )
    except BaselineError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    paths = write_tables(result, args.tables_dir.resolve())
    print(to_markdown(result))
    print(f"Wrote {paths['csv']} and {paths['md']} in {result['seconds']} s")
    for split, path in result["predictions"].items():
        print(f"Ridge {split} predictions: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
