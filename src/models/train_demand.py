"""LightGBM and XGBoost zone-hour demand forecasters (Week 5, Step 1).

Same target, feature store, splits and protocol as the Week 4 baselines
(src/models/metrics.py):

* Features: the 21 store features minus ``month`` (20). Train covers
  months 1-8 only, so trees would route Sep-Dec into August's leaves.
  Categorical: hour, day_of_week, zone_id, borough_code,
  service_zone_code (native categorical splits in both libraries).
* Search: per library, objective (L2, Poisson) x 3 depth / learning-rate
  / regularisation profiles = 6 configurations, fixed seeds. Each is fit
  on train (DST rows dropped) with early stopping on validation MAE
  (patience EARLY_STOPPING_ROUNDS, cap --max-rounds). The configuration
  with the lowest validation MAE wins its library; its validation
  predictions come from that train-only fit at the early-stopped tree
  count.
* Final model: the winner is refit on train + validation (DST dropped)
  with the tree count fixed at its early-stopped value, then predicts
  test once. Predictions are clipped at 0 and scored with
  metrics.evaluate (DST rows excluded: n = 385,032 validation and
  384,769 test on the real store).
* Overall demand winner (app export, spike detection): lowest validation
  MAE among LightGBM, XGBoost and Ridge (reports/tables/
  baseline_metrics.csv). Nothing is selected on test.

Outputs:
    models/demand_lightgbm.txt, models/demand_xgboost.json
        native formats; committed only if each is under 10 MB
    models/_manifest.json   model registry (features, params, best
                            iteration, input sha256s, metrics, sizes,
                            overall demand winner); shared with later
                            Week 5 models
    data/predictions/{lightgbm,xgboost}_{validation,test}.parquet
                            (git-ignored)
    reports/tables/demand_tuning.csv / .md   search results (committed)

Run from the repo root after python -m src.models.baselines:
    python -m src.models.train_demand
    python -m src.models.train_demand --libraries lightgbm
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.eda.build_aggregates import sha256
from src.features.build_features import FEATURE_COLUMNS, MANIFEST_FILENAME
from src.models.baselines import (
    CSV_COLUMNS,
    CSV_NAME as BASELINE_CSV,
    TABLES_DIR,
    BaselineError,
    _fmt,
    _row,
    check_store,
)
from src.models.metrics import (
    DST_FLAG,
    FEATURES_DIR,
    METRIC_NAMES,
    PREDICTIONS_DIR,
    SPLITS,
    TARGET,
    evaluate,
    load_split,
    prediction_path,
    save_predictions,
    split_hours,
    split_path,
)
from src.processing.clean import REPO_ROOT, write_json

MODELS_DIR = REPO_ROOT / "models"
MODELS_MANIFEST = "_manifest.json"
TUNING_CSV = "demand_tuning.csv"
TUNING_MD = "demand_tuning.md"

MODEL_FEATURES = [c for c in FEATURE_COLUMNS if c != "month"]
CATEGORICAL = [
    "hour", "day_of_week", "zone_id", "borough_code", "service_zone_code",
]
SEED = 627
MAX_ROUNDS = 1500
EARLY_STOPPING_ROUNDS = 50
COMMIT_LIMIT_BYTES = 10_000_000

LIBRARIES = ("lightgbm", "xgboost")
LIBRARY_LABEL = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}
OBJECTIVES = ("l2", "poisson")
OBJECTIVE_LABEL = {"l2": "L2", "poisson": "Poisson"}
NATIVE_OBJECTIVE = {
    "lightgbm": {"l2": "regression", "poisson": "poisson"},
    "xgboost": {"l2": "reg:squarederror", "poisson": "count:poisson"},
}
MODEL_FILES = {
    "lightgbm": "demand_lightgbm.txt",
    "xgboost": "demand_xgboost.json",
}
BASE_PARAMS = {
    "lightgbm": {
        "metric": "l1",
        "seed": SEED,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    },
    "xgboost": {
        "tree_method": "hist",
        "eval_metric": "mae",
        "seed": SEED,
        "verbosity": 0,
    },
}
# shallow: few leaves, fast rate; deep: many leaves, light subsampling;
# regularized: mid-size trees, half the rate, large leaves, strong L2.
PROFILES = {
    "lightgbm": {
        "shallow": {
            "num_leaves": 63, "learning_rate": 0.1,
            "min_data_in_leaf": 100, "lambda_l2": 0.0,
        },
        "deep": {
            "num_leaves": 255, "learning_rate": 0.1,
            "min_data_in_leaf": 200, "lambda_l2": 1.0,
            "feature_fraction": 0.9, "bagging_fraction": 0.8,
            "bagging_freq": 1,
        },
        "regularized": {
            "num_leaves": 127, "learning_rate": 0.05,
            "min_data_in_leaf": 500, "lambda_l2": 10.0,
            "feature_fraction": 0.8, "bagging_fraction": 0.8,
            "bagging_freq": 1,
        },
    },
    "xgboost": {
        "shallow": {
            "max_depth": 6, "eta": 0.1, "min_child_weight": 1.0,
            "lambda": 1.0,
        },
        "deep": {
            "max_depth": 8, "eta": 0.1, "min_child_weight": 10.0,
            "lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.9,
        },
        "regularized": {
            "max_depth": 10, "eta": 0.05, "min_child_weight": 50.0,
            "lambda": 10.0, "subsample": 0.8, "colsample_bytree": 0.8,
        },
    },
}
TUNING_COLUMNS = [
    "library", "objective", "profile", "n_trees", "stopped_early",
    "seconds", *METRIC_NAMES, "selected",
]


class DemandError(RuntimeError):
    """Raised when inputs or outputs fail a check."""


@dataclass(frozen=True)
class Config:
    library: str
    objective: str
    profile: str

    def params(self, threads: int | None = None) -> dict:
        params = {
            "objective": NATIVE_OBJECTIVE[self.library][self.objective],
            **BASE_PARAMS[self.library],
            **PROFILES[self.library][self.profile],
        }
        if threads:
            key = "num_threads" if self.library == "lightgbm" else "nthread"
            params[key] = int(threads)
        return params


def search_space(library: str) -> list[Config]:
    """Objective x profile: 6 configurations per library."""
    return [
        Config(library, objective, profile)
        for objective in OBJECTIVES
        for profile in PROFILES[library]
    ]


# ------------------------------------------------------------------ data
def fit_rows(frames: list[pd.DataFrame]) -> pd.DataFrame:
    data = pd.concat(frames, ignore_index=True)
    return data.loc[~data[DST_FLAG].to_numpy()].reset_index(drop=True)


def category_levels(train: pd.DataFrame) -> dict[str, list[int]]:
    """Category sets fixed from train (every level occurs there)."""
    return {
        c: sorted(int(v) for v in train[c].unique()) for c in CATEGORICAL
    }


def check_levels(frame: pd.DataFrame, levels: dict, split: str) -> None:
    for col, known in levels.items():
        unseen = sorted(set(frame[col].unique().tolist()) - set(known))
        if unseen:
            raise DemandError(f"{split}: {col} has unseen levels {unseen}")


def xgb_frame(frame: pd.DataFrame, levels: dict) -> pd.DataFrame:
    """Model features with pandas categoricals on fixed level sets."""
    out = frame[MODEL_FEATURES].copy()
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col], categories=levels[col])
    return out


def _labels(frame: pd.DataFrame) -> np.ndarray:
    return frame[TARGET].to_numpy(dtype=np.float64)


# ------------------------------------------------------------- libraries
def fit(
    cfg: Config,
    train: pd.DataFrame,
    levels: dict,
    validation: pd.DataFrame | None = None,
    n_trees: int | None = None,
    max_rounds: int = MAX_ROUNDS,
    threads: int | None = None,
):
    """Early-stopped fit on validation MAE, or a fixed-size refit.

    Returns (booster, n_trees, stopped_early).
    """
    if (validation is None) == (n_trees is None):
        raise ValueError("give validation (early stopping) or n_trees")
    params = cfg.params(threads)
    rounds = max_rounds if n_trees is None else n_trees
    if cfg.library == "lightgbm":
        dtrain = lgb.Dataset(
            train[MODEL_FEATURES], label=_labels(train),
            categorical_feature=CATEGORICAL, free_raw_data=True,
        )
        if validation is None:
            booster = lgb.train(params, dtrain, num_boost_round=rounds)
            return booster, n_trees, False
        dval = lgb.Dataset(
            validation[MODEL_FEATURES], label=_labels(validation),
            reference=dtrain, categorical_feature=CATEGORICAL,
        )
        booster = lgb.train(
            params, dtrain, num_boost_round=rounds,
            valid_sets=[dval], valid_names=["validation"],
            callbacks=[lgb.early_stopping(
                EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False,
            )],
        )
        best = int(booster.best_iteration) or booster.current_iteration()
        return booster, best, booster.current_iteration() < rounds
    if cfg.library != "xgboost":
        raise ValueError(f"unknown library {cfg.library!r}")
    dtrain = xgb.QuantileDMatrix(
        xgb_frame(train, levels), label=_labels(train),
        enable_categorical=True,
    )
    if validation is None:
        booster = xgb.train(params, dtrain, num_boost_round=rounds)
        return booster, n_trees, False
    dval = xgb.QuantileDMatrix(
        xgb_frame(validation, levels), label=_labels(validation),
        ref=dtrain, enable_categorical=True,
    )
    booster = xgb.train(
        params, dtrain, num_boost_round=rounds,
        evals=[(dval, "validation")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose_eval=False,
    )
    best = int(booster.best_iteration) + 1
    return booster, best, booster.num_boosted_rounds() < rounds


def predict(
    library: str, booster, frame: pd.DataFrame, levels: dict, n_trees: int,
) -> np.ndarray:
    """Predictions from the first ``n_trees`` trees, clipped at 0."""
    if library == "lightgbm":
        raw = booster.predict(frame[MODEL_FEATURES], num_iteration=n_trees)
    else:
        dmat = xgb.DMatrix(xgb_frame(frame, levels), enable_categorical=True)
        raw = booster.predict(dmat, iteration_range=(0, n_trees))
    return np.clip(np.asarray(raw, dtype=np.float64), 0.0, None)


def save_model(library: str, booster, path: Path) -> Path:
    """Native format, written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    booster.save_model(str(tmp))
    os.replace(tmp, path)
    return path


def load_model(library: str, path: Path):
    if library == "lightgbm":
        return lgb.Booster(model_file=str(path))
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


# --------------------------------------------------------------- training
def label(cfg: Config, n_trees: int) -> str:
    return (
        f"{LIBRARY_LABEL[cfg.library]} ({OBJECTIVE_LABEL[cfg.objective]}, "
        f"{cfg.profile} profile, {n_trees:,} trees)"
    )


def check_scored(scores: dict, frame: pd.DataFrame, split: str) -> None:
    """Every non-DST zone-hour of the split is scored, nothing else."""
    zones = int(frame["zone_id"].nunique())
    want = len(frame) - int(frame[DST_FLAG].sum())
    if len(frame) != split_hours(split) * zones or scores["n"] != want:
        raise DemandError(
            f"{split}: scored {scores['n']:,} of {len(frame):,} rows; "
            f"expected {want:,}"
        )


def tune(
    library: str,
    frames: dict,
    levels: dict,
    max_rounds: int = MAX_ROUNDS,
    threads: int | None = None,
    configs: list[Config] | None = None,
    log=print,
) -> tuple[dict, list[dict]]:
    """Fit every configuration on train, score on validation only."""
    train = fit_rows([frames["train"]])
    validation = frames["validation"]
    results = []
    for cfg in configs or search_space(library):
        started = time.perf_counter()
        booster, n_trees, stopped = fit(
            cfg, train, levels, validation=validation,
            max_rounds=max_rounds, threads=threads,
        )
        pred = predict(library, booster, validation, levels, n_trees)
        scores = evaluate(validation, pred)
        seconds = round(time.perf_counter() - started, 1)
        results.append({
            "config": cfg, "n_trees": n_trees, "stopped_early": stopped,
            "seconds": seconds, "scores": scores, "pred": pred,
        })
        log(
            f"  {cfg.objective:<8}{cfg.profile:<12}{n_trees:>6,} trees "
            f"val MAE {scores['MAE']:8.3f}  WAPE {scores['WAPE']:6.2f}%  "
            f"{seconds:6.1f} s", flush=True,
        )
    best = min(
        results,
        key=lambda r: (
            r["scores"]["MAE"], r["config"].objective, r["config"].profile,
        ),
    )
    return best, results


def train_library(
    library: str,
    frames: dict,
    levels: dict,
    max_rounds: int = MAX_ROUNDS,
    threads: int | None = None,
    configs: list[Config] | None = None,
    log=print,
) -> dict:
    """Tune, refit the winner on train + validation, predict test once."""
    started = time.perf_counter()
    log(f"{LIBRARY_LABEL[library]} search (validation MAE):", flush=True)
    best, results = tune(
        library, frames, levels, max_rounds, threads, configs, log
    )
    cfg, n_trees = best["config"], best["n_trees"]
    final_data = fit_rows([frames["train"], frames["validation"]])
    final, _, _ = fit(
        cfg, final_data, levels, n_trees=n_trees, threads=threads,
    )
    test_pred = predict(library, final, frames["test"], levels, n_trees)
    test_scores = evaluate(frames["test"], test_pred)
    for split, scores in (("validation", best["scores"]),
                          ("test", test_scores)):
        check_scored(scores, frames[split], split)
    name = label(cfg, n_trees)
    return {
        "library": library,
        "config": cfg,
        "n_trees": n_trees,
        "stopped_early": best["stopped_early"],
        "booster": final,
        "rows": [
            _row(library, name, "validation", "train", best["scores"]),
            _row(library, name, "test", "train+validation", test_scores),
        ],
        "predictions": {"validation": best["pred"], "test": test_pred},
        "search": [
            {
                "objective": r["config"].objective,
                "profile": r["config"].profile,
                "n_trees": r["n_trees"],
                "stopped_early": r["stopped_early"],
                "seconds": r["seconds"],
                **{m: r["scores"][m] for m in METRIC_NAMES},
                "selected": r is best,
            }
            for r in results
        ],
        "fit_rows": {
            "train": int((~frames["train"][DST_FLAG]).sum()),
            "train+validation": int(len(final_data)),
        },
        "seconds": round(time.perf_counter() - started, 1),
    }


# ----------------------------------------------------------- bookkeeping
def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def input_hashes(features_dir: Path) -> dict:
    """sha256 of the feature manifest and of every split file."""
    features_dir = Path(features_dir)
    hashes = {"feature_manifest": sha256(features_dir / MANIFEST_FILENAME)}
    for split in SPLITS:
        hashes[split] = sha256(split_path(split, features_dir))
    return hashes


def ridge_validation_mae(tables_dir: Path) -> dict:
    path = Path(tables_dir) / BASELINE_CSV
    if not path.exists():
        raise DemandError(
            f"{path} not found; run python -m src.models.baselines first"
        )
    table = pd.read_csv(path)
    ridge = table[(table["model"] == "ridge")
                  & (table["split"] == "validation")]
    if len(ridge) != 1:
        raise DemandError(f"{path.name} has no single Ridge validation row")
    return {
        "label": ridge["label"].iloc[0],
        "MAE": float(ridge["MAE"].iloc[0]),
    }


def overall_winner(candidates: dict[str, float]) -> str:
    """Lowest validation MAE; ties go to the name that sorts first."""
    if not candidates:
        raise DemandError("no candidates for the overall winner")
    return min(sorted(candidates), key=lambda name: candidates[name])


def model_entry(result: dict, path: Path, levels: dict, inputs: dict,
                max_rounds: int, predictions_dir: Path) -> dict:
    library, cfg = result["library"], result["config"]
    rows = {r["split"]: r for r in result["rows"]}
    size = path.stat().st_size
    return {
        "task": "demand_forecast",
        "library": library,
        "library_version": importlib.metadata.version(library),
        "path": _relative(path),
        "format": "lightgbm_text" if library == "lightgbm" else "xgboost_json",
        "bytes": size,
        "sha256": sha256(path),
        "commit": size < COMMIT_LIMIT_BYTES,
        "label": rows["validation"]["label"],
        "target": TARGET,
        "features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL,
        "category_levels": levels,
        "objective": cfg.objective,
        "profile": cfg.profile,
        "params": cfg.params(),
        "best_iteration": result["n_trees"],
        "max_rounds": max_rounds,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": "validation MAE",
        "stopped_early": result["stopped_early"],
        "fit_rows": result["fit_rows"],
        "inputs_sha256": inputs,
        "metrics": {
            split: {k: rows[split][k] for k in CSV_COLUMNS[3:]}
            for split in ("validation", "test")
        },
        "predictions": {
            split: _relative(prediction_path(library, split, predictions_dir))
            for split in ("validation", "test")
        },
        "search": result["search"],
        "seconds": result["seconds"],
        "trained_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


def demand_entries(manifest: dict, inputs: dict) -> dict:
    """Registry entries of demand models trained on the current store."""
    return {
        name: entry for name, entry in manifest.get("models", {}).items()
        if entry.get("task") == "demand_forecast"
        and entry.get("inputs_sha256") == inputs
    }


def update_manifest(models_dir: Path, entries: dict, inputs: dict,
                    ridge: dict, predictions_dir: Path) -> dict:
    """Merge new entries; recompute the overall winner on validation MAE."""
    path = Path(models_dir) / MODELS_MANIFEST
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.setdefault("models", {}).update(entries)
    current = demand_entries(manifest, inputs)
    candidates = {
        e["library"]: e["metrics"]["validation"]["MAE"]
        for e in current.values()
    }
    candidates["ridge"] = ridge["MAE"]
    winner = overall_winner(candidates)
    manifest["demand_winner"] = {
        "model": winner,
        "selected_by": "lowest validation MAE among LightGBM, XGBoost "
                       "and Ridge (never test)",
        "validation_MAE": dict(sorted(candidates.items())),
        "complete": all(lib in candidates for lib in LIBRARIES),
        "predictions": {
            split: _relative(prediction_path(winner, split, predictions_dir))
            for split in ("validation", "test")
        },
    }
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    manifest["models"] = dict(sorted(manifest["models"].items()))
    write_json(path, manifest)
    return manifest


def tuning_frame(manifest: dict, inputs: dict) -> pd.DataFrame:
    rows = [
        {"library": e["library"], **s}
        for e in demand_entries(manifest, inputs).values()
        for s in e["search"]
    ]
    frame = pd.DataFrame(rows, columns=TUNING_COLUMNS)
    frame[list(METRIC_NAMES)] = frame[list(METRIC_NAMES)].round(4)
    return frame


def tuning_markdown(manifest: dict, inputs: dict, max_rounds: int) -> str:
    lines = [
        "# Demand forecaster search (validation)",
        "",
        "Each configuration is fit on train (DST rows dropped) with early "
        f"stopping on validation MAE (patience {EARLY_STOPPING_ROUNDS}, "
        f"cap {max_rounds:,} trees); seed {SEED}. Features: "
        f"{len(MODEL_FEATURES)} store features (month dropped); "
        f"categorical: {', '.join(CATEGORICAL)}. The selected "
        "configuration per library is refit on train + validation with "
        "its early-stopped tree count and scores test once.",
        "",
        "## Profiles",
        "",
        "| Library | Profile | Parameters |",
        "|---|---|---|",
    ]
    for library in LIBRARIES:
        for profile, params in PROFILES[library].items():
            text = ", ".join(f"{k} = {v:g}" for k, v in params.items())
            lines.append(
                f"| {LIBRARY_LABEL[library]} | {profile} | {text} |"
            )
    lines += [
        "",
        "## Results",
        "",
        "| Library | Objective | Profile | Trees | MAE | RMSE | MAPE | "
        "WAPE | Seconds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tuning_frame(manifest, inputs).to_dict("records"):
        mark = " (selected)" if r["selected"] else ""
        lines.append(
            f"| {LIBRARY_LABEL[r['library']]} | "
            f"{OBJECTIVE_LABEL[r['objective']]}{mark} | {r['profile']} | "
            f"{r['n_trees']:,} | {_fmt(r['MAE'])} | {_fmt(r['RMSE'])} | "
            f"{_fmt(r['MAPE'], pct=True)} | {_fmt(r['WAPE'], pct=True)} | "
            f"{r['seconds']:.1f} |"
        )
    winner = manifest["demand_winner"]
    maes = ", ".join(
        f"{k} {v:.3f}" for k, v in winner["validation_MAE"].items()
    )
    lines += [
        "",
        f"Overall demand winner: **{winner['model']}** (validation MAE: "
        f"{maes}).",
    ]
    return "\n".join(lines) + "\n"


def write_tuning(manifest: dict, inputs: dict, tables_dir: Path,
                 max_rounds: int) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = tables_dir / TUNING_CSV, tables_dir / TUNING_MD
    tuning_frame(manifest, inputs).to_csv(
        csv_path, index=False, lineterminator="\n"
    )
    md_path.write_text(tuning_markdown(manifest, inputs, max_rounds))
    return {"csv": csv_path, "md": md_path}


# -------------------------------------------------------------------- run
def run(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
    predictions_dir: Path = PREDICTIONS_DIR,
    tables_dir: Path = TABLES_DIR,
    libraries: tuple[str, ...] = LIBRARIES,
    max_rounds: int = MAX_ROUNDS,
    threads: int | None = None,
    configs: dict[str, list[Config]] | None = None,
    log=print,
) -> dict:
    """Train, verify, serialise and register the requested libraries."""
    started = time.perf_counter()
    try:
        manifest = check_store(features_dir)
    except BaselineError as exc:
        raise DemandError(str(exc)) from exc
    missing = sorted(set(MODEL_FEATURES) - set(manifest["feature_columns"]))
    if missing:
        raise DemandError(f"feature store lacks {missing}")
    ridge = ridge_validation_mae(tables_dir)
    inputs = input_hashes(features_dir)
    columns = ["zone_id", "pickup_hour", TARGET, DST_FLAG] + [
        c for c in MODEL_FEATURES if c != "zone_id"
    ]
    frames = {
        s: load_split(s, columns, features_dir=features_dir) for s in SPLITS
    }
    levels = category_levels(fit_rows([frames["train"]]))
    for split in ("validation", "test"):
        check_levels(frames[split], levels, split)

    entries, results = {}, {}
    for library in libraries:
        result = train_library(
            library, frames, levels, max_rounds, threads,
            (configs or {}).get(library), log,
        )
        path = save_model(
            library, result["booster"], Path(models_dir) / MODEL_FILES[library]
        )
        reloaded = load_model(library, path)
        again = predict(
            library, reloaded, frames["test"], levels, result["n_trees"]
        )
        if not np.allclose(again, result["predictions"]["test"],
                           rtol=1e-6, atol=1e-6):
            raise DemandError(f"{path.name} does not reproduce its test run")
        for split, pred in result["predictions"].items():
            save_predictions(
                frames[split], pred, library, split, predictions_dir
            )
        entries[f"demand_{library}"] = model_entry(
            result, path, levels, inputs, max_rounds, predictions_dir
        )
        results[library] = result
    registry = update_manifest(
        models_dir, entries, inputs, ridge, predictions_dir
    )
    tables = write_tuning(registry, inputs, tables_dir, max_rounds)
    return {
        "rows": [row for r in results.values() for row in r["rows"]],
        "entries": entries,
        "manifest": registry,
        "tables": tables,
        "ridge": ridge,
        "seconds": round(time.perf_counter() - started, 1),
    }


def format_summary(result: dict) -> str:
    lines = [
        "",
        f"{'model':<56}{'split':<11}{'n':>9}{'MAE':>9}{'RMSE':>9}"
        f"{'MAPE':>8}{'WAPE':>8}",
    ]
    for r in result["rows"]:
        lines.append(
            f"{r['label']:<56}{r['split']:<11}{r['n']:>9,}"
            f"{r['MAE']:>9.3f}{r['RMSE']:>9.3f}{r['MAPE']:>7.2f}%"
            f"{r['WAPE']:>7.2f}%"
        )
    lines.append(f"Ridge validation MAE: {result['ridge']['MAE']:.3f}")
    winner = result["manifest"]["demand_winner"]
    lines.append(
        f"Overall demand winner (validation MAE): {winner['model']}"
        + ("" if winner["complete"] else " (not all libraries trained)")
    )
    for entry in result["entries"].values():
        status = "commit" if entry["commit"] else "git-ignore (>= 10 MB)"
        lines.append(
            f"{entry['path']}: {entry['bytes'] / 1e6:.2f} MB -> {status}"
        )
    lines.append(f"Total {result['seconds']} s")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--libraries", nargs="+", choices=LIBRARIES, default=list(LIBRARIES)
    )
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument(
        "--predictions-dir", type=Path, default=PREDICTIONS_DIR
    )
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(
            args.features_dir.resolve(),
            args.models_dir.resolve(),
            args.predictions_dir.resolve(),
            args.tables_dir.resolve(),
            tuple(lib for lib in LIBRARIES if lib in args.libraries),
            args.max_rounds,
            args.threads,
        )
    except DemandError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
