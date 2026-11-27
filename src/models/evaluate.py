"""Baseline vs ML evaluation, error analysis, figures and the Forecast
Explorer export (Week 5, Step 2).

Every metric is recomputed from per-zone-hour predictions (naive models:
the lag columns of the feature store; Ridge, LightGBM, XGBoost:
data/predictions/) with metrics.evaluate, then cross-checked against the
numbers the training scripts recorded (reports/tables/
baseline_metrics.csv, models/_manifest.json). A mismatch means stale
predictions and stops the build. The overall demand winner is the one
recorded in models/_manifest.json (lowest validation MAE among LightGBM,
XGBoost and Ridge) and is re-verified here; nothing is selected on test.

Outputs (committed):
    reports/tables/model_metrics.csv / .md     Baseline vs ML, long format
    reports/tables/error_by_borough.csv        test MAE / WAPE per pickup
    reports/tables/error_by_hour.csv           borough and hour of day,
    reports/tables/error_analysis.md           4 key models
    reports/figures/fig4_0{1-4}_*.png          300 DPI
    reports/figures/figure_captions_ch4.md
    data/aggregates/forecast_test.parquet      test actual vs winner per
    data/aggregates/forecast_test_manifest.json  zone-hour (Week 6 app)

Run from the repo root after src.models.train_demand:
    python -m src.models.evaluate
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, DayLocator
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.eda.build_aggregates import (
    DEFAULT_OUT_DIR as AGG_DIR,
    MANIFEST_NAME as AGG_MANIFEST,
    SIZE_BUDGET_MB,
    sha256,
)
from src.eda.figures import (
    BLUE_RAMP,
    BOROUGHS,
    DEFAULT_FIG_DIR,
    DPI,
    INK,
    INK_2,
    MUTED,
    RC,
    SURFACE,
    save,
)
from src.models import baselines as bl
from src.models import train_demand as td
from src.models.metrics import (
    DST_FLAG,
    FEATURES_DIR,
    MAPE_NOTE,
    METRIC_NAMES,
    PREDICTION,
    PREDICTIONS_DIR,
    TARGET,
    evaluate,
    load_predictions,
    load_split,
    prediction_path,
)
from src.processing.clean import REPO_ROOT, sql_literal, write_json

ZONES_FILE = "zones.parquet"
METRICS_CSV = "model_metrics.csv"
METRICS_MD = "model_metrics.md"
BOROUGH_CSV = "error_by_borough.csv"
HOUR_CSV = "error_by_hour.csv"
ERROR_MD = "error_analysis.md"
CAPTIONS_NAME = "figure_captions_ch4.md"
FORECAST_NAME = "forecast_test.parquet"
FORECAST_MANIFEST = "forecast_test_manifest.json"

EVAL_SPLITS = ("validation", "test")
KEYS = ["zone_id", "pickup_hour", TARGET, DST_FLAG]
SAVED_MODELS = ("ridge", "lightgbm", "xgboost")
MODEL_ORDER = (*bl.NAIVE_MODELS, *SAVED_MODELS)
KEY_MODELS = ("seasonal_168h", "ridge", "lightgbm", "xgboost")
SHORT_LABEL = {
    "persistence_1h": "Previous hour",
    "seasonal_24h": "Same hour yesterday",
    "seasonal_168h": "Same hour last week",
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
}
# Reference categorical slots 1-3 (validated all-pairs, light mode);
# the naive reference stays neutral grey. Aqua is < 3:1 on the surface,
# so every chart using it carries a legend and direct labels.
MODEL_COLOR = {
    "lightgbm": "#2a78d6",
    "xgboost": "#eb6834",
    "ridge": "#1baf7a",
    "seasonal_168h": MUTED,
}
SPLIT_COLOR = {"validation": BLUE_RAMP[1], "test": BLUE_RAMP[5]}
BOROUGH_ORDER = (*BOROUGHS, "EWR")
MIN_FIGURE_SHARE = 0.001
EXAMPLE_WEEK = (datetime(2025, 12, 8), datetime(2025, 12, 15))
EXAMPLE_QUANTILES = (1.0, 0.75, 0.5)
QUANTILE_ROLE = {1.0: "busiest", 0.75: "75th percentile", 0.5: "median"}
METRIC_TOL = 1e-4
FORECAST_DECIMALS = 2


class EvaluateError(RuntimeError):
    """Raised when inputs are missing, stale or inconsistent."""


def _relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ----------------------------------------------------------------- inputs
def load_zones(zones_path: Path) -> pd.DataFrame:
    if not Path(zones_path).exists():
        raise EvaluateError(
            f"{zones_path} not found; run python -m src.eda.zones"
        )
    con = duckdb.connect()
    try:
        return con.sql(
            "SELECT CAST(LocationID AS INTEGER) AS zone_id, borough, zone "
            f"FROM read_parquet({sql_literal(zones_path)}) "
            "ORDER BY zone_id"
        ).df()
    finally:
        con.close()


def load_frames(features_dir: Path, predictions_dir: Path) -> dict:
    """Per split: keys, actual, DST flag and one column per model."""
    lag_columns = [col for _, col in bl.NAIVE_MODELS.values()]
    frames = {}
    for split in EVAL_SPLITS:
        store = load_split(split, KEYS + lag_columns, features_dir)
        out = store[KEYS].copy()
        for model, (_, col) in bl.NAIVE_MODELS.items():
            out[model] = store[col].to_numpy(dtype=np.float64)
        for model in SAVED_MODELS:
            try:
                pred = load_predictions(model, split, predictions_dir)
            except FileNotFoundError as exc:
                raise EvaluateError(str(exc)) from exc
            same = len(pred) == len(store) and all(
                np.array_equal(pred[k].to_numpy(), store[k].to_numpy())
                for k in KEYS
            )
            if not same:
                raise EvaluateError(
                    f"{model}_{split}: rows do not match the feature store"
                )
            out[model] = pred[PREDICTION].to_numpy(dtype=np.float64)
        frames[split] = out
    return frames


def recorded_rows(tables_dir: Path, models_dir: Path,
                  features_dir: Path) -> tuple[dict, dict]:
    """Rows written by baselines.py and train_demand.py, and the winner."""
    csv_path = Path(tables_dir) / bl.CSV_NAME
    manifest_path = Path(models_dir) / td.MODELS_MANIFEST
    for path, cmd in ((csv_path, "baselines"),
                      (manifest_path, "train_demand")):
        if not path.exists():
            raise EvaluateError(
                f"{path} not found; run python -m src.models.{cmd}"
            )
    rows = {
        (r["model"], r["split"]): r
        for r in pd.read_csv(csv_path).to_dict("records")
    }
    manifest = json.loads(manifest_path.read_text())
    current = td.demand_entries(manifest, td.input_hashes(features_dir))
    for library in td.LIBRARIES:
        entry = current.get(f"demand_{library}")
        if entry is None:
            raise EvaluateError(
                f"no current {library} entry in {manifest_path.name}; run "
                f"python -m src.models.train_demand --libraries {library}"
            )
        for split in EVAL_SPLITS:
            rows[(library, split)] = {
                "model": library, "label": entry["label"], "split": split,
                **entry["metrics"][split],
            }
    missing = [
        (m, s) for m in MODEL_ORDER for s in EVAL_SPLITS
        if (m, s) not in rows
    ]
    if missing:
        raise EvaluateError(f"no recorded metrics for {missing}")
    winner = manifest.get("demand_winner", {})
    if not winner.get("complete"):
        raise EvaluateError("demand winner incomplete; train both libraries")
    return rows, winner


def metric_rows(frames: dict, recorded: dict) -> list[dict]:
    """Recompute every model x split and require agreement with records."""
    rows, problems = [], []
    for model in MODEL_ORDER:
        for split in EVAL_SPLITS:
            frame = frames[split]
            scores = evaluate(frame, frame[model].to_numpy())
            rec = recorded[(model, split)]
            if scores["n"] != rec["n"] or any(
                not math.isclose(scores[k], rec[k], abs_tol=METRIC_TOL)
                for k in METRIC_NAMES
            ):
                problems.append(
                    f"{model}/{split}: MAE {scores['MAE']:.4f} vs "
                    f"recorded {rec['MAE']:.4f}"
                )
            rows.append(bl._row(model, rec["label"], split, rec["fit_on"],
                                scores))
    if problems:
        raise EvaluateError(
            "predictions disagree with recorded metrics (stale files?): "
            + "; ".join(problems)
        )
    return rows


def check_winner(rows: list[dict], winner: dict) -> str:
    val = {
        r["model"]: r["MAE"] for r in rows
        if r["split"] == "validation" and r["model"] in SAVED_MODELS
    }
    best = td.overall_winner(val)
    if best != winner.get("model"):
        raise EvaluateError(
            f"manifest winner {winner.get('model')!r} is not the lowest "
            f"validation MAE ({best!r})"
        )
    return best


# ---------------------------------------------------------------- tables
def _md_table(head: list[str], body: list[list[str]], align: str) -> list:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] + [align] * (len(head) - 1)) + "|",
        *("| " + " | ".join(cells) + " |" for cells in body),
    ]


def metrics_markdown(rows: list[dict], winner: str) -> str:
    by_key = {(r["model"], r["split"]): r for r in rows}
    head = ["Model"] + [
        f"{s.title()} {m}" for s in EVAL_SPLITS for m in METRIC_NAMES
    ]
    body = []
    for model in MODEL_ORDER:
        label = by_key[(model, "validation")]["label"]
        if model == winner:
            label = f"**{label}** (overall winner)"
        cells = [label]
        for split in EVAL_SPLITS:
            r = by_key[(model, split)]
            cells += [
                bl._fmt(r["MAE"]), bl._fmt(r["RMSE"]),
                bl._fmt(r["MAPE"], pct=True), bl._fmt(r["WAPE"], pct=True),
            ]
        body.append(cells)
    val = by_key[(MODEL_ORDER[0], "validation")]
    test = by_key[(MODEL_ORDER[0], "test")]
    ridge = by_key[("ridge", "test")]
    best = by_key[(winner, "test")]
    gain = 100 * (1 - best["MAE"] / ridge["MAE"])
    lines = [
        "# Baseline vs ML: 1-hour-ahead pickups per zone-hour",
        "",
        "Target: total pickups (Yellow + Green + HVFHV) per taxi zone "
        "(263 zones) and hour. Validation = Sep-Oct 2025, test = Nov-Dec "
        "2025. MAE and RMSE in trips per zone-hour.",
        "",
        *_md_table(head, body, "---:"),
        "",
        f"Scored zone-hours: validation {val['n']:,} "
        f"({val['n_nonzero']:,} with actual > 0), test {test['n']:,} "
        f"({test['n_nonzero']:,} with actual > 0).",
        "",
        f"Note: {MAPE_NOTE}",
        "",
        "Protocol: every configuration was chosen on validation only "
        "(Ridge: alpha and target transform; LightGBM / XGBoost: "
        "objective, profile and early-stopped tree count). Test rows come "
        "from refitting the chosen configuration on train + validation "
        "and scoring test once. The overall winner has the lowest "
        "validation MAE among Ridge, LightGBM and XGBoost. Predictions "
        "are clipped at 0.",
        "",
        f"Test MAE of the overall winner vs Ridge: {best['MAE']:.3f} vs "
        f"{ridge['MAE']:.3f} ({gain:.1f}% lower).",
    ]
    return "\n".join(lines) + "\n"


def group_errors(frame: pd.DataFrame, zones: pd.DataFrame,
                 dimension: str, labels: dict) -> pd.DataFrame:
    """Test MAE and WAPE per pickup borough or hour (DST rows dropped)."""
    data = frame.loc[~frame[DST_FLAG].to_numpy()]
    if dimension == "borough":
        group = data["zone_id"].map(zones.set_index("zone_id")["borough"])
        if group.isna().any():
            raise EvaluateError("zones.parquet lacks some store zones")
    elif dimension == "hour":
        group = data["pickup_hour"].dt.hour
    else:
        raise ValueError(f"unknown dimension {dimension!r}")
    actual = data[TARGET].to_numpy(dtype=np.float64)
    parts = []
    for model in KEY_MODELS:
        err = np.abs(data[model].to_numpy() - actual)
        agg = pd.DataFrame({"group": group.to_numpy(), "actual": actual,
                            "abs_err": err}).groupby("group").agg(
            n=("actual", "size"), actual_sum=("actual", "sum"),
            abs_err_sum=("abs_err", "sum"),
        ).reset_index()
        agg.insert(0, "model", model)
        agg.insert(1, "label", labels[model])
        parts.append(agg)
    out = pd.concat(parts, ignore_index=True)
    out["MAE"] = out["abs_err_sum"] / out["n"]
    out["WAPE"] = 100 * out["abs_err_sum"] / out["actual_sum"].where(
        out["actual_sum"] > 0
    )
    out.insert(2, "dimension", dimension)
    out["share_of_actual"] = out["actual_sum"] / out.groupby("model")[
        "actual_sum"
    ].transform("sum")
    present = set(out["group"])
    order = (
        [b for b in BOROUGH_ORDER if b in present]
        + sorted(present - set(BOROUGH_ORDER))
        if dimension == "borough" else sorted(present)
    )
    out["_g"] = out["group"].map({g: i for i, g in enumerate(order)})
    out["_m"] = out["model"].map({m: i for i, m in enumerate(KEY_MODELS)})
    out = out.sort_values(["_g", "_m"]).reset_index(drop=True)
    out["group"] = out["group"].astype(str)
    return out[[
        "model", "label", "dimension", "group", "n", "actual_sum",
        "share_of_actual", "abs_err_sum", "MAE", "WAPE",
    ]]


def _error_table(errors: pd.DataFrame, title: str) -> list[str]:
    head = [title, "Share of trips"] + [
        f"{SHORT_LABEL[m]} {k}" for m in KEY_MODELS for k in ("MAE", "WAPE")
    ]
    body = []
    for group, g in errors.groupby("group", sort=False):
        g = g.set_index("model")
        cells = [str(group), f"{100 * g['share_of_actual'].iloc[0]:.2f}%"]
        for m in KEY_MODELS:
            cells += [bl._fmt(g.loc[m, "MAE"]),
                      bl._fmt(g.loc[m, "WAPE"], pct=True)]
        body.append(cells)
    return _md_table(head, body, "---:")


def error_markdown(by_borough: pd.DataFrame, by_hour: pd.DataFrame) -> str:
    lines = [
        "# Test-period error analysis (Nov-Dec 2025)",
        "",
        "MAE (trips per zone-hour) and WAPE per pickup borough and per hour "
        "of day for the four key models, test split, DST transition hour "
        "excluded. Test predictions come from the train + validation "
        "refit. WAPE = sum|error| / sum actual within the group.",
        "",
        "## By pickup borough",
        "",
        *_error_table(by_borough, "Borough"),
        "",
        "## By hour of day",
        "",
        *_error_table(by_hour, "Hour"),
    ]
    return "\n".join(lines) + "\n"


def write_tables(rows, by_borough, by_hour, winner, tables_dir) -> dict:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=bl.CSV_COLUMNS)
    frame[list(METRIC_NAMES)] = frame[list(METRIC_NAMES)].round(4)
    paths = {
        "metrics_csv": tables_dir / METRICS_CSV,
        "metrics_md": tables_dir / METRICS_MD,
        "borough_csv": tables_dir / BOROUGH_CSV,
        "hour_csv": tables_dir / HOUR_CSV,
        "error_md": tables_dir / ERROR_MD,
    }
    frame.to_csv(paths["metrics_csv"], index=False, lineterminator="\n")
    paths["metrics_md"].write_text(metrics_markdown(rows, winner))
    for key, errors in (("borough_csv", by_borough), ("hour_csv", by_hour)):
        out = errors.copy()
        out[["share_of_actual", "MAE", "WAPE"]] = out[
            ["share_of_actual", "MAE", "WAPE"]
        ].round(4)
        out.to_csv(paths[key], index=False, lineterminator="\n")
    paths["error_md"].write_text(error_markdown(by_borough, by_hour))
    return paths


# --------------------------------------------------------------- figures
def _legend(fig, models, y=1.02):
    handles = [plt.Line2D([], [], color=MODEL_COLOR[m], lw=2.2)
               for m in models]
    fig.legend(handles, [SHORT_LABEL[m] for m in models],
               loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, y))


def fig_model_metrics(rows: list[dict]) -> plt.Figure:
    """MAE and WAPE per model, validation vs test."""
    by_key = {(r["model"], r["split"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    y = np.arange(len(MODEL_ORDER))
    h = 0.36
    for ax, metric in zip(axes, ("MAE", "WAPE")):
        for i, split in enumerate(EVAL_SPLITS):
            vals = [by_key[(m, split)][metric] for m in MODEL_ORDER]
            pos = y + (i - 0.5) * h
            ax.barh(pos, vals, height=h, color=SPLIT_COLOR[split],
                    edgecolor=SURFACE, linewidth=1.0,
                    label=split.title())
            for p, v in zip(pos, vals):
                text = f"{v:.1f}%" if metric == "WAPE" else f"{v:.1f}"
                ax.text(v, p, f" {text}", va="center", fontsize=6.3,
                        color=INK_2)
        ax.set_title(
            "MAE (trips per zone-hour)" if metric == "MAE" else "WAPE",
            fontsize=8.5,
        )
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(0, hi * 1.15)
        if metric == "WAPE":
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([SHORT_LABEL[m] for m in MODEL_ORDER])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def figure_boroughs(by_borough: pd.DataFrame) -> tuple[list, list]:
    """Boroughs drawn in Figure 4.2 and those left to the table."""
    share = by_borough.drop_duplicates("group").set_index("group")[
        "share_of_actual"
    ]
    shown = [b for b in share.index if share[b] >= MIN_FIGURE_SHARE]
    hidden = [b for b in share.index if share[b] < MIN_FIGURE_SHARE]
    return shown, hidden


def fig_wape_by_borough(by_borough: pd.DataFrame) -> plt.Figure:
    shown, _ = figure_boroughs(by_borough)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    y = np.arange(len(shown))
    h = 0.8 / len(KEY_MODELS)
    for i, model in enumerate(KEY_MODELS):
        d = by_borough[by_borough["model"] == model].set_index("group")
        vals = [d.loc[b, "WAPE"] for b in shown]
        pos = y + (i - (len(KEY_MODELS) - 1) / 2) * h
        ax.barh(pos, vals, height=h, color=MODEL_COLOR[model],
                edgecolor=SURFACE, linewidth=1.0)
        for p, v in zip(pos, vals):
            ax.text(v, p, f" {v:.1f}%", va="center", fontsize=5.8,
                    color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(shown)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("WAPE, test period (sum |error| / sum actual)")
    _legend(fig, KEY_MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_wape_by_hour(by_hour: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ends = []
    for model in KEY_MODELS:
        d = by_hour[by_hour["model"] == model].copy()
        d["hour"] = d["group"].astype(int)
        d = d.sort_values("hour")
        ax.plot(d["hour"], d["WAPE"], color=MODEL_COLOR[model],
                lw=1.4 if model == "seasonal_168h" else 1.8,
                ls="--" if model == "seasonal_168h" else "-")
        ends.append((model, d["hour"].iloc[-1], d["WAPE"].iloc[-1]))
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    order = sorted(range(len(ends)), key=lambda i: ends[i][2])
    placed, last = {}, None
    for i in order:
        yv = ends[i][2]
        if last is not None:
            yv = max(yv, last + 0.06 * span)
        placed[i] = last = yv
    for i, (model, x, _) in enumerate(ends):
        ax.annotate(SHORT_LABEL[model], (x, placed[i]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=6.8,
                    color=INK_2)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.5, 27.5)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("WAPE, test period")
    _legend(fig, KEY_MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def example_zones(test: pd.DataFrame, zones: pd.DataFrame) -> list[dict]:
    """Busiest, 75th-percentile and median zone by test-period pickups."""
    totals = test.groupby("zone_id")[TARGET].sum().sort_values(
        kind="stable"
    )
    names = zones.set_index("zone_id")
    picked = []
    for q in EXAMPLE_QUANTILES:
        zone = int(totals.index[round(q * (len(totals) - 1))])
        if zone in [p["zone_id"] for p in picked]:
            continue
        picked.append({
            "zone_id": zone,
            "quantile": q,
            "name": f"{names.loc[zone, 'zone']} "
                    f"({names.loc[zone, 'borough']})",
            "test_trips": int(totals[zone]),
        })
    return picked


def fig_actual_vs_predicted(test: pd.DataFrame, zones: pd.DataFrame,
                            winner: str) -> plt.Figure:
    picked = example_zones(test, zones)
    start, end = EXAMPLE_WEEK
    week = test[(test["pickup_hour"] >= start) & (test["pickup_hour"] < end)]
    fig, axes = plt.subplots(len(picked), 1, sharex=True,
                             figsize=(6.5, 1.9 * len(picked) + 0.5))
    axes = np.atleast_1d(axes)
    for ax, info in zip(axes, picked):
        d = week[week["zone_id"] == info["zone_id"]].sort_values(
            "pickup_hour"
        )
        ax.plot(d["pickup_hour"], d[TARGET], color=INK, lw=1.0,
                label="Actual")
        ax.plot(d["pickup_hour"], d[winner], color=MODEL_COLOR[winner],
                lw=1.4, label=f"{SHORT_LABEL[winner]} forecast")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel("Pickups / hour")
        ax.set_title(f"{info['name']}: {info['test_trips']:,} test pickups",
                     fontsize=8.0)
    axes[-1].set_xlim(start, end - pd.Timedelta(hours=1))
    axes[-1].xaxis.set_major_locator(DayLocator())
    axes[-1].xaxis.set_major_formatter(DateFormatter("%a %d %b"))
    fig.align_ylabels(axes)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def captions(hidden: list[str], winner: str, week_zones: list[dict]) -> dict:
    omitted = (
        f" Boroughs with under {100 * MIN_FIGURE_SHARE:.1f}% of test "
        f"pickups ({', '.join(hidden)}) are listed in error_analysis.md "
        "only." if hidden else ""
    )
    start, end = EXAMPLE_WEEK
    return {
        "fig4_01_model_metrics": (
            "MAE and WAPE of every demand model on validation (Sep-Oct "
            "2025; models fit on train) and test (Nov-Dec 2025; models "
            "refit on train + validation). Naive models need no fitting. "
            "DST transition hours are excluded."
        ),
        "fig4_02_wape_by_borough": (
            "Test-period WAPE by pickup borough for the same-hour-last-"
            "week baseline, Ridge, LightGBM and XGBoost." + omitted
        ),
        "fig4_03_wape_by_hour": (
            "Test-period WAPE by hour of day for the four key models. "
            "WAPE is pooled over all zones in each hour."
        ),
        "fig4_04_actual_vs_predicted": (
            f"Actual vs {SHORT_LABEL[winner]} 1-hour-ahead forecasts, "
            f"{start:%a %d %b} to {end - pd.Timedelta(days=1):%a %d %b %Y}"
            ", for representative zones by test-period pickups ("
            + "; ".join(
                f"{QUANTILE_ROLE[z['quantile']]}: {z['name']}"
                for z in week_zones
            ) + ")."
        ),
    }


def make_figures(rows, by_borough, by_hour, test, zones, winner,
                 fig_dir: Path) -> dict:
    fig_dir = Path(fig_dir)
    _, hidden = figure_boroughs(by_borough)
    texts = captions(hidden, winner, example_zones(test, zones))
    builders = {
        "fig4_01_model_metrics": lambda: fig_model_metrics(rows),
        "fig4_02_wape_by_borough": lambda: fig_wape_by_borough(by_borough),
        "fig4_03_wape_by_hour": lambda: fig_wape_by_hour(by_hour),
        "fig4_04_actual_vs_predicted": lambda: fig_actual_vs_predicted(
            test, zones, winner
        ),
    }
    paths = {}
    for name, build in builders.items():
        with plt.rc_context(RC):
            paths[name] = save(build(), fig_dir / f"{name}.png", DPI)
    lines = ["# Chapter 4 figures (Week 5)", ""]
    for i, (name, text) in enumerate(texts.items(), 1):
        lines += [f"**Figure 4.{i}** (`{name}.png`). {text}", ""]
    captions_path = fig_dir / CAPTIONS_NAME
    captions_path.write_text("\n".join(lines).rstrip("\n") + "\n")
    return {"figures": paths, "captions": captions_path, "texts": texts}


# ---------------------------------------------------------------- export
def export_forecast(test: pd.DataFrame, winner: str, row: dict,
                    agg_dir: Path, predictions_dir: Path) -> dict:
    """Compact test actual vs winner forecast for the Forecast Explorer."""
    agg_dir = Path(agg_dir)
    agg_dir.mkdir(parents=True, exist_ok=True)
    path = agg_dir / FORECAST_NAME
    tmp = path.with_name(f"{path.name}.tmp")
    out = test[KEYS].copy()
    out["predicted"] = np.round(test[winner].to_numpy(), FORECAST_DECIMALS)
    con = duckdb.connect()
    try:
        con.register("forecast_df", out)
        con.sql(
            "COPY (SELECT CAST(zone_id AS SMALLINT) AS zone_id, "
            f"pickup_hour, CAST({TARGET} AS INTEGER) AS actual, "
            "CAST(predicted AS FLOAT) AS predicted, "
            f"{DST_FLAG} FROM forecast_df ORDER BY zone_id, pickup_hour) "
            f"TO {sql_literal(tmp)} (FORMAT parquet, COMPRESSION zstd)"
        )
        schema = {
            r[0]: r[1] for r in con.sql(
                f"DESCRIBE SELECT * FROM read_parquet({sql_literal(tmp)})"
            ).fetchall()
        }
    finally:
        con.close()
    others = sum(
        p.stat().st_size for p in agg_dir.iterdir()
        if p.is_file() and not p.name.endswith(".tmp")
        and p.name not in (FORECAST_NAME, FORECAST_MANIFEST)
    )
    total_mb = (others + tmp.stat().st_size) / 1024**2
    if total_mb > SIZE_BUDGET_MB:
        tmp.unlink()
        raise EvaluateError(
            f"data/aggregates would be {total_mb:.1f} MB "
            f"(budget {SIZE_BUDGET_MB:.0f} MB)"
        )
    os.replace(tmp, path)
    source = prediction_path(winner, "test", predictions_dir)
    manifest = {
        "name": "forecast_test",
        "description": "Test-period (Nov-Dec 2025) actual vs 1-hour-ahead "
                       "forecast pickups per taxi zone and hour, overall "
                       "demand winner",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "path": _relative(path),
        "rows": int(len(out)),
        "zones": int(out["zone_id"].nunique()),
        "first_hour": f"{out['pickup_hour'].min():%Y-%m-%d %H:%M:%S}",
        "last_hour": f"{out['pickup_hour'].max():%Y-%m-%d %H:%M:%S}",
        "sort": ["zone_id", "pickup_hour"],
        "columns": schema,
        "column_notes": {
            "actual": f"{TARGET}: Yellow + Green + HVFHV pickups",
            "predicted": f"clipped at 0, rounded to {FORECAST_DECIMALS} "
                         "decimals (metrics use full precision)",
            DST_FLAG: "2025-11-02 01:00 holds two clock hours; excluded "
                      "from metrics",
        },
        "model": winner,
        "label": row["label"],
        "selected_by": "lowest validation MAE among LightGBM, XGBoost "
                       "and Ridge",
        "fit_on": row["fit_on"],
        "test_metrics": {
            k: row[k] for k in ("n", "n_nonzero", *METRIC_NAMES)
        },
        "mape_note": MAPE_NOTE,
        "source_predictions": _relative(source),
        "source_sha256": sha256(source),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "aggregates_folder_mb": round(total_mb, 2),
    }
    write_json(agg_dir / FORECAST_MANIFEST, manifest)
    return manifest


# -------------------------------------------------------------------- run
def run(
    features_dir: Path = FEATURES_DIR,
    predictions_dir: Path = PREDICTIONS_DIR,
    models_dir: Path = td.MODELS_DIR,
    tables_dir: Path = bl.TABLES_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
    agg_dir: Path = AGG_DIR,
) -> dict:
    started = time.perf_counter()
    agg_manifest = Path(agg_dir) / AGG_MANIFEST
    agg_before = agg_manifest.read_bytes() if agg_manifest.exists() else None
    zones = load_zones(Path(agg_dir) / ZONES_FILE)
    recorded, winner_info = recorded_rows(
        tables_dir, models_dir, features_dir
    )
    frames = load_frames(features_dir, predictions_dir)
    rows = metric_rows(frames, recorded)
    winner = check_winner(rows, winner_info)
    labels = {
        r["model"]: r["label"] for r in rows if r["split"] == "validation"
    }
    test = frames["test"]
    by_borough = group_errors(test, zones, "borough", labels)
    by_hour = group_errors(test, zones, "hour", labels)
    tables = write_tables(rows, by_borough, by_hour, winner, tables_dir)
    figures = make_figures(rows, by_borough, by_hour, test, zones, winner,
                           fig_dir)
    winner_test = next(
        r for r in rows if r["model"] == winner and r["split"] == "test"
    )
    forecast = export_forecast(test, winner, winner_test, agg_dir,
                               predictions_dir)
    after = agg_manifest.read_bytes() if agg_manifest.exists() else None
    if after != agg_before:
        raise EvaluateError(f"{agg_manifest} changed; it is not ours")
    return {
        "rows": rows,
        "winner": winner,
        "by_borough": by_borough,
        "by_hour": by_hour,
        "tables": tables,
        "figures": figures,
        "forecast": forecast,
        "seconds": round(time.perf_counter() - started, 1),
    }


def format_summary(result: dict) -> str:
    rows = {(r["model"], r["split"]): r for r in result["rows"]}
    lines = [
        f"{'model':<22}{'val MAE':>9}{'val WAPE':>10}"
        f"{'test MAE':>10}{'test WAPE':>11}",
    ]
    for model in MODEL_ORDER:
        v, t = rows[(model, "validation")], rows[(model, "test")]
        mark = "  <- winner" if model == result["winner"] else ""
        lines.append(
            f"{SHORT_LABEL[model]:<22}{v['MAE']:>9.3f}{v['WAPE']:>9.2f}%"
            f"{t['MAE']:>10.3f}{t['WAPE']:>10.2f}%{mark}"
        )
    lines += ["", "Test WAPE by borough:"]
    pivot = result["by_borough"].pivot(
        index="group", columns="model", values="WAPE"
    )
    order = list(dict.fromkeys(result["by_borough"]["group"]))
    for group in order:
        cells = "".join(
            f"{SHORT_LABEL[m]} {pivot.loc[group, m]:6.2f}%  "
            for m in KEY_MODELS
        )
        lines.append(f"  {group:<15}{cells}")
    f = result["forecast"]
    lines += [
        "",
        f"Forecast export: {f['path']} {f['rows']:,} rows, "
        f"{f['bytes'] / 1024**2:.2f} MB; data/aggregates now "
        f"{f['aggregates_folder_mb']:.2f} MB",
        f"Figures: {len(result['figures']['figures'])} PNGs, captions in "
        f"{_relative(result['figures']['captions'])}",
        f"Total {result['seconds']} s",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument(
        "--predictions-dir", type=Path, default=PREDICTIONS_DIR
    )
    parser.add_argument("--models-dir", type=Path, default=td.MODELS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=bl.TABLES_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--agg-dir", type=Path, default=AGG_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(
            args.features_dir.resolve(),
            args.predictions_dir.resolve(),
            args.models_dir.resolve(),
            args.tables_dir.resolve(),
            args.fig_dir.resolve(),
            args.agg_dir.resolve(),
        )
    except EvaluateError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
