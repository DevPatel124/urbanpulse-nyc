"""Tests for src/models/evaluate.py on the 4-zone synthetic store.

Builds the full Week 4-5 chain in a temp dir with the existing helpers:
make_store (feature store), make_zones (zones.parquet), baselines.main
(table + Ridge predictions) and train_demand.run (2 configs per library,
few trees), then evaluates it.
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.models import baselines as bl
from src.models import evaluate as ev
from src.models import metrics as mt
from src.models import train_demand as td
from tests.test_baselines import N_Z, make_store
from tests.test_build_features import make_zones

QUICK = {
    lib: [td.Config(lib, "l2", "shallow"), td.Config(lib, "poisson", "deep")]
    for lib in td.LIBRARIES
}
TEST_ROWS = 1_464 * N_Z
TEST_SCORED = TEST_ROWS - N_Z
AGG_MANIFEST_TEXT = '{"owner": "build_aggregates"}\n'


def quiet(*args, **kwargs):
    pass


def build_chain(root):
    d = {k: root / k for k in (
        "store", "predictions", "models", "tables", "figures", "agg",
    )}
    make_store(d["store"])
    assert bl.main([
        "--features-dir", str(d["store"]),
        "--tables-dir", str(d["tables"]),
        "--predictions-dir", str(d["predictions"]),
    ]) == 0
    td.run(d["store"], d["models"], d["predictions"], d["tables"],
           max_rounds=40, configs=QUICK, log=quiet)
    d["agg"].mkdir()
    make_zones(d["agg"] / ev.ZONES_FILE)
    (d["agg"] / ev.AGG_MANIFEST).write_text(AGG_MANIFEST_TEXT)
    return d


def evaluate_chain(d):
    return ev.run(d["store"], d["predictions"], d["models"], d["tables"],
                  d["figures"], d["agg"])


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    d = build_chain(tmp_path_factory.mktemp("eval"))
    return d, evaluate_chain(d)


def by_key(rows):
    return {(r["model"], r["split"]): r for r in rows}


# ------------------------------------------------------- metrics table
def test_combined_table_has_every_model(chain):
    d, result = chain
    csv = pd.read_csv(d["tables"] / ev.METRICS_CSV)
    assert list(csv.columns) == bl.CSV_COLUMNS
    assert csv["model"].drop_duplicates().tolist() == list(ev.MODEL_ORDER)
    assert len(csv) == 12
    rows = by_key(result["rows"])
    for model in ev.MODEL_ORDER:
        assert rows[(model, "validation")]["n"] == TEST_ROWS
        assert rows[(model, "test")]["n"] == TEST_SCORED


def test_rows_match_recorded_sources(chain):
    d, result = chain
    rows = by_key(result["rows"])
    baseline = pd.read_csv(d["tables"] / bl.CSV_NAME)
    for rec in baseline.to_dict("records"):
        got = rows[(rec["model"], rec["split"])]
        assert got["label"] == rec["label"]
        assert got["fit_on"] == rec["fit_on"]
        for key in mt.METRIC_NAMES:
            assert got[key] == pytest.approx(rec[key], abs=1e-4)
    manifest = json.loads((d["models"] / td.MODELS_MANIFEST).read_text())
    for lib in td.LIBRARIES:
        entry = manifest["models"][f"demand_{lib}"]
        for split in ev.EVAL_SPLITS:
            got = rows[(lib, split)]
            assert got["label"] == entry["label"]
            assert got["MAE"] == pytest.approx(
                entry["metrics"][split]["MAE"]
            )


def test_winner_matches_manifest(chain):
    d, result = chain
    manifest = json.loads((d["models"] / td.MODELS_MANIFEST).read_text())
    assert result["winner"] == manifest["demand_winner"]["model"]
    val = {
        r["model"]: r["MAE"] for r in result["rows"]
        if r["split"] == "validation" and r["model"] in ev.SAVED_MODELS
    }
    assert result["winner"] == min(val, key=val.get)
    with pytest.raises(ev.EvaluateError, match="not the lowest"):
        other = next(m for m in ev.SAVED_MODELS if m != result["winner"])
        ev.check_winner(result["rows"], {"model": other})


def test_metrics_markdown(chain):
    d, result = chain
    md = (d["tables"] / ev.METRICS_MD).read_text()
    assert "| Model | Validation MAE |" in md
    assert md.count("(overall winner)") == 1
    assert "actual > 0" in md
    assert "lower)" in md
    assert md.endswith("\n") and not md.endswith("\n\n")


# ------------------------------------------------------- error analysis
@pytest.mark.parametrize("dimension", ["borough", "hour"])
def test_group_errors_add_up(chain, dimension):
    _, result = chain
    errors = result[f"by_{dimension}"]
    rows = by_key(result["rows"])
    assert set(errors["model"]) == set(ev.KEY_MODELS)
    for model in ev.KEY_MODELS:
        g = errors[errors["model"] == model]
        assert g["n"].sum() == TEST_SCORED
        assert g["share_of_actual"].sum() == pytest.approx(1.0)
        wape = 100 * g["abs_err_sum"].sum() / g["actual_sum"].sum()
        assert wape == pytest.approx(rows[(model, "test")]["WAPE"])
        mae = g["abs_err_sum"].sum() / g["n"].sum()
        assert mae == pytest.approx(rows[(model, "test")]["MAE"])
    groups = errors["group"].drop_duplicates().tolist()
    if dimension == "hour":
        assert groups == [str(h) for h in range(24)]
    else:
        assert groups == ["Manhattan", "Queens", "Bronx", "EWR"]


def test_group_errors_drop_dst(chain):
    d, result = chain
    frame = ev.load_frames(d["store"], d["predictions"])["test"]
    assert frame[mt.DST_FLAG].sum() == N_Z
    hour1 = result["by_hour"]
    hour1 = hour1[(hour1["group"] == "1") & (hour1["model"] == "ridge")]
    assert hour1["n"].item() == 61 * N_Z - N_Z


def test_error_files(chain):
    d, _ = chain
    borough = pd.read_csv(d["tables"] / ev.BOROUGH_CSV)
    hour = pd.read_csv(d["tables"] / ev.HOUR_CSV)
    assert len(borough) == 4 * 4 and len(hour) == 24 * 4
    md = (d["tables"] / ev.ERROR_MD).read_text()
    assert "## By pickup borough" in md and "## By hour of day" in md
    assert "Same hour last week WAPE" in md
    assert md.endswith("\n") and not md.endswith("\n\n")


# ---------------------------------------------------------------- figures
def test_figures_at_300_dpi(chain):
    d, result = chain
    names = sorted(p.name for p in d["figures"].glob("*.png"))
    assert names == [
        "fig4_01_model_metrics.png", "fig4_02_wape_by_borough.png",
        "fig4_03_wape_by_hour.png", "fig4_04_actual_vs_predicted.png",
    ]
    for name in names:
        with Image.open(d["figures"] / name) as img:
            assert round(img.info["dpi"][0]) == 300
    text = (d["figures"] / ev.CAPTIONS_NAME).read_text()
    assert text.count("**Figure 4.") == 4
    assert "busiest:" in text


def test_example_zones_are_deterministic(chain):
    d, result = chain
    zones = ev.load_zones(d["agg"] / ev.ZONES_FILE)
    test = ev.load_frames(d["store"], d["predictions"])["test"]
    picked = ev.example_zones(test, zones)
    totals = test.groupby("zone_id")[mt.TARGET].sum()
    assert picked[0]["zone_id"] == totals.idxmax()
    assert picked[0]["test_trips"] == totals.max()
    assert len({p["zone_id"] for p in picked}) == len(picked)
    assert picked == ev.example_zones(test, zones)


def test_small_boroughs_left_to_table(chain):
    _, result = chain
    errors = result["by_borough"].copy()
    errors.loc[errors["group"] == "EWR", "share_of_actual"] = 0.0005
    shown, hidden = ev.figure_boroughs(errors)
    assert hidden == ["EWR"] and "EWR" not in shown


# ----------------------------------------------------------------- export
def test_forecast_export(chain):
    d, result = chain
    path = d["agg"] / ev.FORECAST_NAME
    con = duckdb.connect()
    described = con.sql(
        f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')"
    ).fetchall()
    schema = {r[0]: r[1] for r in described}
    out = con.sql(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    con.close()
    assert schema == {
        "zone_id": "SMALLINT", "pickup_hour": "TIMESTAMP",
        "actual": "INTEGER", "predicted": "FLOAT",
        mt.DST_FLAG: "BOOLEAN",
    }
    assert len(out) == TEST_ROWS
    keys = out[["zone_id", "pickup_hour"]]
    assert keys.equals(keys.sort_values(["zone_id", "pickup_hour"])
                       .reset_index(drop=True))
    winner = mt.load_predictions(result["winner"], "test", d["predictions"])
    merged = out.merge(winner, on=["zone_id", "pickup_hour"])
    assert len(merged) == TEST_ROWS
    assert (merged["actual"] == merged[mt.TARGET]).all()
    np.testing.assert_allclose(merged["predicted"], merged[mt.PREDICTION],
                               atol=0.006)
    assert (out["predicted"] >= 0).all()


def test_forecast_manifest(chain):
    d, result = chain
    manifest = json.loads((d["agg"] / ev.FORECAST_MANIFEST).read_text())
    assert manifest == result["forecast"]
    assert manifest["model"] == result["winner"]
    assert manifest["rows"] == TEST_ROWS
    assert manifest["test_metrics"]["n"] == TEST_SCORED
    assert manifest["columns"]["predicted"] == "FLOAT"
    assert manifest["sha256"] == ev.sha256(d["agg"] / ev.FORECAST_NAME)
    assert (d["agg"] / ev.AGG_MANIFEST).read_text() == AGG_MANIFEST_TEXT
    assert not list(d["agg"].glob("*.tmp"))


def test_size_budget_enforced(chain, tmp_path, monkeypatch):
    d, result = chain
    test = ev.load_frames(d["store"], d["predictions"])["test"]
    row = by_key(result["rows"])[(result["winner"], "test")]
    monkeypatch.setattr(ev, "SIZE_BUDGET_MB", 0.0001)
    with pytest.raises(ev.EvaluateError, match="budget"):
        ev.export_forecast(test, result["winner"], row, tmp_path,
                           d["predictions"])
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------ guard rails
def test_stale_predictions_rejected(tmp_path):
    d = build_chain(tmp_path)
    frame = mt.load_split("test", features_dir=d["store"])
    mt.save_predictions(frame, np.zeros(len(frame)), "lightgbm", "test",
                        d["predictions"])
    with pytest.raises(ev.EvaluateError, match="lightgbm/test"):
        evaluate_chain(d)


def test_missing_library_rejected(tmp_path):
    d = build_chain(tmp_path)
    path = d["models"] / td.MODELS_MANIFEST
    manifest = json.loads(path.read_text())
    del manifest["models"]["demand_xgboost"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ev.EvaluateError, match="--libraries xgboost"):
        evaluate_chain(d)


def test_missing_predictions_rejected(tmp_path):
    d = build_chain(tmp_path)
    mt.prediction_path("ridge", "validation", d["predictions"]).unlink()
    with pytest.raises(ev.EvaluateError, match="ridge_validation"):
        evaluate_chain(d)


def test_main(chain, tmp_path, capsys):
    d, _ = chain
    args = [
        "--features-dir", str(d["store"]),
        "--predictions-dir", str(d["predictions"]),
        "--models-dir", str(d["models"]),
        "--tables-dir", str(d["tables"]),
        "--fig-dir", str(tmp_path / "f"),
        "--agg-dir", str(d["agg"]),
    ]
    assert ev.main(args) == 0
    out = capsys.readouterr().out
    assert "<- winner" in out
    assert "Forecast export" in out
    assert ev.main(["--models-dir", str(tmp_path / "none"),
                    "--agg-dir", str(d["agg"]),
                    "--tables-dir", str(d["tables"]),
                    "--features-dir", str(d["store"])]) == 1
    assert "[FAIL]" in capsys.readouterr().err
