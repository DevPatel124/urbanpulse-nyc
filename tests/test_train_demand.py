"""Tests for src/models/train_demand.py on the 4-zone synthetic store.

Reuses make_store from tests/test_baselines.py (exact feature-store
schema, DST rows, zero-heavy zone 1). Tree counts are capped low so the
full 2 x 6 search runs in a few seconds; protocol tests use 2 configs.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.eda.build_aggregates import sha256
from src.features import build_features as bf
from src.models import baselines as bl
from src.models import metrics as mt
from src.models import train_demand as td
from tests.test_baselines import N_Z, make_store

ROUNDS = 80
TRAIN_FIT_ROWS = 5_664 * N_Z - N_Z
VAL_ROWS = 1_464 * N_Z
TEST_SCORED = 1_464 * N_Z - N_Z
QUICK = {
    lib: [td.Config(lib, "l2", "shallow"), td.Config(lib, "poisson", "deep")]
    for lib in td.LIBRARIES
}


def dirs(root):
    return {k: root / k for k in ("models", "predictions", "tables")}


def prepare(root, **store_kwargs):
    """Synthetic store + Week 4 baselines (table and Ridge predictions)."""
    store = make_store(root / "store", **store_kwargs)
    d = dirs(root)
    assert bl.main([
        "--features-dir", str(store), "--tables-dir", str(d["tables"]),
        "--predictions-dir", str(d["predictions"]),
    ]) == 0
    return store, d


def quiet(*args, **kwargs):
    pass


def train(store, d, **kwargs):
    kwargs.setdefault("max_rounds", ROUNDS)
    kwargs.setdefault("log", quiet)
    return td.run(
        store, d["models"], d["predictions"], d["tables"], **kwargs
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    store, d = prepare(tmp_path_factory.mktemp("demand"))
    return store, d, train(store, d)


def rows_by(result):
    return {(r["model"], r["split"]): r for r in result["rows"]}


# ----------------------------------------------------------- contract
def test_feature_contract():
    assert len(td.MODEL_FEATURES) == 20
    assert "month" not in td.MODEL_FEATURES
    assert td.MODEL_FEATURES == [
        c for c in bf.FEATURE_COLUMNS if c != "month"
    ]
    assert td.CATEGORICAL == [
        "hour", "day_of_week", "zone_id", "borough_code",
        "service_zone_code",
    ]
    assert set(td.CATEGORICAL) <= set(td.MODEL_FEATURES)


@pytest.mark.parametrize("library", td.LIBRARIES)
def test_search_space(library):
    configs = td.search_space(library)
    assert len(configs) == 6 == len(set(configs))
    assert {c.objective for c in configs} == {"l2", "poisson"}
    assert len({c.profile for c in configs}) == 3
    for cfg in configs:
        params = cfg.params()
        assert params["seed"] == td.SEED
        assert params["objective"] == (
            td.NATIVE_OBJECTIVE[library][cfg.objective]
        )
        metric = "metric" if library == "lightgbm" else "eval_metric"
        assert params[metric] in ("l1", "mae")
    assert td.Config(library, "l2", "deep").params(threads=3)[
        "num_threads" if library == "lightgbm" else "nthread"
    ] == 3


def test_fit_needs_exactly_one_mode(trained):
    store, _, _ = trained
    frame = mt.load_split("train", features_dir=store)
    levels = td.category_levels(frame)
    cfg = td.Config("lightgbm", "l2", "shallow")
    with pytest.raises(ValueError):
        td.fit(cfg, frame, levels)
    with pytest.raises(ValueError):
        td.fit(cfg, frame, levels, validation=frame, n_trees=5)


def test_xgb_categories_fixed_from_train(trained):
    store, _, _ = trained
    train_frame = mt.load_split("train", features_dir=store)
    levels = td.category_levels(train_frame)
    one_zone = train_frame[train_frame["zone_id"] == 132]
    out = td.xgb_frame(one_zone, levels)
    assert list(out.columns) == td.MODEL_FEATURES
    for col in td.CATEGORICAL:
        assert isinstance(out[col].dtype, pd.CategoricalDtype)
        assert list(out[col].cat.categories) == levels[col]
    assert levels["hour"] == list(range(24))
    assert levels["zone_id"] == [1, 132, 161, 230]


def test_unseen_level_rejected(trained):
    store, _, _ = trained
    frame = mt.load_split("validation", features_dir=store)
    levels = td.category_levels(frame)
    levels["zone_id"] = [1, 132, 161]
    with pytest.raises(td.DemandError, match="unseen levels \\[230\\]"):
        td.check_levels(frame, levels, "validation")


# ----------------------------------------------------------- protocol
def test_scored_rows_follow_protocol(trained):
    _, _, result = trained
    rows = rows_by(result)
    for lib in td.LIBRARIES:
        assert rows[(lib, "validation")]["n"] == VAL_ROWS
        assert rows[(lib, "test")]["n"] == TEST_SCORED
        assert rows[(lib, "validation")]["fit_on"] == "train"
        assert rows[(lib, "test")]["fit_on"] == "train+validation"


def test_check_scored_rejects_wrong_count(trained):
    store, _, _ = trained
    frame = mt.load_split("test", features_dir=store)
    with pytest.raises(td.DemandError, match="expected"):
        td.check_scored({"n": len(frame)}, frame, "test")
    td.check_scored({"n": TEST_SCORED}, frame, "test")


def test_winner_per_library_is_lowest_validation_mae(trained):
    _, _, result = trained
    rows = rows_by(result)
    for lib in td.LIBRARIES:
        search = result["entries"][f"demand_{lib}"]["search"]
        assert len(search) == 6
        best = min(search, key=lambda s: s["MAE"])
        assert [s["selected"] for s in search].count(True) == 1
        assert best["selected"]
        assert rows[(lib, "validation")]["MAE"] == pytest.approx(
            best["MAE"]
        )
        assert result["entries"][f"demand_{lib}"]["best_iteration"] == (
            best["n_trees"]
        )
        assert all(1 <= s["n_trees"] <= ROUNDS for s in search)


def test_fit_sizes_and_fixed_refit(tmp_path, monkeypatch):
    store, d = prepare(tmp_path)
    calls = []
    original = td.fit

    def spy(cfg, train_frame, levels, validation=None, n_trees=None,
            **kwargs):
        out = original(cfg, train_frame, levels, validation, n_trees,
                       **kwargs)
        calls.append((cfg.library, len(train_frame),
                      validation is not None, n_trees, out[1]))
        return out

    monkeypatch.setattr(td, "fit", spy)
    result = train(store, d, configs=QUICK)
    for lib in td.LIBRARIES:
        lib_calls = [c for c in calls if c[0] == lib]
        assert [c[1:3] for c in lib_calls] == [
            (TRAIN_FIT_ROWS, True), (TRAIN_FIT_ROWS, True),
            (TRAIN_FIT_ROWS + VAL_ROWS, False),
        ]
        chosen = result["entries"][f"demand_{lib}"]["best_iteration"]
        assert lib_calls[-1][3] == chosen
        assert chosen in {c[4] for c in lib_calls[:2]}
        assert result["entries"][f"demand_{lib}"]["fit_rows"] == {
            "train": TRAIN_FIT_ROWS,
            "train+validation": TRAIN_FIT_ROWS + VAL_ROWS,
        }


def test_tuning_never_sees_test(tmp_path):
    """Scaling test targets changes test scores only; same choices."""
    runs = []
    for name, scale in (("a", 1), ("b", 50)):
        store, d = prepare(tmp_path / name, test_scale=scale)
        runs.append(train(store, d, configs=QUICK))
    before, after = (rows_by(r) for r in runs)
    for lib in td.LIBRARIES:
        key = f"demand_{lib}"
        searches = [
            [{k: v for k, v in s.items() if k != "seconds"}
             for s in r["entries"][key]["search"]]
            for r in runs
        ]
        assert searches[0] == searches[1]
        assert after[(lib, "validation")] == before[(lib, "validation")]
        assert after[(lib, "test")]["MAE"] > before[(lib, "test")]["MAE"]


# -------------------------------------------------------- predictions
def test_predictions_saved_per_zone_hour(trained):
    store, d, result = trained
    rows = rows_by(result)
    for lib in td.LIBRARIES:
        for split in ("validation", "test"):
            frame = mt.load_split(split, features_dir=store)
            pred = mt.load_predictions(lib, split, d["predictions"])
            assert list(pred.columns) == mt.PREDICTION_COLUMNS
            keys = ["zone_id", "pickup_hour", mt.TARGET, mt.DST_FLAG]
            pd.testing.assert_frame_equal(pred[keys], frame[keys])
            assert (pred[mt.PREDICTION] >= 0).all()
            scores = mt.evaluate(pred, pred[mt.PREDICTION])
            for key in ("n", *mt.METRIC_NAMES):
                assert scores[key] == pytest.approx(rows[(lib, split)][key])
    names = sorted(p.name for p in d["predictions"].iterdir())
    assert names == sorted(
        f"{m}_{s}.parquet" for m in ("lightgbm", "ridge", "xgboost")
        for s in ("test", "validation")
    )


def test_serialized_models_reproduce_test(trained):
    store, d, result = trained
    frame = mt.load_split("test", features_dir=store)
    for lib in td.LIBRARIES:
        entry = result["entries"][f"demand_{lib}"]
        path = d["models"] / td.MODEL_FILES[lib]
        assert path.exists()
        assert entry["sha256"] == sha256(path)
        booster = td.load_model(lib, path)
        again = td.predict(
            lib, booster, frame, entry["category_levels"],
            entry["best_iteration"],
        )
        saved = mt.load_predictions(lib, "test", d["predictions"])
        np.testing.assert_allclose(
            again, saved[mt.PREDICTION], rtol=1e-6, atol=1e-6
        )
    assert td.MODEL_FILES == {
        "lightgbm": "demand_lightgbm.txt",
        "xgboost": "demand_xgboost.json",
    }


def test_prediction_io_guards(tmp_path, trained):
    store, _, _ = trained
    frame = mt.load_split("validation", features_dir=store)
    with pytest.raises(ValueError):
        mt.save_predictions(frame, np.zeros(3), "m", "validation", tmp_path)
    with pytest.raises(ValueError):
        mt.save_predictions(
            frame, np.full(len(frame), np.nan), "m", "validation", tmp_path
        )
    with pytest.raises(ValueError):
        mt.prediction_path("m", "train", tmp_path)
    with pytest.raises(FileNotFoundError):
        mt.load_predictions("m", "test", tmp_path)


# ----------------------------------------------------------- manifest
def test_manifest_contents(trained):
    store, d, result = trained
    on_disk = json.loads((d["models"] / td.MODELS_MANIFEST).read_text())
    assert on_disk == result["manifest"]
    inputs = td.input_hashes(store)
    assert inputs["test"] == sha256(mt.split_path("test", store))
    for lib in td.LIBRARIES:
        entry = on_disk["models"][f"demand_{lib}"]
        assert entry["features"] == td.MODEL_FEATURES
        assert entry["categorical_features"] == td.CATEGORICAL
        assert entry["inputs_sha256"] == inputs
        assert entry["params"]["seed"] == td.SEED
        assert entry["commit"] == (entry["bytes"] < td.COMMIT_LIMIT_BYTES)
        assert f"{entry['best_iteration']:,} trees" in entry["label"]
        assert set(entry["metrics"]) == {"validation", "test"}
        assert entry["metrics"]["test"]["n"] == TEST_SCORED


def test_overall_winner_is_lowest_validation_mae(trained):
    _, d, result = trained
    winner = result["manifest"]["demand_winner"]
    maes = winner["validation_MAE"]
    assert set(maes) == {"lightgbm", "ridge", "xgboost"}
    assert winner["model"] == min(maes, key=maes.get)
    assert winner["complete"]
    ridge = pd.read_csv(d["tables"] / bl.CSV_NAME)
    ridge = ridge[(ridge["model"] == "ridge")
                  & (ridge["split"] == "validation")]
    assert maes["ridge"] == pytest.approx(ridge["MAE"].item())
    for split, rel in winner["predictions"].items():
        assert rel.endswith(f"{winner['model']}_{split}.parquet")


def test_overall_winner_rule():
    assert td.overall_winner(
        {"lightgbm": 3.0, "xgboost": 2.9, "ridge": 3.5}
    ) == "xgboost"
    assert td.overall_winner({"xgboost": 1.0, "lightgbm": 1.0}) == "lightgbm"
    with pytest.raises(td.DemandError):
        td.overall_winner({})


def test_manifest_merges_and_drops_stale_entries(tmp_path):
    store, d = prepare(tmp_path)
    d["models"].mkdir(parents=True)
    other = {"task": "trip_duration", "library": "lightgbm"}
    stale = {
        "task": "demand_forecast", "library": "xgboost",
        "inputs_sha256": {"train": "old"},
        "metrics": {"validation": {"MAE": 0.0}}, "search": [],
    }
    (d["models"] / td.MODELS_MANIFEST).write_text(json.dumps(
        {"models": {"duration_lightgbm": other, "demand_xgboost": stale}}
    ))
    result = train(store, d, libraries=("lightgbm",), configs=QUICK)
    manifest = result["manifest"]
    assert manifest["models"]["duration_lightgbm"] == other
    winner = manifest["demand_winner"]
    assert set(winner["validation_MAE"]) == {"lightgbm", "ridge"}
    assert not winner["complete"]
    tuning = pd.read_csv(d["tables"] / td.TUNING_CSV)
    assert set(tuning["library"]) == {"lightgbm"}
    again = train(store, d, libraries=("xgboost",), configs=QUICK)
    assert again["manifest"]["demand_winner"]["complete"]
    assert set(again["manifest"]["models"]) == {
        "demand_lightgbm", "demand_xgboost", "duration_lightgbm",
    }


def test_tuning_tables(trained):
    _, d, _ = trained
    csv = pd.read_csv(d["tables"] / td.TUNING_CSV)
    assert list(csv.columns) == td.TUNING_COLUMNS
    assert len(csv) == 12
    assert csv.groupby("library")["selected"].sum().to_dict() == {
        "lightgbm": 1, "xgboost": 1,
    }
    md = (d["tables"] / td.TUNING_MD).read_text()
    assert md.count("(selected)") == 2
    assert "Overall demand winner" in md
    assert "month dropped" in md
    assert md.endswith("\n") and not md.endswith("\n\n")


# ------------------------------------------------------------- inputs
def test_requires_baseline_table(tmp_path):
    store = make_store(tmp_path / "store")
    with pytest.raises(td.DemandError, match="src.models.baselines"):
        train(store, dirs(tmp_path))


def test_requires_model_features(tmp_path):
    store, d = prepare(tmp_path)
    path = store / bf.MANIFEST_FILENAME
    manifest = json.loads(path.read_text())
    manifest["feature_columns"].remove("is_weekend")
    path.write_text(json.dumps(manifest))
    with pytest.raises(td.DemandError, match="is_weekend"):
        train(store, d)


def test_changed_store_rejected(tmp_path):
    store, d = prepare(tmp_path)
    with mt.split_path("validation", store).open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(td.DemandError, match="changed"):
        train(store, d)


def test_main(tmp_path, capsys):
    store, d = prepare(tmp_path)
    capsys.readouterr()
    args = [
        "--features-dir", str(store), "--models-dir", str(d["models"]),
        "--predictions-dir", str(d["predictions"]),
        "--tables-dir", str(d["tables"]), "--max-rounds", "20",
        "--libraries", "lightgbm",
    ]
    assert td.main(args) == 0
    out = capsys.readouterr().out
    assert "Overall demand winner" in out
    assert "not all libraries trained" in out
    assert "demand_lightgbm.txt" in out
    assert td.main(["--features-dir", str(tmp_path / "missing")]) == 1
    assert "[FAIL]" in capsys.readouterr().err
