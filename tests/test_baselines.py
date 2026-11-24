"""Tests for src/models/baselines.py on a small synthetic feature store.

The store has the exact schema of build_features (checked below) but
only four zones, so the Ridge grid fits in well under a second. Its
features are built with pandas shift/rolling on a Poisson series with a
daily cycle; zone 1 is zero-heavy.
"""

from __future__ import annotations

import json
import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor

from src.eda.build_aggregates import HOLIDAYS_2025, sha256
from src.features import build_features as bf
from src.models import baselines as bl
from src.models import metrics as mt

ZONES = {1: (2, 2, 0), 132: (4, 0, 0), 161: (3, 3, 1), 230: (3, 3, 1)}
N_Z = len(ZONES)
DST = [pd.Timestamp("2025-03-09 02:00"), pd.Timestamp("2025-11-02 01:00")]
HEAVY_RATES = {1: 0.3, 132: 1_500.0, 161: 300.0, 230: 20.0}


def zone_frame(zone, codes, rng, scale_from=None, scale=1, heavy=False):
    hours = pd.date_range(
        "2025-01-01", "2026-01-01", freq="h", inclusive="left"
    )
    base = HEAVY_RATES[zone] if heavy else 5 + 0.15 * zone
    lam = base * (1 + 0.8 * np.sin(2 * np.pi * (hours.hour - 6) / 24))
    y = rng.poisson(lam).astype(np.int64)
    if zone == 1 and not heavy:
        y[rng.random(len(y)) < 0.6] = 0
    if scale_from is not None:
        y[hours >= scale_from] *= scale
    s = pd.Series(y, index=hours, dtype="float64")
    df = pd.DataFrame({
        "zone_id": zone, "pickup_hour": hours, mt.TARGET: y,
        mt.DST_FLAG: hours.isin(DST),
    })
    for h in bf.LAGS:
        df[f"lag_{h}h"] = s.shift(h).to_numpy()
    past = s.shift(1)
    for w in bf.WINDOWS:
        df[f"roll_mean_{w}h"] = past.rolling(w).mean().to_numpy()
        df[f"roll_std_{w}h"] = past.rolling(w).std().to_numpy()
    df["hour"] = hours.hour
    df["day_of_week"] = hours.day_of_week
    df["month"] = hours.month
    df["is_weekend"] = (hours.day_of_week >= 5).astype(int)
    df["is_holiday"] = pd.Index(hours.date).isin(
        list(HOLIDAYS_2025)
    ).astype(int)
    b, sz, cbd = codes
    df["borough_code"], df["service_zone_code"], df["is_cbd"] = b, sz, cbd
    return df


def make_store(root, seed=7, test_scale=1, heavy=False):
    """Write train/validation/test + manifest like build_features."""
    rng = np.random.default_rng(seed)
    scale_from = mt.SPLITS["test"][0] if test_scale != 1 else None
    full = pd.concat(
        [zone_frame(z, c, rng, scale_from, test_scale, heavy)
         for z, c in ZONES.items()],
        ignore_index=True,
    )
    root.mkdir(parents=True, exist_ok=True)
    cols = ", ".join(
        f"CAST({c} AS {bf.COLUMN_TYPES[c]}) AS {c}"
        for c in bf.STORE_COLUMNS
    )
    con = duckdb.connect()
    con.register("full_df", full)
    splits = {}
    for split, (start, end) in mt.SPLITS.items():
        path = mt.split_path(split, root)
        con.sql(
            f"COPY (SELECT {cols} FROM full_df "
            f"WHERE pickup_hour >= TIMESTAMP '{start}' "
            f"AND pickup_hour < TIMESTAMP '{end}' "
            "ORDER BY pickup_hour, zone_id) "
            f"TO {bf.sql_literal(path)} "
            "(FORMAT parquet)"
        )
        splits[split] = {"sha256": sha256(path)}
    con.close()
    manifest = {"feature_columns": bf.FEATURE_COLUMNS, "splits": splits}
    (root / bf.MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return root


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return make_store(tmp_path_factory.mktemp("store"))


@pytest.fixture(scope="module")
def result(store):
    return bl.run(store, alphas=(0.1, 10.0))


def test_small_store_matches_real_schema(store):
    con = duckdb.connect()
    for split in mt.SPLITS:
        path = mt.split_path(split, store).as_posix()
        cols = con.sql(f"DESCRIBE SELECT * FROM '{path}'").fetchall()
        assert {c[0]: c[1] for c in cols} == {
            c: bf.COLUMN_TYPES[c] for c in bf.STORE_COLUMNS
        }
        (nulls,) = con.sql(
            f"SELECT count(*) FROM '{path}' WHERE "
            + " OR ".join(f"{c} IS NULL" for c in bf.STORE_COLUMNS)
        ).fetchall()[0]
        assert nulls == 0
    con.close()


def test_ridge_inputs_exclude_zone_id_and_month():
    assert "zone_id" not in bl.RIDGE_COLUMNS
    assert "month" not in bl.RIDGE_COLUMNS
    assert bl.RIDGE_NUMERIC == bf.LAG_FEATURES + bf.ROLLING_FEATURES
    assert bl.RIDGE_ONEHOT == [
        "hour", "day_of_week", "borough_code", "service_zone_code",
    ]
    assert set(bl.RIDGE_COLUMNS) <= set(bf.FEATURE_COLUMNS)


def test_naive_rows_equal_lag_columns(store, result):
    rows = {(r["model"], r["split"]): r for r in result["rows"]}
    for split in ("validation", "test"):
        frame = mt.load_split(split, features_dir=store)
        for model, (_, column) in bl.NAIVE_MODELS.items():
            want = mt.compute_metrics(
                frame[mt.TARGET], frame[column],
                exclude=frame[mt.DST_FLAG],
            )
            got = rows[(model, split)]
            for key in mt.METRIC_NAMES:
                assert got[key] == pytest.approx(want[key])
            assert got["fit_on"] == "none"


def test_dst_rows_excluded_from_scores(result):
    rows = {(r["model"], r["split"]): r for r in result["rows"]}
    assert rows[("ridge", "validation")]["n"] == 1_464 * N_Z
    assert rows[("ridge", "test")]["n"] == 1_464 * N_Z - N_Z
    assert rows[("persistence_1h", "test")]["n"] == 1_464 * N_Z - N_Z


def test_best_is_lowest_validation_mae(result):
    best = min(result["tuning"], key=lambda g: g["MAE"])
    assert result["best"] == {
        "transform": best["transform"], "alpha": best["alpha"],
    }
    assert len(result["tuning"]) == len(bl.TRANSFORMS) * 2
    ridge_val = [r for r in result["rows"]
                 if r["model"] == "ridge" and r["split"] == "validation"]
    assert ridge_val[0]["MAE"] == pytest.approx(best["MAE"])


def test_ridge_beats_naive_on_validation(result):
    rows = {(r["model"], r["split"]): r for r in result["rows"]}
    ridge = rows[("ridge", "validation")]["MAE"]
    assert ridge < rows[("persistence_1h", "validation")]["MAE"]


def test_fit_sizes_follow_protocol(store, monkeypatch):
    sizes = []
    original = bl.make_ridge

    def spy(alpha, transform):
        model = original(alpha, transform)
        fit = model.fit

        def recording_fit(X, y):
            sizes.append(len(y))
            return fit(X, y)

        model.fit = recording_fit
        return model

    monkeypatch.setattr(bl, "make_ridge", spy)
    bl.run(store, alphas=(1.0,))
    train_rows = 5_664 * N_Z - N_Z
    assert sizes[:2] == [train_rows, train_rows]
    assert sizes[2:] == [train_rows + 1_464 * N_Z]


def test_tuning_never_sees_test(tmp_path, result):
    """Scaling the test targets changes only the test rows."""
    shifted = bl.run(make_store(tmp_path, test_scale=50),
                     alphas=(0.1, 10.0))
    assert shifted["best"] == result["best"]
    assert shifted["tuning"] == result["tuning"]
    before = {(r["model"], r["split"]): r for r in result["rows"]}
    after = {(r["model"], r["split"]): r for r in shifted["rows"]}
    for key, row in before.items():
        if key[1] == "validation":
            assert after[key] == row
        else:
            assert after[key]["MAE"] > row["MAE"]


def test_predictions_clipped_at_zero(store):
    train = mt.load_split("train", features_dir=store)
    frame = mt.load_split("validation", features_dir=store)
    for transform in bl.TRANSFORMS:
        model = bl.fit_ridge([train], 1.0, transform)
        pred = bl.predict(model, frame)
        assert pred.shape == (len(frame),)
        assert (pred >= 0).all()
        assert np.isfinite(pred).all()


def test_log1p_model_fits_on_log_scale(store):
    train = mt.load_split("train", features_dir=store)
    model = bl.fit_ridge([train], 1.0, "log1p")
    assert isinstance(model, TransformedTargetRegressor)
    inner = model.regressor_.predict(bl.design(train))
    target = np.log1p(train[mt.TARGET].to_numpy(dtype=float))
    assert abs(inner.mean() - target.mean()) < 0.05
    with pytest.raises(ValueError):
        bl.make_ridge(1.0, "sqrt")


def test_onehot_columns(store):
    train = mt.load_split("train", features_dir=store)
    model = bl.fit_ridge([train], 1.0, "raw")
    names = model.named_steps["features"].get_feature_names_out()
    assert sum(n.startswith("onehot__hour_") for n in names) == 23
    assert sum(n.startswith("onehot__day_of_week_") for n in names) == 6
    assert sum(n.startswith("scale__") for n in names) == 12
    assert "binary__is_holiday" in names
    assert not any("zone_id" in n or "month" in n for n in names)


def test_write_tables(tmp_path, result):
    paths = bl.write_tables(result, tmp_path)
    csv = pd.read_csv(paths["csv"])
    assert list(csv.columns) == bl.CSV_COLUMNS
    assert len(csv) == 8
    assert set(csv["split"]) == {"validation", "test"}
    assert csv.loc[csv["model"] == "ridge", "fit_on"].tolist() == [
        "train", "train+validation",
    ]
    md = paths["md"].read_text()
    assert "| Model | Validation MAE |" in md
    assert "(selected)" in md
    assert "actual > 0" in md
    assert md.count("\n| raw") + md.count("\n| log1p") == 4
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_check_store_missing_manifest(tmp_path):
    with pytest.raises(bl.BaselineError, match="not found"):
        bl.check_store(tmp_path)


def test_check_store_detects_changed_split(tmp_path):
    root = make_store(tmp_path / "s")
    with mt.split_path("test", root).open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(bl.BaselineError, match="changed"):
        bl.check_store(root)


def test_check_store_requires_ridge_columns(tmp_path):
    root = make_store(tmp_path / "s")
    path = root / bf.MANIFEST_FILENAME
    manifest = json.loads(path.read_text())
    manifest["feature_columns"].remove("is_holiday")
    path.write_text(json.dumps(manifest))
    with pytest.raises(bl.BaselineError, match="is_holiday"):
        bl.check_store(root)


def test_main(store, tmp_path, capsys):
    code = bl.main([
        "--features-dir", str(store), "--tables-dir", str(tmp_path / "t"),
        "--predictions-dir", str(tmp_path / "p"),
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "Baseline metrics" in out
    assert "Ridge test predictions" in out
    assert (tmp_path / "t" / bl.CSV_NAME).exists()
    assert sorted(p.name for p in (tmp_path / "p").iterdir()) == [
        "ridge_test.parquet", "ridge_validation.parquet",
    ]
    code = bl.main(["--features-dir", str(tmp_path / "missing")])
    assert code == 1
    assert "[FAIL]" in capsys.readouterr().err


@pytest.mark.parametrize("alpha", bl.ALPHAS)
def test_full_alpha_grid_is_well_conditioned(store, alpha):
    """No LinAlgWarning anywhere in the grid (pytest -W error)."""
    train = mt.load_split("train", features_dir=store)
    model = bl.fit_ridge([train], alpha, "raw")
    assert model.named_steps["ridge"].coef_.dtype == np.float64


def test_log1p_uses_log_inputs(store):
    train = mt.load_split("train", features_dir=store)
    model = bl.fit_ridge([train], 1.0, "log1p")
    numeric = model.regressor_.named_steps["features"].named_transformers_[
        "scale"
    ]
    assert list(numeric.named_steps) == ["log1p", "standardise"]
    raw = bl.fit_ridge([train], 1.0, "raw")
    scaler = raw.named_steps["features"].named_transformers_["scale"]
    assert type(scaler).__name__ == "StandardScaler"


def test_log1p_stable_on_heavy_tailed_zones(tmp_path):
    """Regression: with count-scale inputs the log1p model extrapolated
    exponentially for the busiest zone (3x the raw MAE at alpha 1)."""
    heavy = bl.run(make_store(tmp_path, heavy=True), alphas=(1.0,))
    mae = {g["transform"]: g["MAE"] for g in heavy["tuning"]}
    assert mae["log1p"] < 1.5 * mae["raw"]
    for row in heavy["rows"]:
        assert np.isfinite(row["RMSE"])


def test_run_without_predictions_dir_writes_nothing(result):
    assert result["predictions"] == {}


def test_ridge_predictions_reproduce_rows(store, tmp_path, result):
    """Saved validation = train-only fit, test = refit; same scores."""
    saved = bl.run(store, alphas=(0.1, 10.0), predictions_dir=tmp_path)
    assert saved["rows"] == result["rows"]
    rows = {r["split"]: r for r in saved["rows"] if r["model"] == "ridge"}
    for split in ("validation", "test"):
        frame = mt.load_split(split, features_dir=store)
        pred = mt.load_predictions("ridge", split, tmp_path)
        assert saved["predictions"][split] == mt.prediction_path(
            "ridge", split, tmp_path
        )
        assert list(pred.columns) == mt.PREDICTION_COLUMNS
        pd.testing.assert_frame_equal(
            pred[["zone_id", "pickup_hour", mt.TARGET, mt.DST_FLAG]],
            frame[["zone_id", "pickup_hour", mt.TARGET, mt.DST_FLAG]],
        )
        assert (pred[mt.PREDICTION] >= 0).all()
        scores = mt.evaluate(pred, pred[mt.PREDICTION])
        for key in ("n", *mt.METRIC_NAMES):
            assert scores[key] == pytest.approx(rows[split][key])
