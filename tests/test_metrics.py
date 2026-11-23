"""Tests for src/models/metrics.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.models import metrics as mt


def test_metrics_hand_computed():
    y = [0, 10, 20, 30]
    p = [2, 8, 25, 30]
    m = mt.compute_metrics(y, p)
    assert m["n"] == 4
    assert m["n_nonzero"] == 3
    assert m["MAE"] == pytest.approx((2 + 2 + 5 + 0) / 4)
    assert m["RMSE"] == pytest.approx(math.sqrt((4 + 4 + 25 + 0) / 4))
    assert m["MAPE"] == pytest.approx(100 * (0.2 + 0.25 + 0) / 3)
    assert m["WAPE"] == pytest.approx(100 * 9 / 60)


def test_exclude_mask_drops_rows():
    y = np.array([10, 10, 1000])
    p = np.array([11, 9, 0])
    m = mt.compute_metrics(y, p, exclude=[False, False, True])
    assert m["n"] == 2
    assert m["MAE"] == pytest.approx(1.0)
    assert m["WAPE"] == pytest.approx(10.0)


def test_all_zero_actuals_give_nan_percentages():
    m = mt.compute_metrics([0, 0], [1, 0])
    assert m["n_nonzero"] == 0
    assert math.isnan(m["MAPE"])
    assert math.isnan(m["WAPE"])
    assert m["MAE"] == pytest.approx(0.5)


def test_perfect_forecast():
    m = mt.compute_metrics([1, 5, 0], [1, 5, 0])
    assert (m["MAE"], m["RMSE"], m["MAPE"], m["WAPE"]) == (0, 0, 0, 0)


@pytest.mark.parametrize(
    ("y", "p", "exclude"),
    [
        ([1, 2], [1], None),
        ([1, 2], [1, np.nan], None),
        ([1, 2], [1, np.inf], None),
        ([1, 2], [1, 2], [True]),
        ([1, 2], [1, 2], [True, True]),
    ],
)
def test_invalid_inputs_raise(y, p, exclude):
    with pytest.raises(ValueError):
        mt.compute_metrics(y, p, exclude=exclude)


def test_evaluate_excludes_dst_rows():
    frame = pd.DataFrame({
        mt.TARGET: np.array([10, 0, 20], dtype=np.int32),
        mt.DST_FLAG: [False, True, False],
    })
    m = mt.evaluate(frame, [12, 50, 20])
    assert m["n"] == 2
    assert m["MAE"] == pytest.approx(1.0)


def test_split_path_and_unknown_split(tmp_path):
    assert mt.split_path("test", tmp_path) == tmp_path / "test.parquet"
    with pytest.raises(ValueError):
        mt.split_path("holdout", tmp_path)
    with pytest.raises(FileNotFoundError):
        mt.load_split("train", features_dir=tmp_path)


def test_protocol_and_note():
    assert mt.PROTOCOL["tune_on"] == "validation"
    assert mt.PROTOCOL["final_fit_on"] == ["train", "validation"]
    assert mt.PROTOCOL["score_once_on"] == "test"
    assert mt.METRIC_NAMES == ("MAE", "RMSE", "MAPE", "WAPE")
    assert "actual > 0" in mt.MAPE_NOTE
