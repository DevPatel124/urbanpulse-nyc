"""app/config.py mirrors src constants; app/ imports stay Cloud-safe."""

import ast

import pandas as pd
import pytest

from app import config
from src.eda import build_aggregates, figures
from src.processing import clean

MIRRORED = (
    "YEAR",
    "SURFACE",
    "INK",
    "INK_2",
    "GRID",
    "AXIS",
    "NEUTRAL",
    "NO_DATA",
    "MUTED",
    "SERVICES",
    "SERVICE_LABEL",
    "SERVICE_COLOR",
    "SEGMENTS",
    "SEGMENT_LABEL",
    "SEGMENT_COLOR",
    "BLUE_RAMP",
    "BOROUGHS",
    "WEEKDAYS",
    "MONTHS",
    "CBD_FEE_START",
    "MIN_TRIPS_FOR_MEAN",
)

# Heavy or pipeline-only packages the deployed app must never import, plus
# bare module names that would shadow repo folders (data/, app/views/).
BANNED_TOP_LEVEL = {
    "src",
    "duckdb",
    "matplotlib",
    "geopandas",
    "lightgbm",
    "xgboost",
    "sklearn",
    "data",
    "config",
    "views",
}


@pytest.mark.parametrize("name", MIRRORED)
def test_mirrors_figures_constant(name):
    assert getattr(config, name) == getattr(figures, name)


def test_mirrors_holidays():
    assert config.HOLIDAYS_2025 == build_aggregates.HOLIDAYS_2025


def test_days_per_weekday_matches_figures():
    pd.testing.assert_series_equal(
        config.days_per_weekday(), figures.days_per_weekday()
    )


def test_days_per_day_type_partitions_the_year():
    days = config.days_per_day_type()
    assert days.sum() == 365
    weekend_days = int(config.days_per_weekday().loc[[6, 7]].sum())
    weekday_holidays = sum(d.weekday() < 5 for d in config.HOLIDAYS_2025)
    assert days["weekend/holiday"] == weekend_days + weekday_holidays


def test_repo_root_matches_pipeline():
    assert config.REPO_ROOT == clean.REPO_ROOT


def _imported_top_levels(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield (node.module or "").split(".")[0]


def test_app_imports_are_cloud_safe():
    files = sorted((config.REPO_ROOT / "app").rglob("*.py"))
    assert files, "no app/ files found"
    offenders = {
        f"{p.relative_to(config.REPO_ROOT)}: {name}"
        for p in files
        for name in _imported_top_levels(p)
        if name in BANNED_TOP_LEVEL
    }
    assert not offenders, sorted(offenders)
