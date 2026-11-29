"""AppTest smoke tests: the five pages run against the committed inputs.

Each test starts from a cold cache and runs the real entrypoint
(app/streamlit_app.py) with Streamlit's testing harness, so navigation,
loaders, helpers and charts are exercised together. Fuller end-to-end
tests (more filter paths, the deployed app) are Week 7 work.
"""

import time
from datetime import date

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import data
from app.config import REPO_ROOT

ENTRY = str(REPO_ROOT / "app" / "streamlit_app.py")
TIMEOUT = 120
WARM_RERUN_LIMIT_S = 1.0
PAGES = {
    "overview": "Overview KPIs",
    "demand_map": "Demand Map",
    "time_trends": "Time Trends",
    "forecast_explorer": "Forecast Explorer",
    "anomaly_monitor": "Anomaly Monitor",
}

pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / "data/aggregates/_manifest.json").exists(),
    reason="committed data/aggregates not present",
)


@pytest.fixture(autouse=True)
def _cold_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _open(page: str) -> AppTest:
    at = AppTest.from_file(ENTRY, default_timeout=TIMEOUT).run()
    if page != "overview":
        at.switch_page(f"views/{page}.py").run()
    return at


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page, title", PAGES.items())
def test_page_renders_without_errors(page, title):
    at = _open(page)
    _assert_clean(at)
    assert at.title[0].value == title


@pytest.mark.parametrize("page", PAGES)
def test_warm_rerun_is_fast(page):
    """Cached pages must re-render quickly; a regression here once cost
    the Forecast Explorer 2.3 s per interaction on the real data."""
    at = _open(page)
    started = time.perf_counter()
    at.run()
    elapsed = time.perf_counter() - started
    assert not at.exception
    assert elapsed < WARM_RERUN_LIMIT_S, f"{page}: {elapsed:.2f} s"


def test_sidebar_shows_total_trips_from_manifest():
    at = _open("overview")
    total = data.load_manifest("aggregates_manifest")["source_trips"]
    captions = " ".join(c.value for c in at.sidebar.caption)
    assert f"{total:,}" in captions


def test_time_trends_every_service():
    at = _open("time_trends")
    for service in ("yellow", "green", "hvfhv"):
        at.radio[0].set_value(service).run()
        _assert_clean(at)


def test_demand_map_dropoffs_and_zone_change():
    at = _open("demand_map")
    at.radio[0].set_value("dropoff").run()
    at.radio[1].set_value("yellow").run()
    _assert_clean(at)
    at.selectbox[0].set_value(1).run()
    _assert_clean(at)
    assert at.subheader[0].value == "Newark Airport"


def test_forecast_window_with_dst_hour_scores_71_hours():
    at = _open("forecast_explorer")
    at.slider[0].set_value((date(2025, 11, 1), date(2025, 11, 3))).run()
    _assert_clean(at)
    assert at.metric[0].value == "71"


def test_anomaly_monitor_empty_method_selection_shows_info():
    at = _open("anomaly_monitor")
    at.multiselect(key="trip_methods").set_value([]).run()
    assert not at.exception
    assert any("Select at least one method" in i.value for i in at.info)


def test_missing_file_shows_rebuild_command(monkeypatch):
    src = data.SOURCES["forecast_test"]
    monkeypatch.setitem(
        data.SOURCES,
        "forecast_test",
        data.Source(
            "data/aggregates/__missing__.parquet", src.command, src.required
        ),
    )
    at = _open("forecast_explorer")
    assert not at.exception
    assert any(src.command in e.value for e in at.error)
