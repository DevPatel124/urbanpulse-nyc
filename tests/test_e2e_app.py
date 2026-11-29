"""App end-to-end tests (Week 7): filter paths on all five pages.

Each test drives the real entrypoint with Streamlit's AppTest against the
committed inputs, changes the page's filters the way a user would, and
checks that the numbers on screen equal the same quantity computed
directly from the input files. Expected values are derived from the data,
not hard-coded, so the tests verify the wiring from file to screen. The
Week 6 smoke tests (tests/test_app_smoke.py) cover render, speed and
error paths; these cover the filters. No browser automation.
"""

from datetime import date

import pandas as pd
import pytest
import streamlit as st

from app import config, data
from app.config import REPO_ROOT
from tests.test_app_smoke import PAGES, _assert_clean, _open

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not (REPO_ROOT / "data/aggregates/_manifest.json").exists(),
        reason="committed data/aggregates not present",
    ),
]

DAYS_IN_2025 = 365


@pytest.fixture(autouse=True)
def _cold_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def metrics(at) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def mapped_zone_ids() -> set[int]:
    zones = data.load_zones()
    return set(zones.loc[zones["has_geometry"].eq(True), "LocationID"])


def test_navigation_visits_every_page_in_one_session():
    at = _open("overview")
    for page, title in [*PAGES.items(), ("overview", PAGES["overview"])]:
        at.switch_page(f"views/{page}.py").run()
        _assert_clean(at)
        assert at.title[0].value == title


def test_overview_kpis_match_inputs():
    at = _open("overview")
    _assert_clean(at)
    shown = metrics(at)
    daily = data.load_volume_daily()
    _, totals = data.load_data_quality()
    wape = data.load_manifest("forecast_manifest")["test_metrics"]["WAPE"]
    total = int(daily["n_trips"].sum())
    assert total == data.load_manifest("aggregates_manifest")["source_trips"]
    assert shown["Validated trips, 2025"] == f"{total / 1e6:,.1f}M"
    kept = 100 * totals["rows_kept"] / totals["rows_in"]
    assert shown["Records kept after validation"] == f"{kept:.2f}%"
    fees = daily["sum_cbd_fee"].sum() / 1e6
    assert shown["CBD fees recorded"] == f"${fees:,.1f}M"
    assert shown["Forecast error (WAPE, test)"] == f"{wape:.2f}%"


@pytest.mark.parametrize("direction", ["pickup", "dropoff"])
def test_demand_map_service_and_zone_filters(direction):
    at = _open("demand_map")
    stats = data.load_zone_stats()
    names = data.load_zones().set_index("LocationID")["zone"]
    mapped = mapped_zone_ids()
    label = {"pickup": "Pickups", "dropoff": "Drop-offs"}[direction]
    at.radio[0].set_value(direction).run()
    for service in config.SERVICES:
        at.radio[1].set_value(service).run()
        _assert_clean(at)
        sel = stats[
            (stats["service_type"] == service)
            & (stats["direction"] == direction)
            & stats["LocationID"].isin(mapped)
        ]
        busiest = sel.loc[sel["n_trips"].idxmax()]
        zone_id = int(busiest["LocationID"])
        at.selectbox(key="demand_map_zone").set_value(zone_id).run()
        _assert_clean(at)
        assert at.subheader[0].value == names[zone_id]
        shown = metrics(at)
        n = int(busiest["n_trips"])
        assert shown[f"{label} per day"] == f"{n / DAYS_IN_2025:,.1f}"
        assert shown[f"{label} in 2025"] == f"{n:,}"


@pytest.mark.parametrize(
    "start, end",
    [(date(2025, 12, 1), date(2025, 12, 31)),
     (date(2025, 11, 27), date(2025, 11, 27))],
)
def test_time_trends_service_and_date_range(start, end):
    at = _open("time_trends")
    daily = data.load_volume_daily()
    for service in config.SERVICES:
        at.radio[0].set_value(service).run()
        at.slider[0].set_value((start, end)).run()
        _assert_clean(at)
        days = daily[
            (daily["service_type"] == service)
            & (daily["pickup_date"] >= pd.Timestamp(start))
            & (daily["pickup_date"] <= pd.Timestamp(end))
        ]
        expected = (
            f"{int(days['n_trips'].sum()):,} "
            f"{config.SERVICE_LABEL[service]} trips from "
            f"{start:%d %b} to {end:%d %b %Y}."
        )
        assert any(expected in c.value for c in at.caption), expected


def window_metrics(forecast, zone_id, start, end) -> dict[str, str]:
    """The four selection metrics, computed directly from the export."""
    d = forecast[
        (forecast["zone_id"] == zone_id)
        & (forecast["pickup_hour"] >= pd.Timestamp(start))
        & (forecast["pickup_hour"]
           < pd.Timestamp(end) + pd.Timedelta(days=1))
        & ~forecast["is_dst_transition"]
    ]
    err = (d["actual"].astype("float64") - d["predicted"]).abs()
    actual = float(d["actual"].sum())
    return {
        "Hours scored": f"{len(d):,}",
        "Actual pickups": f"{actual:,.0f}",
        "MAE (selection)": f"{err.mean():.2f}",
        "WAPE (selection)": (
            f"{100 * err.sum() / actual:.1f}%" if actual else "n/a"
        ),
    }


def test_forecast_explorer_zone_and_window():
    at = _open("forecast_explorer")
    _assert_clean(at)
    forecast = data.load_forecast_test()
    totals = forecast.groupby("zone_id")["actual"].sum()
    busiest = int(totals.idxmax())
    assert at.selectbox(key="forecast_zone").value == busiest
    shown = metrics(at)
    want = window_metrics(forecast, busiest, date(2025, 12, 8),
                          date(2025, 12, 14))
    assert {k: shown[k] for k in want} == want

    mapped = totals[totals.index.isin(mapped_zone_ids())].sort_values(
        kind="stable"
    )
    zone_id = int(mapped.index[round(0.75 * (len(mapped) - 1))])
    start, end = date(2025, 12, 24), date(2025, 12, 26)
    at.selectbox(key="forecast_zone").set_value(zone_id).run()
    at.slider[0].set_value((start, end)).run()
    _assert_clean(at)
    shown = metrics(at)
    want = window_metrics(forecast, zone_id, start, end)
    assert {k: shown[k] for k in want} == want


def test_anomaly_monitor_dates_service_and_methods():
    at = _open("anomaly_monitor")
    spikes = data.load_demand_spikes()
    trips = data.load_anomalous_trips()

    day = spikes["pickup_hour"].dt.normalize().value_counts().idxmax()
    at.slider(key="spike_dates").set_value((day.date(), day.date())).run()
    _assert_clean(at)
    span = spikes.groupby("event_id")["pickup_hour"].agg(["min", "max"])
    n_events = int(((span["min"] < day + pd.Timedelta(days=1))
                    & (span["max"] >= day)).sum())
    text = f"Events in the selected dates: {n_events:,}"
    assert any(text in m.value for m in at.markdown), text

    for service in config.SERVICES:
        at.radio(key="trip_service").set_value(service).run()
        for method in ("both", "isolation_forest", "robust_z"):
            at.multiselect(key="trip_methods").set_value([method]).run()
            _assert_clean(at)
            n = int(((trips["service_type"] == service)
                     & (trips["method"] == method)).sum())
            if n:
                assert metrics(at)["Flagged trips (selection)"] == f"{n:,}"
            else:
                assert any("No " in i.value and "flagged" in i.value
                           for i in at.info)
