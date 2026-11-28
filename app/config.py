"""App-wide constants: repository paths, palette, labels and 2025 calendar.

The palette and label constants mirror ``src/eda/figures.py`` and the
holiday calendar mirrors ``src/eda/build_aggregates.py``. They are copied
rather than imported because ``src`` pulls in duckdb, geopandas and
matplotlib, which the app must not depend on (Streamlit Community Cloud
installs only the slim app requirements). ``tests/test_app_config.py``
asserts that every mirrored value still equals its original.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

APP_TITLE = "UrbanPulse NYC"
YEAR = 2025

# ------------------------------------------- palette (mirrors figures.py)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e7e6e2"
AXIS = "#c9c8c3"
NEUTRAL = "#f0efec"
NO_DATA = "#e4e3df"
MUTED = "#8a8984"

SERVICES = ("yellow", "green", "hvfhv")
SERVICE_LABEL = {
    "yellow": "Yellow taxi",
    "green": "Green taxi",
    "hvfhv": "HVFHV (Uber/Lyft)",
}
SERVICE_COLOR = {"yellow": "#eda100", "green": "#008300", "hvfhv": "#2a78d6"}

SEGMENTS = (
    "cbd_internal",
    "cbd_inbound",
    "cbd_outbound",
    "manhattan_non_cbd",
    "other",
)
SEGMENT_LABEL = {
    "cbd_internal": "Within CBD",
    "cbd_inbound": "Into CBD",
    "cbd_outbound": "Out of CBD",
    "manhattan_non_cbd": "Manhattan, outside CBD",
    "other": "All other trips",
}
SEGMENT_COLOR = {
    "cbd_internal": "#2a78d6",
    "cbd_inbound": "#eb6834",
    "cbd_outbound": "#1baf7a",
    "manhattan_non_cbd": "#6250d6",
    "other": MUTED,
}

BLUE_RAMP = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]

BOROUGHS = ("Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
CBD_FEE_START = pd.Timestamp("2025-01-05")
# Means over fewer trips are hidden (figures.py uses the same threshold).
MIN_TRIPS_FOR_MEAN = 1000

# Model colours of the Chapter 4 figures (src/models/evaluate.py).
MODEL_COLOR = {
    "lightgbm": "#2a78d6",
    "xgboost": "#eb6834",
    "ridge": "#1baf7a",
    "naive": MUTED,
}
ACTUAL_COLOR = INK

# ------------------------- calendar (mirrors build_aggregates.HOLIDAYS_2025)
HOLIDAYS_2025: dict[date, str] = {
    date(2025, 1, 1): "New Year's Day",
    date(2025, 1, 20): "Martin Luther King Jr. Day",
    date(2025, 2, 17): "Presidents' Day",
    date(2025, 5, 26): "Memorial Day",
    date(2025, 6, 19): "Juneteenth",
    date(2025, 7, 4): "Independence Day",
    date(2025, 9, 1): "Labor Day",
    date(2025, 10, 13): "Columbus Day",
    date(2025, 11, 11): "Veterans Day",
    date(2025, 11, 27): "Thanksgiving",
    date(2025, 12, 25): "Christmas Day",
}


def days_per_weekday(year: int = YEAR) -> pd.Series:
    """Number of Mondays..Sundays in the year, indexed 1..7 (ISO)."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    return pd.Series(days.day_of_week + 1).value_counts().sort_index()


def days_per_day_type(year: int = YEAR) -> pd.Series:
    """Calendar days per ``day_type`` as defined in build_aggregates.

    "weekend/holiday" is Saturday, Sunday or a federal holiday; every other
    day is "weekday". Used to turn zone_hourly totals into per-day means.
    """
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    holidays = pd.to_datetime(sorted(HOLIDAYS_2025))
    off = (days.day_of_week >= 5) | days.isin(holidays)
    return pd.Series(
        {"weekday": int((~off).sum()), "weekend/holiday": int(off.sum())}
    )
