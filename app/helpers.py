"""Pure helpers for the app pages: filters, KPI maths and map styling.

Everything here takes DataFrames (or dicts) already loaded by app/data.py
and returns new objects, never touching files or Streamlit, so each
function is unit-tested in tests/test_app_helpers.py. Means are always
recomputed from additive measures (sums / counts), as the aggregate
tables were designed for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import (
    BLUE_RAMP,
    HOLIDAYS_2025,
    NO_DATA,
    SEGMENTS,
    SERVICES,
    YEAR,
    days_per_day_type,
    days_per_weekday,
)

DAYS_IN_YEAR = len(pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31"))
DAY_TYPES = ("weekday", "weekend/holiday")


# --------------------------------------------------------------- numbers
def ratio(num, den):
    """Element-wise num / den, NaN where den is zero or missing."""
    num = pd.Series(num, dtype="float64")
    den = pd.Series(den, dtype="float64")
    return num / den.where(den > 0)


def fmt_count(n: float) -> str:
    """Compact count: 291.3M, 576.2K, 999."""
    n = float(n)
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= size:
            return f"{n / size:,.1f}{suffix}"
    return f"{n:,.0f}"


def fmt_value(
    x: float, fmt: str, prefix: str = "", suffix: str = "", missing="n/a"
) -> str:
    """Format a number with units, or ``missing`` when NaN or None."""
    if x is None or pd.isna(x):
        return missing
    return f"{prefix}{format(float(x), fmt)}{suffix}"


# -------------------------------------------------------------- overview
def service_summary(volume_daily: pd.DataFrame) -> pd.DataFrame:
    """Per-service totals and means for 2025, in SERVICES order."""
    sums = [
        "n_trips",
        "sum_distance_mi",
        "sum_duration_min",
        "n_fare",
        "sum_fare",
        "n_cbd_fee",
        "sum_cbd_fee",
    ]
    g = volume_daily.groupby("service_type")[sums].sum(min_count=1)
    g["n_days"] = volume_daily.groupby("service_type")["pickup_date"].nunique()
    g = g.reindex([s for s in SERVICES if s in g.index])
    out = pd.DataFrame(index=g.index)
    out["n_trips"] = g["n_trips"].astype("int64")
    out["share_pct"] = 100.0 * g["n_trips"] / g["n_trips"].sum()
    out["trips_per_day"] = g["n_trips"] / g["n_days"]
    out["avg_distance_mi"] = ratio(g["sum_distance_mi"], g["n_trips"]).values
    out["avg_duration_min"] = ratio(
        g["sum_duration_min"], g["n_trips"]
    ).values
    out["avg_fare_usd"] = ratio(g["sum_fare"], g["n_fare"]).values
    out["cbd_fee_usd"] = g["sum_cbd_fee"].fillna(0.0)
    out["cbd_charged_pct"] = 100.0 * ratio(
        g["n_cbd_fee"], g["n_trips"]
    ).values
    return out.reset_index()


def model_test_table(
    metrics: pd.DataFrame, winner: str, split: str = "test"
) -> pd.DataFrame:
    """Rows of one split in file order, with a ``selected`` flag."""
    cols = ["model", "label", "MAE", "RMSE", "MAPE", "WAPE"]
    t = metrics.loc[metrics["split"] == split, cols].reset_index(drop=True)
    t["selected"] = t["model"].eq(winner)
    return t


def relative_change_pct(new: float, old: float) -> float:
    """100 * (new - old) / old; NaN when old is zero."""
    return 100.0 * (new - old) / old if old else float("nan")


def isolation_forest_rates(profiles: pd.DataFrame) -> pd.DataFrame:
    """Share of each service's trip sample flagged by Isolation Forest."""
    p = profiles.pivot_table(
        index="service_type", columns="group", values="n", aggfunc="sum"
    )
    out = pd.DataFrame(
        {
            "sampled": p["all sampled"],
            "flagged": p["isolation_forest"],
        }
    )
    out["rate_pct"] = 100.0 * ratio(out["flagged"], out["sampled"]).values
    out = out.reindex([s for s in SERVICES if s in out.index])
    return out.reset_index()


# ----------------------------------------------------------- time trends
def daily_series(volume_daily: pd.DataFrame, service: str) -> pd.DataFrame:
    """Daily trips with a centred 7-day mean (as in Figure 3.1).

    The rolling mean is computed on the full year before any date filter,
    so the first and last days of a selected window are not truncated.
    """
    d = volume_daily.loc[
        volume_daily["service_type"] == service,
        ["pickup_date", "n_trips", "holiday"],
    ].sort_values("pickup_date", ignore_index=True)
    d["rolling_7d"] = (
        d["n_trips"].rolling(7, center=True, min_periods=4).mean()
    )
    return d


def filter_dates(df: pd.DataFrame, start, end, col="pickup_date"):
    """Rows with ``start <= col <= end`` (dates inclusive)."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) + pd.Timedelta(days=1)
    return df[(df[col] >= s) & (df[col] < e)]


def weekday_hour_grid(
    volume_hourly: pd.DataFrame, service: str
) -> pd.DataFrame:
    """Average trips per hour, weekday (1-7) x hour (0-23).

    Total trips in each cell divided by the number of that weekday in the
    year, exactly like Figure 3.3.
    """
    d = volume_hourly[volume_hourly["service_type"] == service]
    grid = (
        d.groupby(["pickup_weekday", "pickup_hour"])["n_trips"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=range(1, 8), columns=range(24), fill_value=0)
    )
    days = days_per_weekday().reindex(grid.index).to_numpy()
    return grid.div(days, axis=0)


def cbd_speed_by_month(
    cbd_monthly: pd.DataFrame, service: str, min_trips: int
) -> pd.DataFrame:
    """Distance-weighted speed per month and CBD segment.

    Segment-months with fewer than ``min_trips`` trips are dropped.
    """
    d = cbd_monthly[
        (cbd_monthly["service_type"] == service)
        & (cbd_monthly["n_trips"] >= min_trips)
    ].copy()
    d["speed_mph"] = ratio(
        d["sum_distance_mi"], d["sum_duration_min"] / 60.0
    ).values
    order = {s: i for i, s in enumerate(SEGMENTS)}
    d["_order"] = d["cbd_segment"].map(order)
    d = d.sort_values(["_order", "pickup_month"], ignore_index=True)
    return d[["cbd_segment", "pickup_month", "n_trips", "speed_mph"]]


# ------------------------------------------------------------ demand map
def zone_labels(zones: pd.DataFrame) -> dict[int, str]:
    """Mapped zones (with a polygon) as {LocationID: "Zone (Borough)"}.

    Sorted by label so the select box reads alphabetically.
    """
    z = zones[zones["has_geometry"].eq(True)]
    labels = {
        int(i): f"{zone} ({borough})"
        for i, zone, borough in zip(z["LocationID"], z["zone"], z["borough"])
    }
    return dict(sorted(labels.items(), key=lambda kv: kv[1].lower()))


def zone_per_day(
    zone_stats: pd.DataFrame, service: str, direction: str
) -> pd.DataFrame:
    """Trips per day and trip means by zone for one service/direction."""
    d = zone_stats[
        (zone_stats["service_type"] == service)
        & (zone_stats["direction"] == direction)
    ].copy()
    d["per_day"] = d["n_trips"] / DAYS_IN_YEAR
    cols = [
        "LocationID",
        "n_trips",
        "per_day",
        "avg_distance_mi",
        "avg_duration_min",
        "avg_fare",
    ]
    return d[cols].reset_index(drop=True)


def hex_to_rgb(color: str) -> list[int]:
    c = color.lstrip("#")
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def log_colors(
    values, ramp=BLUE_RAMP, no_data=NO_DATA, floor_pct: float = 5.0
) -> tuple[list[list[int]], float, float]:
    """RGB colours on a log scale through ``ramp``; grey when value <= 0.

    The scale starts at the ``floor_pct`` percentile of the positive
    values, so a few near-empty zones do not compress the busy ones into
    the darkest colours; values below it get the lightest colour.
    Returns (colours, vmin, vmax); vmin/vmax are NaN if nothing is > 0.
    """
    v = np.asarray(values, dtype="float64")
    pos = np.isfinite(v) & (v > 0)
    grey = hex_to_rgb(no_data)
    if not pos.any():
        return [grey] * len(v), float("nan"), float("nan")
    vmin = max(float(np.percentile(v[pos], floor_pct)), 0.01)
    vmax = float(v[pos].max())
    lo, hi = np.log10(vmin), np.log10(vmax)
    stops = np.array([hex_to_rgb(c) for c in ramp], dtype="float64")
    xs = np.linspace(0.0, 1.0, len(ramp))
    out = []
    for x, ok in zip(v, pos):
        if not ok:
            out.append(grey)
            continue
        t = 0.0 if hi == lo else (np.log10(max(x, vmin)) - lo) / (hi - lo)
        rgb = [round(float(np.interp(t, xs, stops[:, k]))) for k in range(3)]
        out.append(rgb)
    return out, vmin, vmax


def choropleth_geojson(
    geojson: dict, per_day: pd.DataFrame, unit: str
) -> tuple[dict, float, float]:
    """A FeatureCollection with native-Python properties for Pydeck.

    Each feature gets ``value`` (trips per day), a ``label`` for the
    tooltip and an RGBA ``fill``. Zones without trips are grey.
    """
    values = per_day.set_index("LocationID")["per_day"]
    ids = [int(f["properties"]["LocationID"]) for f in geojson["features"]]
    v = values.reindex(ids).fillna(0.0).to_numpy()
    colors, vmin, vmax = log_colors(v)
    features = []
    for feat, value, rgb in zip(geojson["features"], v, colors):
        props = feat["properties"]
        value = float(value)
        label = (
            f"{value:,.1f} {unit} per day" if value > 0 else f"No {unit}"
        )
        features.append(
            {
                "type": "Feature",
                "geometry": feat["geometry"],
                "properties": {
                    "LocationID": int(props["LocationID"]),
                    "zone": str(props["zone"]),
                    "borough": str(props["borough"]),
                    "value": round(value, 2),
                    "label": label,
                    "fill": [int(c) for c in rgb] + [210],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}, vmin, vmax


def legend_html(vmin: float, vmax: float, unit: str) -> str:
    """A small horizontal colour bar matching ``log_colors``."""
    stops = ", ".join(BLUE_RAMP)
    if not np.isfinite(vmin):
        return f"<small>No {unit} recorded for this selection.</small>"
    return (
        '<div style="font-size:0.8rem;line-height:1.3">'
        f'<div style="height:10px;border-radius:2px;'
        f'background:linear-gradient(to right, {stops})"></div>'
        '<div style="display:flex;justify-content:space-between">'
        f"<span>&le; {vmin:,.2f}</span>"
        f"<span>{unit} per day (log scale)</span>"
        f"<span>{vmax:,.0f}</span></div></div>"
    )


def zone_hourly_profile(
    zone_hourly: pd.DataFrame, location_id: int, service: str, direction: str
) -> pd.DataFrame:
    """Average trips per hour on weekdays vs weekends/holidays (0-23).

    Totals per day type and hour are divided by the number of calendar
    days of that type in 2025; hours without trips count as 0.
    """
    d = zone_hourly[
        (zone_hourly["LocationID"] == location_id)
        & (zone_hourly["service_type"] == service)
        & (zone_hourly["direction"] == direction)
    ]
    grid = (
        d.pivot_table(
            index="pickup_hour",
            columns="day_type",
            values="n_trips",
            aggfunc="sum",
        )
        .reindex(index=range(24), columns=list(DAY_TYPES))
        .fillna(0.0)
    )
    grid = grid.div(days_per_day_type().reindex(DAY_TYPES), axis=1)
    grid.index.name = "pickup_hour"
    grid.columns.name = None
    return grid.reset_index()


# ------------------------------------------------------ forecast explorer
def forecast_window(
    forecast: pd.DataFrame, zone_id: int, start, end
) -> pd.DataFrame:
    """One zone's hours from ``start`` 00:00 to ``end`` 23:00 inclusive."""
    d = forecast[forecast["zone_id"] == zone_id]
    return filter_dates(d, start, end, col="pickup_hour").reset_index(
        drop=True
    )


def selection_metrics(window: pd.DataFrame) -> dict:
    """MAE and WAPE over a selection, DST transition hours excluded.

    Same definitions as the Week 5 evaluation: MAE in trips per
    zone-hour; WAPE = sum |error| / sum actual, in percent (NaN when the
    selection has no trips).
    """
    d = window[~window["is_dst_transition"].astype(bool)]
    err = (d["actual"].astype("float64") - d["predicted"]).abs()
    actual = float(d["actual"].sum())
    return {
        "n": int(len(d)),
        "actual": actual,
        "MAE": float(err.mean()) if len(d) else float("nan"),
        "WAPE": 100.0 * float(err.sum()) / actual if actual else float(
            "nan"
        ),
    }


# -------------------------------------------------------- anomaly monitor
def event_holiday(start, end) -> str | None:
    """Federal holiday on an event's start date, else on its end date.

    Matches reports/tables/demand_spike_events.csv, where an event is
    tagged when it starts or ends on a holiday.
    """
    for ts in (start, end):
        name = HOLIDAYS_2025.get(pd.Timestamp(ts).date())
        if name:
            return name
    return None


def spike_events(spikes: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """One row per spike event (event_id 1 = most excess trips)."""
    d = spikes.sort_values(["event_id", "pickup_hour"])
    g = d.groupby("event_id")
    ev = pd.DataFrame(
        {
            "zone_id": g["zone_id"].first(),
            "start": g["pickup_hour"].min(),
            "end": g["pickup_hour"].max(),
            "hours": g.size(),
            "actual": g["actual"].sum().astype("int64"),
            "predicted": g["predicted"].sum().astype("float64"),
            "excess_trips": g["residual"].sum().astype("float64"),
            "peak_z": g["z"].max().astype("float64"),
        }
    )
    peak = d.loc[g["z"].idxmax(), ["event_id", "pickup_hour"]]
    ev["peak_hour"] = peak.set_index("event_id")["pickup_hour"]
    ev["holiday"] = [
        event_holiday(a, b) for a, b in zip(ev["start"], ev["end"])
    ]
    names = zones.set_index("LocationID")[["zone", "borough"]]
    ev = ev.join(names, on="zone_id")
    return ev.reset_index()


def filter_events(events: pd.DataFrame, start, end) -> pd.DataFrame:
    """Events overlapping the dates ``start``..``end`` (inclusive)."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) + pd.Timedelta(days=1)
    return events[(events["start"] < e) & (events["end"] >= s)]


def spikes_per_day(spikes: pd.DataFrame, start, end) -> pd.DataFrame:
    """Flagged zone-hours and excess trips per day, with holiday names."""
    d = filter_dates(spikes, start, end, col="pickup_hour")
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    out = (
        d.assign(date=d["pickup_hour"].dt.normalize())
        .groupby("date")
        .agg(flagged=("z", "size"), excess_trips=("residual", "sum"))
        .reindex(days, fill_value=0)
    )
    out.index.name = "date"
    out = out.reset_index()
    out["holiday"] = [HOLIDAYS_2025.get(t.date()) for t in out["date"]]
    return out


METHOD_LABEL = {
    "both": "Both methods",
    "isolation_forest": "Isolation Forest only",
    "robust_z": "Robust z only",
}
GROUP_LABEL = {
    "all sampled": "All sampled trips",
    "isolation_forest": "Isolation Forest (all its flags)",
    "robust_z": "Robust z (all its flags)",
    "both": "Flagged by both",
}
FEATURE_LABEL = {
    "duration_min": "Duration",
    "distance_mi": "Distance",
    "speed_mph": "Speed",
    "fare_per_mile": "Fare per mile",
}


def filter_trips(trips: pd.DataFrame, service: str, methods) -> pd.DataFrame:
    """Flagged trips of one service whose ``method`` is in ``methods``."""
    return trips[
        (trips["service_type"] == service)
        & trips["method"].isin(list(methods))
    ]


def z_breakdown(trips: pd.DataFrame) -> pd.DataFrame:
    """Robust-z flags by triggering feature and direction (all 8 cells)."""
    z = trips[trips["z_flag"].astype(bool)]
    counts = z.groupby(["z_feature", "z_direction"]).size()
    idx = pd.MultiIndex.from_product(
        [list(FEATURE_LABEL), ["high", "low"]],
        names=["z_feature", "z_direction"],
    )
    out = counts.reindex(idx, fill_value=0).rename("n").reset_index()
    out["feature"] = out["z_feature"].map(FEATURE_LABEL)
    return out


def profile_table(profiles: pd.DataFrame, service: str) -> pd.DataFrame:
    """Median profiles of one service, "all sampled" first, labelled."""
    d = profiles[profiles["service_type"] == service].copy()
    order = {g: i for i, g in enumerate(GROUP_LABEL)}
    d["_order"] = d["group"].map(order)
    d["group_label"] = d["group"].map(GROUP_LABEL).fillna(d["group"])
    return d.sort_values("_order").drop(columns="_order").reset_index(
        drop=True
    )
