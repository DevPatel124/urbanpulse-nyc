"""Publication figures for Report Chapter 3, drawn from data/aggregates only.

Every figure is a function that takes the small aggregate tables (pandas
DataFrames, read from ``data/aggregates/*.parquet``) and returns a
matplotlib Figure. ``FIGURES`` lists them in chapter order with captions;
``make_all`` saves each one as a 300 DPI PNG in ``reports/figures/`` and
writes ``reports/figures/figure_captions.md``. The EDA notebook calls the
same functions, so notebook and report figures cannot drift apart.

Run from the repo root:
    python -m src.eda.figures
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import duckdb
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from src.processing.clean import REPO_ROOT  # noqa: E402

log = logging.getLogger("urbanpulse.figures")

DEFAULT_AGG_DIR = REPO_ROOT / "data" / "aggregates"
DEFAULT_FIG_DIR = REPO_ROOT / "reports" / "figures"
CAPTIONS_NAME = "figure_captions.md"
DPI = 300
YEAR = 2025

# ---------------------------------------------------------------- palette
# dataviz reference palette (light surface). Yellow and aqua are below 3:1
# contrast on the surface, so every chart using them carries text labels.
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

AFTER_COLOR = "#2a78d6"

BLUE_RAMP = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]
SEQUENTIAL = LinearSegmentedColormap.from_list("up_blue", BLUE_RAMP)
DIVERGING = LinearSegmentedColormap.from_list(
    "up_div",
    [
        "#104281",
        "#2a78d6",
        "#9ec5f4",
        NEUTRAL,
        "#f2b3b1",
        "#e34948",
        "#a32a2a",
    ],
)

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
FEATURE_LABEL = {
    "trip_distance": "Distance",
    "trip_duration_minutes": "Duration",
    "speed_mph": "Speed",
    "fare_amount": "Fare",
    "tip_amount": "Tip",
    "tolls_amount": "Tolls",
    "congestion_surcharge": "Congestion surch.",
    "cbd_congestion_fee": "CBD fee",
    "airport_fee": "Airport fee",
    "total_amount": "Total",
    "passenger_count": "Passengers",
    "pickup_hour": "Pickup hour",
}
CBD_FEE_START = pd.Timestamp("2025-01-05")
MIN_TRIPS_FOR_MEAN = 1000
MIN_TRIPS_FOR_SHARE = 500

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.labelsize": 8.5,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.8,
    "text.color": INK,
}

THOUSANDS = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k" if v else "0")
COMMAS = FuncFormatter(lambda v, _: f"{v:,.0f}")


def _plain_number(v: float, _=None) -> str:
    """Log-axis tick label without scientific notation (0.1, 1, 10, 1k)."""
    if v >= 1000:
        return f"{v / 1000:,.0f}k"
    if v >= 1:
        return f"{v:,.0f}"
    return f"{v:g}"


def _share_text(x: float) -> str:
    return "<0.1%" if 0 < x < 0.001 else f"{x:.1%}"


def _spread(values: list[float], min_gap: float) -> list[float]:
    """Nudge sorted label positions apart by at least ``min_gap``."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = [0.0] * len(values)
    last = None
    for i in order:
        y = values[i] if last is None else max(values[i], last + min_gap)
        placed[i] = last = y
    return placed


# ------------------------------------------------------------------ inputs
TABLES = (
    "volume_daily",
    "volume_hourly",
    "zone_stats",
    "histograms",
    "quantiles",
    "fare_tip_hourly",
    "fare_tip_borough",
    "fare_tip_payment",
    "cbd_monthly",
    "cbd_launch",
    "correlations",
    "zones",
)


def load_table(agg_dir: Path, name: str) -> pd.DataFrame:
    path = agg_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; build the aggregates")
    with duckdb.connect() as con:
        return con.sql(f"SELECT * FROM read_parquet('{path}')").df()


def load_all(agg_dir: Path = DEFAULT_AGG_DIR) -> dict[str, object]:
    """Every table the figures need, plus the zone GeoDataFrame."""
    data: dict[str, object] = {t: load_table(agg_dir, t) for t in TABLES}
    data["geo"] = gpd.read_file(agg_dir / "taxi_zones.geojson")
    manifest = agg_dir / "_manifest.json"
    data["manifest"] = (
        json.loads(manifest.read_text()) if manifest.exists() else {}
    )
    return data


# ----------------------------------------------------------------- helpers
def _service_legend(fig, services=SERVICES, y=1.0, ncol=3):
    handles = [
        plt.Line2D([], [], color=SERVICE_COLOR[s], lw=2.2) for s in services
    ]
    fig.legend(
        handles,
        [SERVICE_LABEL[s] for s in services],
        loc="upper center",
        ncol=ncol,
        bbox_to_anchor=(0.5, y),
    )


def days_per_weekday(year: int = YEAR) -> pd.Series:
    """Number of Mondays..Sundays in the year, indexed 1..7 (ISO)."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    return pd.Series(days.day_of_week + 1).value_counts().sort_index()


def _measure_ratio(df: pd.DataFrame, num: str, den: str, scale=1.0):
    return scale * df[num] / df[den].where(df[den] > 0)


def _speed(df: pd.DataFrame) -> pd.Series:
    return df["sum_distance_mi"] / (df["sum_duration_min"] / 60.0)


# ----------------------------------------------------------------- figures
def fig_daily_volume(volume_daily: pd.DataFrame) -> plt.Figure:
    """Daily trips per service with a centred 7-day mean."""
    df = volume_daily.copy()
    df["pickup_date"] = pd.to_datetime(df["pickup_date"])
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.6), sharex=True)
    for ax, svc in zip(axes, ("hvfhv", "yellow", "green")):
        d = df[df["service_type"] == svc].sort_values("pickup_date")
        if d.empty:
            ax.set_visible(False)
            continue
        s = d.set_index("pickup_date")["n_trips"]
        color = SERVICE_COLOR[svc]
        ax.plot(s.index, s.values, color=color, lw=0.7, alpha=0.35)
        ax.plot(
            s.index,
            s.rolling(7, center=True, min_periods=4).mean().values,
            color=color,
            lw=1.8,
        )
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.set_ylim(bottom=0)
        ax.axvline(CBD_FEE_START, color=INK_2, lw=0.8, ls="--")
        ax.set_title(
            f"{SERVICE_LABEL[svc]}: {int(s.sum()):,} trips in {YEAR}",
            fontsize=8.5,
        )
        ax.set_ylabel("Trips per day")
    axes[0].annotate(
        "CBD fee starts (Jan 5)",
        (CBD_FEE_START, axes[0].get_ylim()[1] * 0.12),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7,
        color=INK_2,
    )
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    fig.suptitle(
        "Daily trip volume, 2025 (thin: daily; bold: 7-day mean)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def fig_hourly_profile(volume_hourly: pd.DataFrame) -> plt.Figure:
    """Share of each day type's trips by pickup hour."""
    df = volume_hourly.copy()
    df["day_type"] = np.where(df["pickup_weekday"] >= 6, "weekend", "weekday")
    g = (
        df.groupby(["service_type", "day_type", "pickup_hour"])["n_trips"]
        .sum()
        .reset_index()
    )
    g["share"] = g["n_trips"] / g.groupby(["service_type", "day_type"])[
        "n_trips"
    ].transform("sum")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    for ax, day_type, title in zip(
        axes, ("weekday", "weekend"), ("Weekdays (Mon-Fri)", "Weekends")
    ):
        for svc in SERVICES:
            d = g[(g["service_type"] == svc) & (g["day_type"] == day_type)]
            ax.plot(
                d["pickup_hour"],
                d["share"],
                color=SERVICE_COLOR[svc],
                marker="o",
                ms=2.5,
            )
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(-0.5, 23.5)
        ax.set_xlabel("Pickup hour")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Share of the day's trips")
    _service_legend(fig, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_weekday_hour_heatmap(volume_hourly: pd.DataFrame) -> plt.Figure:
    """Average trips per hour by weekday x hour, per service."""
    n_days = days_per_weekday()
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.4))
    for ax, svc in zip(axes, ("hvfhv", "yellow", "green")):
        d = volume_hourly[volume_hourly["service_type"] == svc]
        grid = (
            d.groupby(["pickup_weekday", "pickup_hour"])["n_trips"]
            .sum()
            .unstack(fill_value=0)
            .reindex(index=range(1, 8), columns=range(24), fill_value=0)
        )
        grid = grid.div(n_days.reindex(grid.index).values, axis=0)
        im = ax.imshow(
            grid.values,
            aspect="auto",
            cmap=SEQUENTIAL,
            vmin=0,
            interpolation="nearest",
        )
        ax.set_yticks(range(7))
        ax.set_yticklabels(WEEKDAYS)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(SERVICE_LABEL[svc], fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
        cb.ax.tick_params(labelsize=7)
        cb.ax.yaxis.set_major_formatter(COMMAS)
        cb.outline.set_visible(False)
        cb.set_label("Avg trips / hour", fontsize=7.5, color=INK_2)
    axes[-1].set_xlabel("Pickup hour")
    fig.suptitle(
        "When trips happen: average pickups per hour, 2025",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def _zone_choropleth(
    zone_stats: pd.DataFrame, geo: gpd.GeoDataFrame, direction: str
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.6))
    stats = zone_stats[zone_stats["direction"] == direction]
    for ax, svc in zip(axes, ("hvfhv", "yellow", "green")):
        d = stats[stats["service_type"] == svc][["LocationID", "n_trips"]]
        g = geo.merge(d, on="LocationID", how="left")
        g["per_day"] = g["n_trips"] / 365.0
        has = g["per_day"] > 0
        if (~has).any():
            g[~has].plot(
                ax=ax, color=NO_DATA, edgecolor=SURFACE, linewidth=0.2
            )
        if has.any():
            vals = g.loc[has, "per_day"]
            vmin = max(vals.min(), 0.01)
            vmax = max(vals.max(), vmin * 10)
            g[has].plot(
                ax=ax,
                column="per_day",
                cmap=SEQUENTIAL,
                norm=LogNorm(vmin=vmin, vmax=vmax),
                edgecolor=SURFACE,
                linewidth=0.2,
            )
            sm = plt.cm.ScalarMappable(
                cmap=SEQUENTIAL, norm=LogNorm(vmin=vmin, vmax=vmax)
            )
            cb = fig.colorbar(
                sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02
            )
            cb.ax.tick_params(labelsize=6.5)
            cb.ax.xaxis.set_major_formatter(FuncFormatter(_plain_number))
            cb.ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
            cb.outline.set_visible(False)
            cb.set_label(
                f"{direction.capitalize()}s per day (log)",
                fontsize=7,
                color=INK_2,
            )
        ax.set_axis_off()
        ax.set_title(SERVICE_LABEL[svc], fontsize=8.5)
    fig.suptitle(
        f"{direction.capitalize()}s per day by taxi zone, 2025 "
        "(grey: no trips)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def fig_pickup_choropleth(zone_stats, geo) -> plt.Figure:
    return _zone_choropleth(zone_stats, geo, "pickup")


def fig_dropoff_choropleth(zone_stats, geo) -> plt.Figure:
    return _zone_choropleth(zone_stats, geo, "dropoff")


def fig_distributions(histograms: pd.DataFrame) -> plt.Figure:
    """Duration, distance and speed: share of trips per bin."""
    panels = (
        ("duration_min", "Trip duration (minutes)", "per 1-min bin"),
        ("distance_mi", "Trip distance (miles)", "per 0.25-mi bin"),
        ("speed_mph", "Average speed (mph)", "per 1-mph bin"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))
    for ax, (metric, xlabel, unit) in zip(axes, panels):
        notes = []
        for svc in SERVICES:
            d = histograms[
                (histograms["service_type"] == svc)
                & (histograms["metric"] == metric)
            ].sort_values("bin_lo")
            if d.empty:
                continue
            total = d["n_trips"].sum()
            body = d[d["bin_hi"].notna()]
            over = d.loc[d["bin_hi"].isna(), "n_trips"].sum() / total
            ax.step(
                body["bin_lo"],
                body["n_trips"] / total,
                where="post",
                color=SERVICE_COLOR[svc],
                lw=1.3,
            )
            notes.append(
                f"{SERVICE_LABEL[svc].split(' ')[0]} {_share_text(over)}"
            )
            edge = d["bin_lo"].max()
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, edge)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        ax.set_title(f"Share of trips {unit}", fontsize=8)
        ax.text(
            0.98,
            0.95,
            f"Beyond {edge:g}:\n" + "\n".join(notes),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.5,
            color=INK_2,
        )
    _service_legend(fig, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def fig_speed_by_hour(fare_tip_hourly: pd.DataFrame) -> plt.Figure:
    """Distance-weighted average speed by pickup hour."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
    for ax, day_type, title in zip(
        axes,
        ("weekday", "weekend/holiday"),
        ("Weekdays", "Weekends and holidays"),
    ):
        for svc in SERVICES:
            d = fare_tip_hourly[
                (fare_tip_hourly["service_type"] == svc)
                & (fare_tip_hourly["day_type"] == day_type)
            ].sort_values("pickup_hour")
            ax.plot(
                d["pickup_hour"],
                _speed(d),
                color=SERVICE_COLOR[svc],
                marker="o",
                ms=2.5,
            )
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(-0.5, 23.5)
        ax.set_xlabel("Pickup hour")
    axes[0].set_ylabel("Miles per hour")
    axes[0].set_ylim(bottom=0)
    _service_legend(fig, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_fare_by_borough(fare_tip_borough: pd.DataFrame) -> plt.Figure:
    """Average fare by pickup borough; cells with < 1,000 trips omitted."""
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    height = 0.26
    y = np.arange(len(BOROUGHS))
    for i, svc in enumerate(SERVICES):
        d = fare_tip_borough[
            fare_tip_borough["service_type"] == svc
        ].set_index("pickup_borough")
        vals, ns = [], []
        for b in BOROUGHS:
            ok = b in d.index and d.loc[b, "n_fare"] >= MIN_TRIPS_FOR_MEAN
            vals.append(d.loc[b, "avg_fare"] if ok else np.nan)
            ns.append(int(d.loc[b, "n_fare"]) if b in d.index else 0)
        pos = y + (i - 1) * height
        ax.barh(
            pos,
            vals,
            height=height * 0.9,
            color=SERVICE_COLOR[svc],
            label=SERVICE_LABEL[svc],
        )
        for p, v in zip(pos, vals):
            if np.isfinite(v):
                ax.text(
                    v + 0.6,
                    p,
                    f"${v:,.2f}",
                    va="center",
                    fontsize=6.5,
                    color=INK_2,
                )
    ax.set_yticks(y)
    ax.set_yticklabels(BOROUGHS)
    ax.invert_yaxis()
    ax.set_xlabel("Average fare (USD, before tips and surcharges)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    ax.set_title(
        "Average fare by pickup borough, 2025 "
        f"(bars hidden below {MIN_TRIPS_FOR_MEAN:,} trips)",
        fontsize=9,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def fig_tip_by_hour(fare_tip_hourly: pd.DataFrame) -> plt.Figure:
    """Tip as % of fare and share of trips tipped, weekdays, by hour."""
    d = fare_tip_hourly[fare_tip_hourly["day_type"] == "weekday"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
    for svc in SERVICES:
        s = d[d["service_type"] == svc].sort_values("pickup_hour")
        axes[0].plot(
            s["pickup_hour"],
            _measure_ratio(s, "sum_tip_base", "sum_fare_tip_base", 100),
            color=SERVICE_COLOR[svc],
            marker="o",
            ms=2.5,
        )
        axes[1].plot(
            s["pickup_hour"],
            _measure_ratio(s, "n_tipped", "n_tip_base"),
            color=SERVICE_COLOR[svc],
            marker="o",
            ms=2.5,
        )
    axes[0].set_ylabel("Tips as % of fare")
    axes[0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[1].set_ylabel("Share of trips with a tip")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for ax in axes:
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(-0.5, 23.5)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Pickup hour (weekdays)")
    _service_legend(fig, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_cbd_fee_map(zones: pd.DataFrame, geo: gpd.GeoDataFrame) -> plt.Figure:
    """Manhattan: share of pickups that paid the CBD fee, CBD outlined."""
    man = geo[geo["borough"] == "Manhattan"].merge(
        zones[["LocationID", "pickup_fee_share", "pickup_trips", "is_cbd"]],
        on="LocationID",
        how="left",
        suffixes=("_geo", ""),
    )
    fig, ax = plt.subplots(figsize=(3.6, 6.2))
    has = man["pickup_fee_share"].notna() & (
        man["pickup_trips"] >= MIN_TRIPS_FOR_SHARE
    )
    if (~has).any():
        man[~has].plot(ax=ax, color=NO_DATA, edgecolor=SURFACE, linewidth=0.4)
    man[has].plot(
        ax=ax,
        column="pickup_fee_share",
        cmap=SEQUENTIAL,
        vmin=0,
        vmax=1,
        edgecolor=SURFACE,
        linewidth=0.4,
    )
    cbd = man[man["is_cbd"].eq(True)]
    if len(cbd):
        # Simplified polygons leave hairline gaps; close them (30 ft, in
        # NY State Plane feet) before tracing the outer boundary.
        feet = cbd.geometry.to_crs("EPSG:2263")
        merged = feet.buffer(30).union_all().buffer(-30)
        outline = gpd.GeoSeries([merged], crs="EPSG:2263").to_crs(cbd.crs)
        outline.boundary.plot(ax=ax, color=INK, linewidth=1.2)
    sm = plt.cm.ScalarMappable(
        cmap=SEQUENTIAL, norm=plt.Normalize(vmin=0, vmax=1)
    )
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    cb.set_label(
        "Pickups that paid the CBD fee (from Jan 5)", fontsize=7, color=INK_2
    )
    ax.set_axis_off()
    ax.set_title(
        f"Manhattan CBD ({len(cbd)} zones, outlined)\n"
        "vs. share of pickups charged the fee\n"
        f"(grey: fewer than {MIN_TRIPS_FOR_SHARE} pickups)",
        fontsize=8.5,
    )
    fig.tight_layout()
    return fig


def fig_cbd_monthly_speed(cbd_monthly: pd.DataFrame) -> plt.Figure:
    """Monthly distance-weighted speed by CBD segment, Yellow and HVFHV."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    for ax, svc in zip(axes, ("yellow", "hvfhv")):
        d = cbd_monthly[cbd_monthly["service_type"] == svc]
        ends = []
        for seg in SEGMENTS:
            s = d[d["cbd_segment"] == seg].sort_values("pickup_month")
            if s.empty:
                continue
            speed = _speed(s).values
            ax.plot(
                s["pickup_month"],
                speed,
                color=SEGMENT_COLOR[seg],
                lw=1.2 if seg == "other" else 1.8,
                ls="--" if seg == "other" else "-",
            )
            x_end = s["pickup_month"].iloc[-1]
            ax.plot(
                [x_end],
                [speed[-1]],
                marker="o",
                ms=3.5,
                color=SEGMENT_COLOR[seg],
                zorder=5,
            )
            ends.append((seg, x_end, speed[-1]))
        label_y = _spread([e[2] for e in ends], min_gap=1.1)
        for (seg, x_end, _), y in zip(ends, label_y):
            ax.annotate(
                SEGMENT_LABEL[seg],
                (x_end, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.5,
                color=INK_2,
            )
        ax.set_title(SERVICE_LABEL[svc], fontsize=8.5)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels([m[0] for m in MONTHS])
        ax.set_xlim(0.7, 16.8)
        ax.set_xlabel("2025")
    axes[0].set_ylabel("Miles per hour (distance-weighted)")
    axes[0].set_ylim(bottom=0)
    fig.suptitle(
        "Average speed by CBD trip segment and month "
        "(descriptive; no pre-2025 baseline)",
        x=0.01,
        ha="left",
        fontsize=9.5,
    )
    fig.tight_layout()
    return fig


def cbd_launch_summary(cbd_launch: pd.DataFrame) -> pd.DataFrame:
    """Thu-Sat combined: trips per day and speed before vs. after the fee."""
    sums = [
        "n_trips",
        "n_days",
        "sum_distance_mi",
        "sum_duration_min",
        "sum_fare",
        "n_fare",
        "n_cbd_fee",
    ]
    g = (
        cbd_launch.groupby(["service_type", "cbd_segment", "period"])[sums]
        .sum()
        .reset_index()
    )
    g["trips_per_day"] = g["n_trips"] / g["n_days"]
    g["speed_mph"] = _speed(g)
    g["avg_fare"] = g["sum_fare"] / g["n_fare"].where(g["n_fare"] > 0)
    g["cbd_fee_share"] = g["n_cbd_fee"] / g["n_trips"]
    g["when"] = np.where(g["period"].str.startswith("pre"), "pre", "post")
    wide = g.pivot_table(
        index=["service_type", "cbd_segment"],
        columns="when",
        values=["trips_per_day", "speed_mph", "avg_fare", "cbd_fee_share"],
    )
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for m in ("trips_per_day", "speed_mph", "avg_fare"):
        wide[f"{m}_change_pct"] = 100 * (
            wide[f"{m}_post"] / wide[f"{m}_pre"] - 1
        )
    return wide


def fig_cbd_launch(cbd_launch: pd.DataFrame) -> plt.Figure:
    """Dumbbell: speed Thu-Sat Jan 2-4 vs. Jan 9-25 by CBD segment."""
    wide = cbd_launch_summary(cbd_launch)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    y = np.arange(len(SEGMENTS))
    for ax, svc in zip(axes, ("yellow", "hvfhv")):
        d = wide[wide["service_type"] == svc].set_index("cbd_segment")
        for i, seg in enumerate(SEGMENTS):
            if seg not in d.index:
                continue
            pre, post = (
                d.loc[seg, "speed_mph_pre"],
                d.loc[seg, "speed_mph_post"],
            )
            ax.plot([pre, post], [i, i], color=AXIS, lw=2, zorder=1)
            ax.scatter(
                pre,
                i,
                s=28,
                facecolor=SURFACE,
                edgecolor=INK_2,
                lw=1.2,
                zorder=3,
            )
            ax.scatter(post, i, s=28, color=AFTER_COLOR, zorder=3)
            change = d.loc[seg, "trips_per_day_change_pct"]
            ax.annotate(
                f"{change:+.0f}% trips/day",
                (max(pre, post), i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.5,
                color=INK_2,
            )
        ax.set_title(SERVICE_LABEL[svc], fontsize=8.5)
        ax.set_xlabel("Miles per hour (distance-weighted)")
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.45)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([SEGMENT_LABEL[s] for s in SEGMENTS])
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc=SURFACE,
            mec=INK_2,
            label="Thu-Sat Jan 2-4 (before fee)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=AFTER_COLOR,
            label="Thu-Sat Jan 9-25 (after fee)",
        ),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_correlations(correlations: pd.DataFrame) -> plt.Figure:
    """Pearson correlation matrices per service (lower triangle)."""
    feats = list(FEATURE_LABEL)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0))
    flat = axes.ravel()
    im = None
    for ax, svc in zip(flat, ("yellow", "hvfhv", "green")):
        d = correlations[correlations["service_type"] == svc]
        pos = {f: i for i, f in enumerate(feats)}
        m = np.full((len(feats), len(feats)), np.nan)
        for r in d.itertuples(index=False):
            if r.var_x in pos and r.var_y in pos and pd.notna(r.corr):
                m[pos[r.var_x], pos[r.var_y]] = r.corr
                m[pos[r.var_y], pos[r.var_x]] = r.corr
        np.fill_diagonal(m, 1.0)
        mask = np.triu(np.ones_like(m, dtype=bool), k=1)
        vals = np.ma.masked_where(mask | np.isnan(m), m)
        im = ax.imshow(vals, cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(len(feats)):
            for j in range(i + 1):
                v = m[i, j]
                if np.isnan(v):
                    continue
                ax.text(
                    j,
                    i,
                    f"{v:.2f}".replace("0.", ".").replace("-.", "-."),
                    ha="center",
                    va="center",
                    fontsize=4.8,
                    color="white" if abs(v) >= 0.6 else INK,
                )
        ax.set_xticks(range(len(feats)))
        ax.set_yticks(range(len(feats)))
        ax.set_xticklabels(
            [FEATURE_LABEL[f] for f in feats], rotation=90, fontsize=6
        )
        ax.set_yticklabels([FEATURE_LABEL[f] for f in feats], fontsize=6)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(SERVICE_LABEL[svc], fontsize=8.5)
    flat[3].set_axis_off()
    cb = fig.colorbar(
        im, ax=flat[3], fraction=0.5, shrink=0.6, location="left"
    )
    cb.outline.set_visible(False)
    cb.set_label(
        "Pearson r (blank: undefined, e.g. no passenger counts)",
        fontsize=7,
        color=INK_2,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class Figure:
    name: str
    func: Callable
    inputs: tuple[str, ...]
    caption: str


FIGURES: tuple[Figure, ...] = (
    Figure(
        "fig3_01_daily_volume",
        fig_daily_volume,
        ("volume_daily",),
        "Daily validated trips per service in 2025 (thin line: daily count; "
        "bold: centred 7-day mean). Dashed line: start of the MTA CBD "
        "congestion fee on 5 January 2025. Panels use separate y-scales.",
    ),
    Figure(
        "fig3_02_hourly_profile",
        fig_hourly_profile,
        ("volume_hourly",),
        "Share of each day type's trips by pickup hour, per service. "
        "Normalising to shares makes services of very different size "
        "comparable on one axis.",
    ),
    Figure(
        "fig3_03_weekday_hour_heatmap",
        fig_weekday_hour_heatmap,
        ("volume_hourly",),
        "Average pickups per hour by weekday and hour of day, 2025 (total "
        "trips divided by the number of each weekday in the year). Each "
        "panel has its own colour scale.",
    ),
    Figure(
        "fig3_04_pickup_choropleth",
        fig_pickup_choropleth,
        ("zone_stats", "geo"),
        "Average pickups per day by TLC taxi zone, 2025, on a log colour "
        "scale per service. Grey zones recorded no pickups for that service.",
    ),
    Figure(
        "fig3_05_dropoff_choropleth",
        fig_dropoff_choropleth,
        ("zone_stats", "geo"),
        "Average drop-offs per day by TLC taxi zone, 2025, on a log colour "
        "scale per service. Grey zones recorded no drop-offs.",
    ),
    Figure(
        "fig3_06_distributions",
        fig_distributions,
        ("histograms",),
        "Distributions of trip duration, distance and average speed (share "
        "of trips per fixed-width bin, computed in DuckDB over all validated "
        "trips). The share of trips beyond the plotted range is noted in "
        "each panel.",
    ),
    Figure(
        "fig3_07_speed_by_hour",
        fig_speed_by_hour,
        ("fare_tip_hourly",),
        "Distance-weighted average speed (total miles / total hours) by "
        "pickup hour, weekdays vs. weekends and federal holidays.",
    ),
    Figure(
        "fig3_08_fare_by_borough",
        fig_fare_by_borough,
        ("fare_tip_borough",),
        "Average fare (meter or base passenger fare, before tips, tolls and "
        "surcharges) by pickup borough and service. Yellow Flex Fare offset "
        "records carry no fare and are excluded; cells with fewer than "
        f"{MIN_TRIPS_FOR_MEAN:,} trips are hidden.",
    ),
    Figure(
        "fig3_09_tip_by_hour",
        fig_tip_by_hour,
        ("fare_tip_hourly",),
        "Weekday tipping by pickup hour: tips as a percentage of fare and "
        "the share of trips with a tip. Yellow and Green use card payments "
        "only (cash tips are not recorded); HVFHV includes all in-app tips.",
    ),
    Figure(
        "fig3_10_cbd_fee_map",
        fig_cbd_fee_map,
        ("zones", "geo"),
        "Manhattan taxi zones shaded by the share of pickups (all services, "
        "5 January to 31 December 2025) charged the CBD congestion fee. The "
        "outline marks the CBD zone set derived from the zone geometry at "
        "or south of 60th Street.",
    ),
    Figure(
        "fig3_11_cbd_monthly_speed",
        fig_cbd_monthly_speed,
        ("cbd_monthly",),
        "Monthly distance-weighted speed by CBD trip segment for Yellow taxi "
        "and HVFHV trips. Descriptive only: the study covers 2025 alone, so "
        "seasonal effects cannot be separated from congestion pricing.",
    ),
    Figure(
        "fig3_12_cbd_launch",
        fig_cbd_launch,
        ("cbd_launch",),
        "Average speed by CBD segment on Thursday-Saturday 2-4 January "
        "(before the fee) vs. the same weekdays 9-25 January (after), with "
        "the change in trips per day. New Year's Day is excluded; the "
        "pre-fee days fall in the holiday week, so differences are "
        "descriptive, not causal.",
    ),
    Figure(
        "fig3_13_correlations",
        fig_correlations,
        ("correlations",),
        "Pearson correlations between numeric trip features per service, "
        "computed with DuckDB corr() over all validated trips (pairwise "
        "complete observations). Blank cells are undefined (for example, "
        "HVFHV records no passenger counts).",
    ),
)


def save(fig: plt.Figure, path: Path, dpi: int = DPI) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def render(figure: Figure, data: dict) -> plt.Figure:
    with plt.rc_context(RC):
        return figure.func(*(data[name] for name in figure.inputs))


def make_all(
    agg_dir: Path = DEFAULT_AGG_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
    names: list[str] | None = None,
    dpi: int = DPI,
) -> list[dict]:
    data = load_all(agg_dir)
    chosen = [f for f in FIGURES if not names or f.name in names]
    written = []
    for figure in chosen:
        path = save(render(figure, data), fig_dir / f"{figure.name}.png", dpi)
        written.append(
            {"name": figure.name, "path": path, "caption": figure.caption}
        )
        log.info("%-32s %7.1f KiB", figure.name, path.stat().st_size / 1024)
    if not names:
        write_captions(written, fig_dir / CAPTIONS_NAME)
    return written


def write_captions(written: list[dict], path: Path) -> Path:
    lines = ["# Chapter 3 figures", ""]
    for i, item in enumerate(written, 1):
        rel = Path(item["path"]).name
        lines += [f"**Figure 3.{i}** (`{rel}`). {item['caption']}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(
        prog="python -m src.eda.figures",
        description="Render the Chapter 3 figures at 300 DPI.",
    )
    p.add_argument("--agg-dir", type=Path, default=DEFAULT_AGG_DIR)
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    p.add_argument("--only", nargs="+", metavar="NAME")
    p.add_argument("--dpi", type=int, default=DPI)
    args = p.parse_args(argv)
    make_all(args.agg_dir, args.fig_dir, args.only, args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
