"""Forecast Explorer: actual vs LightGBM 1-hour-ahead forecasts by zone."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import config, data, helpers

# Default window: the example week of Figure 4.4 (Mon 8 to Sun 14 Dec).
DEFAULT_WEEK = (pd.Timestamp("2025-12-08"), pd.Timestamp("2025-12-14"))

manifest = data.load_manifest("forecast_manifest")
forecast = data.load_forecast_test()
zones = data.load_zones()
tm = manifest["test_metrics"]

st.title("Forecast Explorer")
st.caption(
    f"Test period ({manifest['first_hour'][:10]} to "
    f"{manifest['last_hour'][:10]}): actual pickups vs the "
    f"{manifest['label']} forecast, 1 hour ahead, per taxi zone. "
    "Predictions are precomputed; no model runs in the app."
)

labels = helpers.zone_labels(zones)
present = set(forecast["zone_id"].unique())
labels = {k: v for k, v in labels.items() if k in present}
options = list(labels)
totals = forecast.groupby("zone_id")["actual"].sum()
busiest = int(totals.idxmax())

first = forecast["pickup_hour"].min().date()
last = forecast["pickup_hour"].max().date()
default = tuple(
    min(max(d.date(), first), last) for d in DEFAULT_WEEK
)

c1, c2 = st.columns([2, 3])
zone_id = c1.selectbox(
    "Zone",
    options,
    index=options.index(busiest),
    format_func=labels.get,
    key="forecast_zone",
)
start, end = c2.slider(
    "Date window",
    min_value=first,
    max_value=last,
    value=default,
    format="ddd D MMM",
)

window = helpers.forecast_window(forecast, zone_id, start, end)
if window.empty:
    st.info("No forecast hours in the selected window.")
else:
    sel = helpers.selection_metrics(window)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hours scored", f"{sel['n']:,}", border=True)
    m2.metric("Actual pickups", f"{sel['actual']:,.0f}", border=True)
    m3.metric(
        "MAE (selection)",
        helpers.fmt_value(sel["MAE"], ".2f"),
        help="Mean absolute error, trips per zone-hour.",
        border=True,
    )
    m4.metric(
        "WAPE (selection)",
        helpers.fmt_value(sel["WAPE"], ".1f", "", "%"),
        help="Sum of absolute errors / sum of actual pickups.",
        border=True,
    )

    fig = go.Figure()
    fig.add_scatter(
        x=window["pickup_hour"],
        y=window["actual"],
        mode="lines",
        name="Actual",
        line={"color": config.ACTUAL_COLOR, "width": 1.6},
        hovertemplate="%{y:,} actual<extra></extra>",
    )
    fig.add_scatter(
        x=window["pickup_hour"],
        y=window["predicted"],
        mode="lines",
        name="LightGBM forecast",
        line={"color": config.MODEL_COLOR["lightgbm"], "width": 2},
        hovertemplate="%{y:,.1f} forecast<extra></extra>",
    )
    for ts in window.loc[window["is_dst_transition"], "pickup_hour"]:
        fig.add_shape(
            type="line",
            x0=ts,
            x1=ts,
            y0=0,
            y1=1,
            yref="paper",
            line={"color": config.INK_2, "width": 1, "dash": "dash"},
        )
        fig.add_annotation(
            x=ts,
            y=1,
            yref="paper",
            text="DST: two clock hours, not scored",
            showarrow=False,
            xanchor="left",
            font={"size": 11, "color": config.INK_2},
        )
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0},
        yaxis={"title": "Pickups per hour", "rangemode": "tozero"},
    )
    st.plotly_chart(fig)
    if sel["actual"] == 0:
        st.info("This zone recorded no pickups in the selected window.")
    st.caption(
        "Actual = Yellow + Green + HVFHV pickups. Selection metrics use the "
        "exported forecasts (rounded to 2 decimals) and exclude the "
        "daylight-saving transition hour (2 Nov, 01:00)."
    )

st.subheader("City-level test metrics")
c = st.columns(4)
c[0].metric("MAE", f"{tm['MAE']:.3f}", help="Trips per zone-hour.")
c[1].metric("RMSE", f"{tm['RMSE']:.3f}")
c[2].metric("MAPE", f"{tm['MAPE']:.2f}%")
c[3].metric("WAPE", f"{tm['WAPE']:.2f}%")
st.caption(
    f"All {tm['n']:,} test zone-hours. {manifest['label']}, selected by "
    f"{manifest['selected_by']}; refit on "
    f"{manifest['fit_on'].replace('+', ' + ')}. {manifest['mape_note']}"
)
