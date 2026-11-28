"""Time Trends: daily volume, weekday x hour heatmap, CBD monthly speed."""

import plotly.graph_objects as go
import streamlit as st

from app import config, data, helpers

st.title("Time Trends")
st.caption("Full study year 2025, validated trips, by pickup time.")

service = st.radio(
    "Service",
    config.SERVICES,
    index=config.SERVICES.index("hvfhv"),
    format_func=config.SERVICE_LABEL.get,
    horizontal=True,
)
color = config.SERVICE_COLOR[service]
label = config.SERVICE_LABEL[service]

# ------------------------------------------------------------ daily trips
st.subheader("Daily trips")
series = helpers.daily_series(data.load_volume_daily(), service)
if series.empty:
    st.info(f"No daily trips recorded for {label}.")
else:
    first = series["pickup_date"].min().date()
    last = series["pickup_date"].max().date()
    start, end = st.slider(
        "Date range",
        min_value=first,
        max_value=last,
        value=(first, last),
        format="D MMM YYYY",
    )
    view = helpers.filter_dates(series, start, end)
    if view.empty:
        st.info("No days in the selected range.")
    else:
        fig = go.Figure()
        fig.add_scatter(
            x=view["pickup_date"],
            y=view["n_trips"],
            mode="lines",
            name="Daily",
            line={"color": color, "width": 1},
            opacity=0.4,
            customdata=view["holiday"].fillna(""),
            hovertemplate="%{x|%a %d %b}: %{y:,} trips"
            "<br>%{customdata}<extra></extra>",
        )
        fig.add_scatter(
            x=view["pickup_date"],
            y=view["rolling_7d"],
            mode="lines",
            name="7-day mean (centred)",
            line={"color": color, "width": 2.5},
            hovertemplate="%{x|%d %b}: %{y:,.0f} (7-day mean)"
            "<extra></extra>",
        )
        fee = config.CBD_FEE_START
        if view["pickup_date"].min() <= fee <= view["pickup_date"].max():
            fig.add_shape(
                type="line",
                x0=fee,
                x1=fee,
                y0=0,
                y1=1,
                yref="paper",
                line={"color": config.INK_2, "width": 1, "dash": "dash"},
            )
            fig.add_annotation(
                x=fee,
                y=1,
                yref="paper",
                text="CBD fee starts (5 Jan)",
                showarrow=False,
                xanchor="left",
                font={"size": 11, "color": config.INK_2},
            )
        fig.update_layout(
            height=340,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            legend={"orientation": "h", "y": 1.12, "x": 0},
            yaxis={"title": "Trips per day", "rangemode": "tozero"},
            hovermode="x unified",
        )
        st.plotly_chart(fig)
        st.caption(
            f"{int(view['n_trips'].sum()):,} {label} trips from "
            f"{start:%d %b} to {end:%d %b %Y}. Hover a day to see federal "
            "holidays."
        )

# --------------------------------------------------- weekday x hour heatmap
st.subheader("When trips happen: average pickups per hour")
grid = helpers.weekday_hour_grid(data.load_volume_hourly(), service)
if grid.to_numpy().sum() == 0:
    st.info(f"No hourly trips recorded for {label}.")
else:
    ramp = config.BLUE_RAMP
    heat = go.Figure(
        go.Heatmap(
            z=grid.to_numpy(),
            x=[f"{h:02d}:00" for h in grid.columns],
            y=list(config.WEEKDAYS),
            colorscale=[
                [i / (len(ramp) - 1), c] for i, c in enumerate(ramp)
            ],
            zmin=0,
            colorbar={"title": {"text": "Trips / hour"}},
            hovertemplate="%{y} %{x}: %{z:,.0f} trips per hour"
            "<extra></extra>",
        )
    )
    heat.update_layout(
        height=330,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        yaxis={"autorange": "reversed"},
        xaxis={"title": "Pickup hour", "dtick": 2},
    )
    st.plotly_chart(heat)
    st.caption(
        "Total 2025 pickups in each weekday-hour cell divided by the number "
        "of times that weekday occurs in 2025."
    )

# -------------------------------------------------- CBD monthly speed
st.subheader("Monthly speed by CBD trip segment (descriptive)")
speed = helpers.cbd_speed_by_month(
    data.load_cbd_monthly(), service, config.MIN_TRIPS_FOR_MEAN
)
if speed.empty:
    st.info(
        f"Too few {label} trips per segment and month to show speeds "
        f"(minimum {config.MIN_TRIPS_FOR_MEAN:,})."
    )
else:
    line = go.Figure()
    for seg, d in speed.groupby("cbd_segment", sort=False):
        other = seg == "other"
        line.add_scatter(
            x=[config.MONTHS[m - 1] for m in d["pickup_month"]],
            y=d["speed_mph"],
            mode="lines+markers",
            name=config.SEGMENT_LABEL[seg],
            line={
                "color": config.SEGMENT_COLOR[seg],
                "width": 1.5 if other else 2.5,
                "dash": "dash" if other else "solid",
            },
            marker={"size": 5},
            customdata=d["n_trips"],
            hovertemplate="%{x}: %{y:.2f} mph (%{customdata:,.0f} trips)"
            "<extra>" + config.SEGMENT_LABEL[seg] + "</extra>",
        )
    line.update_layout(
        height=360,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        yaxis={"title": "Miles per hour (distance-weighted)",
               "rangemode": "tozero"},
        xaxis={"categoryorder": "array",
               "categoryarray": list(config.MONTHS)},
        legend={"orientation": "h", "y": -0.18, "x": 0},
    )
    st.plotly_chart(line)
st.caption(
    "Descriptive only: the study covers 2025 alone, with no pre-2025 "
    "baseline, so seasonal effects cannot be separated from congestion "
    "pricing. Speed = total miles / total hours. Segment-months with fewer "
    f"than {config.MIN_TRIPS_FOR_MEAN:,} trips are hidden."
)
