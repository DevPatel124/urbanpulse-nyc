"""Anomaly Monitor: demand spikes (Nov-Dec 2025) and anomalous trips."""

import plotly.graph_objects as go
import streamlit as st

from app import config, data, helpers

st.title("Anomaly Monitor")
st.caption(
    "Flags are descriptive: they mark unusual "
    "records, not confirmed events or errors."
)

spikes_tab, trips_tab = st.tabs(["Demand spikes", "Anomalous trips"])

# ------------------------------------------------------------ demand spikes
with spikes_tab:
    man = data.load_manifest("spikes_manifest")
    spikes = data.load_demand_spikes()
    rule = man["rule"] if isinstance(man["rule"], dict) else {}
    st.markdown(
        "**Method.** For each test zone-hour, the residual is actual minus "
        "the LightGBM forecast, scaled by that zone's median and median "
        "absolute deviation (MAD) of validation residuals (Sep-Oct 2025): "
        f"`{rule.get('z', 'robust z-score')}`. A zone-hour is flagged when "
        f"{rule.get('flag', 'z >= 3.5 and actual > forecast')}, and "
        "consecutive flagged hours in one zone form one event. "
        f"{man['zones_with_mad_floor']} near-empty zones use the 1-trip MAD "
        "floor. No external causes are attributed to spikes."
    )
    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Flagged zone-hours",
        f"{man['flagged_zone_hours']:,}",
        help=f"Of {man['scored_zone_hours']:,} scored test zone-hours.",
        border=True,
    )
    k2.metric("Flag rate", f"{man['flag_rate_pct']:.2f}%", border=True)
    k3.metric("Events", f"{man['events']:,}", border=True)

    first = spikes["pickup_hour"].min().date()
    last = spikes["pickup_hour"].max().date()
    start, end = st.slider(
        "Dates",
        min_value=first,
        max_value=last,
        value=(first, last),
        format="ddd D MMM",
        key="spike_dates",
    )
    per_day = helpers.spikes_per_day(spikes, start, end)
    if per_day["flagged"].sum() == 0:
        st.info("No flagged zone-hours in the selected dates.")
    else:
        holiday = per_day["holiday"].notna()
        colors = [
            config.MODEL_COLOR["xgboost"] if h
            else config.MODEL_COLOR["lightgbm"]
            for h in holiday
        ]
        bars = go.Figure(
            go.Bar(
                x=per_day["date"],
                y=per_day["flagged"],
                marker={"color": colors},
                customdata=per_day[["excess_trips"]].assign(
                    h=per_day["holiday"].fillna("")
                ),
                hovertemplate="%{x|%a %d %b}: %{y:,} flagged zone-hours"
                "<br>%{customdata[0]:,.0f} excess trips"
                "<br>%{customdata[1]}<extra></extra>",
            )
        )
        bars.update_layout(
            height=300,
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
            yaxis={"title": "Flagged zone-hours"},
            xaxis={"tickformat": "%d %b"},
            bargap=0.15,
        )
        st.plotly_chart(bars)
        st.caption(
            "Orange bars are federal holidays. Other busy days (for example "
            "New Year's Eve or Christmas Eve) are not federal holidays."
        )

    events = helpers.filter_events(
        helpers.spike_events(spikes, data.load_zones()), start, end
    )
    st.markdown(f"**Events in the selected dates: {len(events):,}** "
                "(largest excess first)")
    if events.empty:
        st.info("No spike events in the selected dates.")
    else:
        st.dataframe(
            events.assign(holiday=events["holiday"].fillna("")),
            hide_index=True,
            height=360 if len(events) > 9 else "auto",
            column_order=[
                "event_id",
                "zone",
                "borough",
                "start",
                "end",
                "hours",
                "actual",
                "predicted",
                "excess_trips",
                "peak_z",
                "holiday",
            ],
            column_config={
                "event_id": st.column_config.NumberColumn("Rank"),
                "zone": "Zone",
                "borough": "Borough",
                "start": st.column_config.DatetimeColumn(
                    "Start", format="ddd D MMM, HH:mm"
                ),
                "end": st.column_config.DatetimeColumn(
                    "Last hour", format="ddd D MMM, HH:mm"
                ),
                "hours": "Hours",
                "actual": st.column_config.NumberColumn(
                    "Actual", format="localized"
                ),
                "predicted": st.column_config.NumberColumn(
                    "Forecast", format="%.0f"
                ),
                "excess_trips": st.column_config.NumberColumn(
                    "Excess trips", format="%.0f"
                ),
                "peak_z": st.column_config.NumberColumn(
                    "Peak z", format="%.1f"
                ),
                "holiday": "Federal holiday",
            },
        )
        st.caption(
            "Events overlapping the selected dates. A holiday is shown when "
            "the event starts or ends on a federal holiday."
        )

# -------------------------------------------------------- anomalous trips
with trips_tab:
    tman = data.load_manifest("trips_manifest")
    trips = data.load_anomalous_trips()
    profiles = data.load_trip_anomaly_profiles()
    iso = tman["isolation_forest"]
    size = tman["sample"]["size_per_service"]
    st.markdown(
        f"**Method.** A fixed hash sample of {size:,} validated trips per "
        "service is scored on log-scaled duration, distance, speed and fare "
        "per mile. Isolation Forest (contamination "
        f"{100 * iso['contamination']:.0f}%, per service) flags the most "
        "isolated combinations; a robust z-score flags any single feature "
        "with |z| >= 3.5. **Caveat:** most taxi z-score flags reflect "
        "record-quality patterns, such as near-zero recorded distance with "
        "a charged fare or tiny fares on multi-mile trips, rather than "
        "unusual travel."
    )
    c1, c2 = st.columns([1.5, 2])
    service = c1.radio(
        "Service",
        config.SERVICES,
        format_func=config.SERVICE_LABEL.get,
        horizontal=True,
        key="trip_service",
    )
    methods = c2.multiselect(
        "Flagged by",
        list(helpers.METHOD_LABEL),
        default=list(helpers.METHOD_LABEL),
        format_func=helpers.METHOD_LABEL.get,
        key="trip_methods",
    )
    label = config.SERVICE_LABEL[service]
    if not methods:
        st.info("Select at least one method to see flagged trips.")
    else:
        sel = helpers.filter_trips(trips, service, methods)
        if sel.empty:
            st.info(f"No {label} trips flagged by the selected methods.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Flagged trips (selection)",
                f"{len(sel):,}",
                help=f"Out of {size:,} sampled {label} trips.",
                border=True,
            )
            k2.metric(
                "Isolation Forest flags",
                f"{int(sel['if_flag'].sum()):,}",
                border=True,
            )
            k3.metric(
                "Robust z flags",
                f"{int(sel['z_flag'].sum()):,}",
                border=True,
            )
            st.markdown("**What triggered the robust z flags**")
            zb = helpers.z_breakdown(sel)
            if zb["n"].sum() == 0:
                st.info("No robust z flags in this selection.")
            else:
                fig = go.Figure()
                for direction, color in (
                    ("high", config.MODEL_COLOR["xgboost"]),
                    ("low", config.MODEL_COLOR["lightgbm"]),
                ):
                    d = zb[zb["z_direction"] == direction]
                    fig.add_bar(
                        y=d["feature"],
                        x=d["n"],
                        name=f"Unusually {direction}",
                        orientation="h",
                        marker={"color": color},
                        hovertemplate="%{y}, " + direction
                        + ": %{x:,} trips<extra></extra>",
                    )
                fig.update_layout(
                    barmode="group",
                    height=280,
                    margin={"l": 10, "r": 10, "t": 10, "b": 10},
                    xaxis={"title": "Flagged trips"},
                    yaxis={"autorange": "reversed"},
                    legend={"orientation": "h", "y": -0.25, "x": 0},
                )
                st.plotly_chart(fig)
                st.caption(
                    "Each z-flagged trip is counted once, under the feature "
                    "with the largest |z|."
                )

    st.markdown(f"**Typical {label} trips: flagged vs all sampled "
                "(medians)**")
    prof = helpers.profile_table(profiles, service)
    if prof.empty:
        st.info(f"No profile rows for {label}.")
    else:
        st.dataframe(
            prof,
            hide_index=True,
            column_order=[
                "group_label",
                "n",
                "median_duration_min",
                "median_distance_mi",
                "median_speed_mph",
                "median_fare_per_mile",
                "median_fare_usd",
            ],
            column_config={
                "group_label": "Group",
                "n": st.column_config.NumberColumn(
                    "Trips", format="localized"
                ),
                "median_duration_min": st.column_config.NumberColumn(
                    "Duration (min)", format="%.1f"
                ),
                "median_distance_mi": st.column_config.NumberColumn(
                    "Distance (mi)", format="%.2f"
                ),
                "median_speed_mph": st.column_config.NumberColumn(
                    "Speed (mph)", format="%.1f"
                ),
                "median_fare_per_mile": st.column_config.NumberColumn(
                    "Fare per mile", format="$%.2f"
                ),
                "median_fare_usd": st.column_config.NumberColumn(
                    "Fare", format="$%.2f"
                ),
            },
        )
        st.caption(
            "Groups overlap: the Isolation Forest and robust z rows include "
            "trips flagged by both. Medians use the trips that have each "
            "value (no fare for Flex Fare offset trips). This table is not "
            "affected by the method filter above."
        )
