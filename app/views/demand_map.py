"""Demand Map: zone choropleth of trips per day, plus a zone detail panel."""

import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from app import config, data, helpers

DIRECTIONS = {"pickup": "Pickups", "dropoff": "Drop-offs"}

st.title("Demand Map")
st.caption(
    "Average trips per day by TLC taxi zone, 2025. Select a zone (type to "
    "search) to see its hourly profile."
)

zones = data.load_zones()
geojson = data.load_taxi_zones()
stats = data.load_zone_stats()

c1, c2, c3 = st.columns([1.1, 2.1, 2])
direction = c1.radio(
    "Trips by", list(DIRECTIONS), format_func=DIRECTIONS.get, horizontal=True
)
service = c2.radio(
    "Service",
    config.SERVICES,
    index=config.SERVICES.index("hvfhv"),
    format_func=config.SERVICE_LABEL.get,
    horizontal=True,
)
per_day = helpers.zone_per_day(stats, service, direction)
labels = helpers.zone_labels(zones)
options = list(labels)
mapped = per_day[per_day["LocationID"].isin(labels)]
busiest = (
    int(mapped.loc[mapped["n_trips"].idxmax(), "LocationID"])
    if not mapped.empty
    else options[0]
)
zone_id = c3.selectbox(
    "Zone",
    options,
    index=options.index(busiest),
    format_func=labels.get,
    key="demand_map_zone",
)

unit = DIRECTIONS[direction].lower()
label = config.SERVICE_LABEL[service]
left, right = st.columns([3, 2], gap="large")

# --------------------------------------------------------------- the map
with left:
    if mapped.empty:
        st.info(f"No {label} {unit} recorded in any mapped zone.")
    else:
        fc, vmin, vmax = helpers.choropleth_geojson(geojson, per_day, unit)
        selected = [
            f for f in fc["features"]
            if f["properties"]["LocationID"] == zone_id
        ]
        layers = [
            pdk.Layer(
                "GeoJsonLayer",
                fc,
                pickable=True,
                stroked=True,
                filled=True,
                get_fill_color="properties.fill",
                get_line_color=[255, 255, 255, 160],
                line_width_min_pixels=0.5,
            ),
            pdk.Layer(
                "GeoJsonLayer",
                {"type": "FeatureCollection", "features": selected},
                pickable=False,
                stroked=True,
                filled=False,
                get_line_color=helpers.hex_to_rgb(config.INK),
                line_width_min_pixels=2.5,
            ),
        ]
        deck = pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=40.70, longitude=-73.94, zoom=9.4
            ),
            map_provider="carto",
            map_style=pdk.map_styles.CARTO_LIGHT,
            tooltip={"html": "<b>{zone}</b> ({borough})<br/>{label}"},
        )
        st.pydeck_chart(deck, height=560)
        st.markdown(
            helpers.legend_html(vmin, vmax, unit), unsafe_allow_html=True
        )
        st.caption(
            f"{label}: {unit} per day by zone (2025 total / "
            f"{helpers.DAYS_IN_YEAR} days). Grey zones recorded none. "
            "Zones 264-265 (Unknown, Outside of NYC) have no polygon."
        )

# --------------------------------------------------------- zone details
with right:
    info = zones.set_index("LocationID").loc[zone_id]
    st.subheader(str(info["zone"]))
    tags = [str(info["borough"]), str(info["service_zone"])]
    if bool(info["is_cbd"]):
        tags.append("Manhattan CBD")
    st.caption(" · ".join(tags))
    row = per_day[per_day["LocationID"] == zone_id]
    if row.empty or int(row["n_trips"].iloc[0]) == 0:
        st.info(f"No {label} {unit} recorded in this zone in 2025.")
    else:
        r = row.iloc[0]
        m1, m2 = st.columns(2)
        m1.metric(f"{DIRECTIONS[direction]} per day", f"{r['per_day']:,.1f}")
        m2.metric(f"{DIRECTIONS[direction]} in 2025", f"{int(r['n_trips']):,}")
        fv = helpers.fmt_value
        st.markdown(
            f"**{fv(r['avg_distance_mi'], '.2f', '', ' mi')}** avg distance"
            f" · **{fv(r['avg_duration_min'], '.1f', '', ' min')}** avg "
            f"duration · **{fv(r['avg_fare'], '.2f', '$')}** avg fare"
        )
        profile = helpers.zone_hourly_profile(
            data.load_zone_hourly(), zone_id, service, direction
        )
        fig = go.Figure()
        for day_type, dash in (("weekday", "solid"),
                               ("weekend/holiday", "dot")):
            fig.add_scatter(
                x=profile["pickup_hour"],
                y=profile[day_type],
                mode="lines+markers",
                name="Weekdays" if day_type == "weekday"
                else "Weekends and holidays",
                line={"color": config.SERVICE_COLOR[service], "dash": dash},
                marker={"size": 4},
                hovertemplate="%{x:02d}:00: %{y:,.1f} per hour"
                "<extra></extra>",
            )
        fig.update_layout(
            title={"text": f"Average {unit} per hour", "x": 0,
                   "font": {"size": 14}},
            height=320,
            margin={"l": 10, "r": 10, "t": 40, "b": 10},
            xaxis={"title": "Hour of day", "dtick": 3},
            yaxis={"rangemode": "tozero"},
            legend={"orientation": "h", "y": -0.25, "x": 0},
        )
        st.plotly_chart(fig)
        st.caption(
            "Trips in each hour divided by the number of weekdays (or "
            "weekend days and federal holidays) in 2025. Distance, "
            f"duration and fare are means over trips "
            f"{'starting' if direction == 'pickup' else 'ending'} here."
        )
