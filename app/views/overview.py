"""Overview KPIs: scale, data quality, CBD fees and headline model results.

Every number is read at runtime from the committed aggregates, the Week 5
manifests and the three small report files; nothing is hard-coded.
"""

import streamlit as st

from app import config, data, helpers

st.title("Overview KPIs")
st.caption(
    "Validated NYC TLC trip records for 2025 (Yellow taxi, Green taxi and "
    "HVFHV), computed from precomputed aggregates. No live model "
    "inference: model results come from the Week 5 evaluation."
)

daily = data.load_volume_daily()
quality, totals = data.load_data_quality()
metrics = data.load_model_metrics()
forecast = data.load_manifest("forecast_manifest")
spikes = data.load_manifest("spikes_manifest")
profiles = data.load_trip_anomaly_profiles()
trips_manifest = data.load_manifest("trips_manifest")

summary = helpers.service_summary(daily)
tm = forecast["test_metrics"]
models = helpers.model_test_table(metrics, winner=forecast["model"])
ridge = models[models["model"] == "ridge"]
total_trips = int(summary["n_trips"].sum())

# ------------------------------------------------------------ KPI row
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Validated trips, 2025",
    helpers.fmt_count(total_trips),
    help=f"{total_trips:,} trips across the three services.",
    border=True,
)
k2.metric(
    "Records kept after validation",
    f"{100 * totals['rows_kept'] / totals['rows_in']:.2f}%",
    help=(
        f"{totals['rows_kept']:,} of {totals['rows_in']:,} raw records "
        "passed every validation rule."
    ),
    border=True,
)
k3.metric(
    "CBD fees recorded",
    f"${summary['cbd_fee_usd'].sum() / 1e6:,.1f}M",
    help="Sum of cbd_congestion_fee over validated trips (fee from 5 Jan).",
    border=True,
)
if ridge.empty:
    k4.metric("Forecast error (WAPE, test)", f"{tm['WAPE']:.2f}%",
              border=True)
else:
    k4.metric(
        "Forecast error (WAPE, test)",
        f"{tm['WAPE']:.2f}%",
        delta=f"{tm['WAPE'] - float(ridge['WAPE'].iloc[0]):+.2f} pts "
        "vs Ridge",
        delta_color="inverse",
        help=f"{forecast['label']}, Nov-Dec 2025 test period.",
        border=True,
    )

# ------------------------------------------------------ trips by service
st.subheader("Trips by service")
table = summary.assign(
    service=summary["service_type"].map(config.SERVICE_LABEL),
    trips_per_day=summary["trips_per_day"].round().astype("int64"),
)
st.dataframe(
    table,
    hide_index=True,
    column_order=[
        "service",
        "n_trips",
        "share_pct",
        "trips_per_day",
        "avg_distance_mi",
        "avg_duration_min",
        "avg_fare_usd",
        "cbd_fee_usd",
        "cbd_charged_pct",
    ],
    column_config={
        "service": "Service",
        "n_trips": st.column_config.NumberColumn("Trips", format="localized"),
        "share_pct": st.column_config.NumberColumn("Share", format="%.1f%%"),
        "trips_per_day": st.column_config.NumberColumn(
            "Trips per day", format="localized"
        ),
        "avg_distance_mi": st.column_config.NumberColumn(
            "Avg distance (mi)", format="%.2f"
        ),
        "avg_duration_min": st.column_config.NumberColumn(
            "Avg duration (min)", format="%.2f"
        ),
        "avg_fare_usd": st.column_config.NumberColumn(
            "Avg fare", format="$%.2f"
        ),
        "cbd_fee_usd": st.column_config.NumberColumn(
            "CBD fees", format="dollar"
        ),
        "cbd_charged_pct": st.column_config.NumberColumn(
            "Trips charged CBD fee", format="%.1f%%"
        ),
    },
)
st.caption(
    "Average fare is the meter fare (Yellow, Green) or base passenger fare "
    "(HVFHV), before tips, tolls and surcharges; Yellow Flex Fare offset "
    "records carry no fare and are excluded from it."
)

# ----------------------------------------------------------- data quality
st.subheader("Data quality")
quality = quality.assign(
    service=quality["service_type"].map(config.SERVICE_LABEL)
)
st.dataframe(
    quality,
    hide_index=True,
    column_order=[
        "service",
        "rows_in",
        "rows_removed",
        "rows_kept",
        "retained_pct",
        "fare_offsets_kept",
    ],
    column_config={
        "service": "Service",
        "rows_in": st.column_config.NumberColumn(
            "Raw records", format="localized"
        ),
        "rows_removed": st.column_config.NumberColumn(
            "Removed", format="localized"
        ),
        "rows_kept": st.column_config.NumberColumn(
            "Validated", format="localized"
        ),
        "retained_pct": st.column_config.NumberColumn(
            "Retained", format="%.2f%%"
        ),
        "fare_offsets_kept": st.column_config.NumberColumn(
            "Flex Fare offsets kept", format="localized"
        ),
    },
)
st.caption(
    "Each removed record is counted under the first validation rule it "
    "fails. Yellow Flex Fare offset records are kept with their fare set "
    "to missing."
)

# -------------------------------------------------------- model results
st.subheader("Demand forecasting: test period (Nov-Dec 2025)")
st.dataframe(
    models,
    hide_index=True,
    column_order=["label", "MAE", "RMSE", "MAPE", "WAPE", "selected"],
    column_config={
        "label": "Model",
        "MAE": st.column_config.NumberColumn("MAE", format="%.3f"),
        "RMSE": st.column_config.NumberColumn("RMSE", format="%.3f"),
        "MAPE": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
        "WAPE": st.column_config.NumberColumn("WAPE", format="%.2f%%"),
        "selected": st.column_config.CheckboxColumn("Selected"),
    },
)
if not ridge.empty:
    gain = -helpers.relative_change_pct(
        tm["MAE"], float(ridge["MAE"].iloc[0])
    )
    st.markdown(
        f"**{forecast['label']}** has a test MAE of {tm['MAE']:.3f} trips "
        f"per zone-hour, {gain:.1f}% lower than Ridge "
        f"({float(ridge['MAE'].iloc[0]):.3f})."
    )
st.caption(
    f"1-hour-ahead pickups per zone and hour; n = {tm['n']:,} test "
    f"zone-hours. Selected by {forecast['selected_by']}; refit on "
    f"{forecast['fit_on'].replace('+', ' + ')}. {forecast['mape_note']}"
)

# ------------------------------------------------------ anomaly headline
st.subheader("Anomaly detection")
rates = helpers.isolation_forest_rates(profiles)
iso = trips_manifest["isolation_forest"]
flagged = ", ".join(
    f"{config.SERVICE_LABEL[r.service_type]} {int(r.flagged):,}"
    for r in rates.itertuples(index=False)
)
a1, a2, a3 = st.columns(3)
a1.metric(
    "Demand spikes (test zone-hours)",
    f"{spikes['flag_rate_pct']:.2f}%",
    help=(
        f"{spikes['flagged_zone_hours']:,} of "
        f"{spikes['scored_zone_hours']:,} zone-hours flagged."
    ),
    border=True,
)
a2.metric(
    "Spike events",
    f"{spikes['events']:,}",
    help="Consecutive flagged hours in one zone form one event.",
    border=True,
)
a3.metric(
    "Isolation Forest flag rate (trips)",
    f"{100 * iso['contamination']:.2f}% per service",
    help=(
        f"Contamination setting, applied to each service's "
        f"{trips_manifest['sample']['size_per_service']:,}-trip sample "
        "(trips with all four features; Yellow Flex Fare offset trips "
        f"have no fare and are not scored). Flagged: {flagged}."
    ),
    border=True,
)
st.caption("Details, methods and caveats are on the Anomaly Monitor page.")
