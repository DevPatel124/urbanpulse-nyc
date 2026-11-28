"""Pure helpers behind the Overview, Time Trends and Demand Map pages."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app import config, data, helpers
from app.config import REPO_ROOT


# --------------------------------------------------------------- numbers
def test_ratio_is_nan_for_zero_or_missing_denominator():
    out = helpers.ratio([1.0, 2.0, 3.0], [2.0, 0.0, np.nan])
    assert out.iloc[0] == 0.5
    assert out.iloc[1:].isna().all()


@pytest.mark.parametrize(
    "n, text",
    [(291_315_256, "291.3M"), (576_168, "576.2K"), (999, "999"),
     (1_500_000_000, "1.5B")],
)
def test_fmt_count(n, text):
    assert helpers.fmt_count(n) == text


def test_fmt_value():
    assert helpers.fmt_value(26.913, ".2f", "$") == "$26.91"
    assert helpers.fmt_value(5.0, ".1f", "", " mi") == "5.0 mi"
    assert helpers.fmt_value(np.nan, ".2f", "$") == "n/a"
    assert helpers.fmt_value(None, ".2f") == "n/a"


def test_relative_change_pct():
    assert helpers.relative_change_pct(13.84, 19.414) == pytest.approx(
        -28.71, abs=0.01
    )
    assert np.isnan(helpers.relative_change_pct(1.0, 0.0))


# -------------------------------------------------------------- overview
def _daily():
    return pd.DataFrame({
        "service_type": ["hvfhv", "hvfhv", "yellow", "yellow"],
        "pickup_date": pd.to_datetime(
            ["2025-01-01", "2025-01-02", "2025-01-01", "2025-01-02"]
        ),
        "n_trips": [300, 500, 100, 100],
        "sum_distance_mi": [1500.0, 2500.0, 300.0, 380.0],
        "sum_duration_min": [6000.0, 10000.0, 1700.0, 1740.0],
        "n_fare": [300, 500, 80, 100],
        "sum_fare": [8000.0, 13600.0, 1600.0, 2000.0],
        "n_cbd_fee": [0.0, 200.0, 0.0, 70.0],
        "sum_cbd_fee": [0.0, 300.0, 0.0, 52.5],
        "holiday": ["New Year's Day", None, "New Year's Day", None],
    })


def test_service_summary_recomputes_means_from_sums():
    s = helpers.service_summary(_daily()).set_index("service_type")
    assert list(s.index) == ["yellow", "hvfhv"]
    assert s.loc["hvfhv", "n_trips"] == 800
    assert s.loc["hvfhv", "share_pct"] == pytest.approx(80.0)
    assert s.loc["hvfhv", "trips_per_day"] == 400
    assert s.loc["hvfhv", "avg_distance_mi"] == pytest.approx(5.0)
    assert s.loc["hvfhv", "avg_duration_min"] == pytest.approx(20.0)
    assert s.loc["hvfhv", "avg_fare_usd"] == pytest.approx(27.0)
    assert s.loc["yellow", "avg_fare_usd"] == pytest.approx(20.0)
    assert s.loc["hvfhv", "cbd_fee_usd"] == pytest.approx(300.0)
    assert s.loc["yellow", "cbd_charged_pct"] == pytest.approx(35.0)


def test_model_test_table_flags_winner_and_keeps_order():
    metrics = pd.DataFrame({
        "model": ["ridge", "ridge", "lightgbm", "lightgbm"],
        "label": ["Ridge", "Ridge", "LightGBM", "LightGBM"],
        "split": ["validation", "test", "validation", "test"],
        "MAE": [16.3, 19.4, 12.2, 13.8],
        "RMSE": [1.0] * 4, "MAPE": [1.0] * 4, "WAPE": [12.8, 14.6, 9.6, 10.4],
    })
    t = helpers.model_test_table(metrics, winner="lightgbm")
    assert t["model"].tolist() == ["ridge", "lightgbm"]
    assert t["MAE"].tolist() == [19.4, 13.8]
    assert t["selected"].tolist() == [False, True]


def test_isolation_forest_rates():
    profiles = pd.DataFrame({
        "service_type": ["hvfhv", "hvfhv", "yellow", "yellow"],
        "group": ["all sampled", "isolation_forest"] * 2,
        "n": [150_000, 1_500, 150_000, 1_428],
    })
    r = helpers.isolation_forest_rates(profiles).set_index("service_type")
    assert list(r.index) == ["yellow", "hvfhv"]
    assert r.loc["hvfhv", "rate_pct"] == pytest.approx(1.0)
    assert r.loc["yellow", "rate_pct"] == pytest.approx(0.952)


# ----------------------------------------------------------- time trends
def test_daily_series_rolls_before_filtering():
    days = pd.date_range("2025-01-01", periods=10, freq="D")
    daily = pd.DataFrame({
        "service_type": "green",
        "pickup_date": days,
        "n_trips": np.arange(1, 11) * 10,
        "holiday": [None] * 10,
    })
    s = helpers.daily_series(daily, "green")
    assert s["rolling_7d"].iloc[4] == pytest.approx(50.0)
    assert s["rolling_7d"].iloc[0] == pytest.approx(25.0)
    view = helpers.filter_dates(s, date(2025, 1, 3), date(2025, 1, 5))
    assert view["pickup_date"].dt.day.tolist() == [3, 4, 5]
    assert view["rolling_7d"].iloc[0] == pytest.approx(
        s["rolling_7d"].iloc[2]
    )


def test_daily_series_unknown_service_is_empty():
    daily = _daily().drop(columns=["n_fare"])
    assert helpers.daily_series(daily, "green").empty


def test_weekday_hour_grid_divides_by_weekday_count():
    hourly = pd.DataFrame({
        "service_type": ["yellow", "yellow", "green"],
        "pickup_month": [1, 2, 1],
        "pickup_weekday": [3, 3, 3],
        "pickup_hour": [18, 18, 18],
        "n_trips": [5200, 5200, 999],
    })
    grid = helpers.weekday_hour_grid(hourly, "yellow")
    assert grid.shape == (7, 24)
    wednesdays = int(config.days_per_weekday().loc[3])
    assert grid.loc[3, 18] == pytest.approx(10400 / wednesdays)
    assert grid.to_numpy().sum() == pytest.approx(10400 / wednesdays)


def test_cbd_speed_by_month_masks_small_cells_and_orders_segments():
    cbd = pd.DataFrame({
        "service_type": ["yellow"] * 3 + ["green"],
        "pickup_month": [2, 1, 1, 1],
        "cbd_segment": ["cbd_internal", "other", "cbd_internal",
                        "cbd_internal"],
        "n_trips": [5000.0, 5000.0, 400.0, 5000.0],
        "sum_distance_mi": [8000.0, 15000.0, 600.0, 1.0],
        "sum_duration_min": [60000.0, 60000.0, 4000.0, 1.0],
    })
    s = helpers.cbd_speed_by_month(cbd, "yellow", min_trips=1000)
    assert s["cbd_segment"].tolist() == ["cbd_internal", "other"]
    assert s["speed_mph"].tolist() == pytest.approx([8.0, 15.0])


# ------------------------------------------------------------ demand map
def _zones():
    return pd.DataFrame({
        "LocationID": [1, 79, 4, 265],
        "zone": ["Newark Airport", "East Village", "Alphabet City",
                 "Outside of NYC"],
        "borough": ["EWR", "Manhattan", "Manhattan", "N/A"],
        "service_zone": ["EWR", "Yellow Zone", "Yellow Zone", "N/A"],
        "is_cbd": [False, True, True, False],
        "has_geometry": [True, True, True, False],
    })


def test_zone_labels_only_mapped_zones_sorted_by_name():
    labels = helpers.zone_labels(_zones())
    assert list(labels) == [4, 79, 1]
    assert labels[79] == "East Village (Manhattan)"
    assert 265 not in labels


def test_zone_per_day_filters_and_divides_by_year():
    stats = pd.DataFrame({
        "direction": ["pickup", "dropoff", "pickup"],
        "service_type": ["hvfhv", "hvfhv", "green"],
        "LocationID": [79, 79, 79],
        "n_trips": [3650, 100, 7],
        "avg_distance_mi": [2.0, 3.0, 4.0],
        "avg_duration_min": [10.0, 11.0, 12.0],
        "avg_fare": [20.0, 21.0, 22.0],
    })
    d = helpers.zone_per_day(stats, "hvfhv", "pickup")
    assert len(d) == 1
    assert d["per_day"].iloc[0] == pytest.approx(3650 / 365)
    assert helpers.DAYS_IN_YEAR == 365


def test_hex_to_rgb():
    assert helpers.hex_to_rgb("#2a78d6") == [42, 120, 214]


def test_log_colors_spans_the_ramp_and_greys_out_zero():
    colors, vmin, vmax = helpers.log_colors(
        [0.0, 1.0, 10.0, 100.0, np.nan], floor_pct=0
    )
    assert (vmin, vmax) == (1.0, 100.0)
    assert colors[0] == helpers.hex_to_rgb(config.NO_DATA)
    assert colors[4] == helpers.hex_to_rgb(config.NO_DATA)
    assert colors[1] == helpers.hex_to_rgb(config.BLUE_RAMP[0])
    assert colors[3] == helpers.hex_to_rgb(config.BLUE_RAMP[-1])
    assert colors[2] == helpers.hex_to_rgb(config.BLUE_RAMP[3])


def test_log_colors_floor_percentile_clips_near_empty_zones():
    values = [0.04] + [10.0] * 30 + [1000.0]
    colors, vmin, vmax = helpers.log_colors(values, floor_pct=5)
    assert vmin == pytest.approx(10.0)
    assert vmax == 1000.0
    lightest = helpers.hex_to_rgb(config.BLUE_RAMP[0])
    assert colors[0] == lightest
    assert colors[1] == lightest
    assert colors[-1] == helpers.hex_to_rgb(config.BLUE_RAMP[-1])


def test_log_colors_all_zero():
    colors, vmin, vmax = helpers.log_colors([0, 0])
    assert np.isnan(vmin) and np.isnan(vmax)
    assert len(colors) == 2


def test_log_colors_single_value():
    colors, vmin, vmax = helpers.log_colors([5.0])
    assert vmin == vmax == 5.0
    assert colors[0] == helpers.hex_to_rgb(config.BLUE_RAMP[0])


def _geojson():
    def feat(i, zone):
        return {
            "type": "Feature",
            "properties": {"LocationID": np.int64(i), "zone": zone,
                           "borough": "Manhattan", "is_cbd": True},
            "geometry": {"type": "Polygon", "coordinates": []},
        }
    return {"type": "FeatureCollection",
            "features": [feat(79, "East Village"), feat(4, "Alphabet City")]}


def test_choropleth_geojson_uses_native_types():
    per_day = pd.DataFrame({"LocationID": [79], "per_day": [np.float32(12.5)]})
    fc, vmin, vmax = helpers.choropleth_geojson(
        _geojson(), per_day, "pickups"
    )
    p79, p4 = (f["properties"] for f in fc["features"])
    assert type(p79["LocationID"]) is int
    assert type(p79["value"]) is float
    assert all(type(c) is int for c in p79["fill"])
    assert len(p79["fill"]) == 4
    assert p79["label"] == "12.5 pickups per day"
    assert p4["label"] == "No pickups"
    assert p4["fill"][:3] == helpers.hex_to_rgb(config.NO_DATA)
    assert vmin == vmax == pytest.approx(12.5)


def test_legend_html():
    assert "log scale" in helpers.legend_html(0.5, 3000.0, "pickups")
    assert "No pickups" in helpers.legend_html(np.nan, np.nan, "pickups")


def test_zone_hourly_profile_fills_hours_and_divides_by_day_type():
    hourly = pd.DataFrame({
        "direction": ["pickup", "pickup", "dropoff"],
        "service_type": ["yellow"] * 3,
        "LocationID": [79, 79, 79],
        "day_type": ["weekday", "weekend/holiday", "weekday"],
        "pickup_hour": [8, 23, 8],
        "n_trips": [2500, 1150, 999],
    })
    days = config.days_per_day_type()
    p = helpers.zone_hourly_profile(hourly, 79, "yellow", "pickup")
    assert len(p) == 24
    assert p.loc[8, "weekday"] == pytest.approx(2500 / days["weekday"])
    assert p.loc[23, "weekend/holiday"] == pytest.approx(
        1150 / days["weekend/holiday"]
    )
    assert p.loc[0, "weekday"] == 0.0


def test_zone_hourly_profile_empty_zone_is_all_zero():
    hourly = pd.DataFrame({
        "direction": ["pickup"], "service_type": ["yellow"],
        "LocationID": [79], "day_type": ["weekday"],
        "pickup_hour": [8], "n_trips": [5],
    })
    p = helpers.zone_hourly_profile(hourly, 4, "yellow", "pickup")
    assert len(p) == 24
    assert p[["weekday", "weekend/holiday"]].to_numpy().sum() == 0


# ------------------------------------------------------ forecast explorer
def _forecast():
    hours = pd.date_range("2025-11-01 22:00", periods=5, freq="h")
    return pd.DataFrame({
        "zone_id": [79] * 5,
        "pickup_hour": hours,
        "actual": [10, 20, 0, 30, 999],
        "predicted": [12.0, 18.0, 1.0, 30.0, 0.0],
        "is_dst_transition": [False, False, False, False, True],
    })


def test_forecast_window_is_date_inclusive():
    fc = pd.concat([_forecast(), _forecast().assign(zone_id=4)])
    w = helpers.forecast_window(fc, 79, date(2025, 11, 1), date(2025, 11, 1))
    assert len(w) == 2
    assert (w["zone_id"] == 79).all()
    w2 = helpers.forecast_window(
        fc, 79, date(2025, 11, 1), date(2025, 11, 2)
    )
    assert len(w2) == 5


def test_selection_metrics_exclude_dst():
    m = helpers.selection_metrics(_forecast())
    assert m["n"] == 4
    assert m["actual"] == 60
    assert m["MAE"] == pytest.approx((2 + 2 + 1 + 0) / 4)
    assert m["WAPE"] == pytest.approx(100 * 5 / 60)


def test_selection_metrics_no_trips():
    fc = _forecast().assign(actual=0, predicted=0.0)
    m = helpers.selection_metrics(fc)
    assert m["MAE"] == 0
    assert np.isnan(m["WAPE"])
    empty = helpers.selection_metrics(_forecast().iloc[0:0])
    assert empty["n"] == 0 and np.isnan(empty["MAE"])


# -------------------------------------------------------- anomaly monitor
@pytest.mark.parametrize(
    "start, end, name",
    [
        ("2025-11-27 13:00", "2025-11-28 02:00", "Thanksgiving"),
        ("2025-11-26 22:00", "2025-11-27 01:00", "Thanksgiving"),
        ("2025-12-24 20:00", "2025-12-25 02:00", "Christmas Day"),
        ("2025-12-31 18:00", "2025-12-31 23:00", None),
    ],
)
def test_event_holiday_uses_start_or_end_date(start, end, name):
    assert helpers.event_holiday(start, end) == name


def _spikes():
    return pd.DataFrame({
        "zone_id": [79, 79, 79, 138],
        "pickup_hour": pd.to_datetime([
            "2025-11-27 13:00", "2025-11-27 14:00", "2025-11-27 15:00",
            "2025-12-01 22:00",
        ]),
        "actual": [100, 120, 90, 300],
        "predicted": [50.0, 60.0, 70.0, 100.0],
        "residual": [50.0, 60.0, 20.0, 200.0],
        "z": [5.0, 9.0, 4.0, 10.0],
        "event_id": [2, 2, 2, 1],
    })


def test_spike_events_aggregates_each_event():
    zones = _zones().assign(
        LocationID=[1, 79, 4, 138],
        zone=["Newark Airport", "East Village", "Alphabet City",
              "LaGuardia Airport"],
    )
    ev = helpers.spike_events(_spikes(), zones).set_index("event_id")
    assert list(ev.index) == [1, 2]
    e2 = ev.loc[2]
    assert e2["zone"] == "East Village"
    assert e2["hours"] == 3
    assert e2["actual"] == 310
    assert e2["excess_trips"] == pytest.approx(130.0)
    assert e2["peak_z"] == 9.0
    assert e2["peak_hour"] == pd.Timestamp("2025-11-27 14:00")
    assert e2["start"] == pd.Timestamp("2025-11-27 13:00")
    assert e2["end"] == pd.Timestamp("2025-11-27 15:00")
    assert e2["holiday"] == "Thanksgiving"
    assert pd.isna(ev.loc[1, "holiday"])


def test_filter_events_by_overlap():
    ev = helpers.spike_events(_spikes(), _zones())
    kept = helpers.filter_events(ev, date(2025, 11, 27), date(2025, 11, 27))
    assert kept["event_id"].tolist() == [2]
    assert helpers.filter_events(
        ev, date(2025, 12, 2), date(2025, 12, 3)
    ).empty


def test_spikes_per_day_fills_days_and_names_holidays():
    d = helpers.spikes_per_day(
        _spikes(), date(2025, 11, 26), date(2025, 12, 1)
    )
    assert len(d) == 6
    thanks = d[d["date"] == pd.Timestamp("2025-11-27")].iloc[0]
    assert thanks["flagged"] == 3
    assert thanks["excess_trips"] == pytest.approx(130.0)
    assert thanks["holiday"] == "Thanksgiving"
    assert d[d["date"] == pd.Timestamp("2025-11-26")]["flagged"].iloc[0] == 0


def _trips():
    return pd.DataFrame({
        "service_type": ["yellow", "yellow", "yellow", "green"],
        "method": ["both", "robust_z", "isolation_forest", "robust_z"],
        "if_flag": [True, False, True, False],
        "z_flag": [True, True, False, True],
        "z_feature": ["fare_per_mile", "fare_per_mile", "speed_mph",
                      "distance_mi"],
        "z_direction": ["high", "high", "low", "high"],
    })


def test_filter_trips_by_service_and_method():
    sel = helpers.filter_trips(_trips(), "yellow", ["both", "robust_z"])
    assert len(sel) == 2
    assert helpers.filter_trips(_trips(), "yellow", []).empty


def test_z_breakdown_counts_only_z_flags_in_all_cells():
    zb = helpers.z_breakdown(helpers.filter_trips(
        _trips(), "yellow", list(helpers.METHOD_LABEL)
    ))
    assert len(zb) == 8
    cell = zb[(zb["z_feature"] == "fare_per_mile")
              & (zb["z_direction"] == "high")]
    assert cell["n"].iloc[0] == 2
    assert cell["feature"].iloc[0] == "Fare per mile"
    assert zb["n"].sum() == 2


def test_profile_table_orders_and_labels_groups():
    profiles = pd.DataFrame({
        "service_type": ["hvfhv"] * 4 + ["yellow"],
        "group": ["both", "robust_z", "all sampled", "isolation_forest",
                  "all sampled"],
        "n": [672, 1560, 150000, 1500, 150000],
    })
    t = helpers.profile_table(profiles, "hvfhv")
    assert t["group"].tolist() == [
        "all sampled", "isolation_forest", "robust_z", "both"
    ]
    assert t["group_label"].iloc[1] == "Isolation Forest (all its flags)"


# ------------------------------------------------- committed real inputs
needs_real = pytest.mark.skipif(
    not (REPO_ROOT / "data/aggregates/_manifest.json").exists(),
    reason="committed data/aggregates not present",
)


@needs_real
def test_service_summary_matches_week3_findings():
    s = helpers.service_summary(data.load_volume_daily())
    s = s.set_index("service_type")
    manifest = data.load_manifest("aggregates_manifest")
    assert int(s["n_trips"].sum()) == manifest["source_trips"]
    assert s.loc["hvfhv", "avg_distance_mi"] == pytest.approx(5.02, abs=0.01)
    assert s.loc["hvfhv", "avg_fare_usd"] == pytest.approx(26.91, abs=0.01)
    assert s.loc["yellow", "avg_fare_usd"] == pytest.approx(20.17, abs=0.01)
    assert s.loc["hvfhv", "cbd_fee_usd"] == pytest.approx(124_140_998, abs=1)


@needs_real
def test_isolation_forest_rates_are_one_percent():
    r = helpers.isolation_forest_rates(data.load_trip_anomaly_profiles())
    assert r["rate_pct"].round(2).tolist() == [0.95, 1.0, 1.0]


@needs_real
def test_forecast_export_reproduces_manifest_metrics():
    fc = data.load_forecast_test()
    m = helpers.selection_metrics(fc)
    tm = data.load_manifest("forecast_manifest")["test_metrics"]
    assert m["n"] == tm["n"]
    assert m["MAE"] == pytest.approx(tm["MAE"], abs=0.01)
    assert m["WAPE"] == pytest.approx(tm["WAPE"], abs=0.01)


@needs_real
def test_spike_events_match_week5_events_table():
    path = REPO_ROOT / "reports/tables/demand_spike_events.csv"
    if not path.exists():
        pytest.skip("demand_spike_events.csv not present")
    ref = pd.read_csv(path).set_index("event_id").sort_index()
    ev = helpers.spike_events(data.load_demand_spikes(), data.load_zones())
    ev = ev.set_index("event_id").sort_index()
    assert len(ev) == len(ref) == 6250
    assert (ev["zone_id"] == ref["zone_id"]).all()
    for col in ("start", "end", "peak_hour"):
        assert (ev[col] == pd.to_datetime(ref[col])).all(), col
    assert (ev["hours"] == ref["hours"]).all()
    assert (ev["actual"] == ref["actual"]).all()
    np.testing.assert_allclose(ev["predicted"], ref["predicted"], atol=0.05)
    np.testing.assert_allclose(
        ev["excess_trips"], ref["excess_trips"], atol=0.05
    )
    np.testing.assert_allclose(ev["peak_z"], ref["peak_z"], atol=0.001)
    assert (ev["holiday"].fillna("") == ref["holiday"].fillna("")).all()
    assert (ev["zone"] == ref["zone"]).all()
