"""Tests for src/models/anomalies.py.

Demand spikes use small hand-built prediction frames (known residuals,
a zero-demand zone, the DST hour). Trip anomalies use a synthetic DuckDB
catalog whose ``trips`` view has the canonical 17-column schema, with
injected anomalies (very fast, very expensive per mile, very slow trips)
and Yellow Flex Fare offset rows (fare NULL). The end-to-end run reuses
make_store / make_zones and writes the winner's predictions with
metrics.save_predictions.
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.models import anomalies as an
from src.models import metrics as mt
from src.models import train_demand as td
from tests.test_baselines import make_store
from tests.test_build_features import make_zones

CANONICAL = [
    ("service_type", "VARCHAR"), ("provider_id", "VARCHAR"),
    ("pickup_datetime", "TIMESTAMP"), ("dropoff_datetime", "TIMESTAMP"),
    ("pickup_zone_id", "INTEGER"), ("dropoff_zone_id", "INTEGER"),
    ("passenger_count", "INTEGER"), ("payment_type", "INTEGER"),
    ("trip_distance", "DOUBLE"), ("trip_duration_minutes", "DOUBLE"),
    ("fare_amount", "DOUBLE"), ("tip_amount", "DOUBLE"),
    ("tolls_amount", "DOUBLE"), ("congestion_surcharge", "DOUBLE"),
    ("cbd_congestion_fee", "DOUBLE"), ("airport_fee", "DOUBLE"),
    ("total_amount", "DOUBLE"),
]
N_ANOM = 12
AGG_MANIFEST_TEXT = '{"owner": "build_aggregates"}\n'


# ------------------------------------------------------------ trip data
def service_trips(service, n, rng):
    start = pd.Timestamp("2025-01-01")
    pickup = start + pd.to_timedelta(
        rng.integers(0, 365 * 24 * 3600, n), unit="s"
    )
    duration = np.exp(rng.normal(np.log(15), 0.45, n))
    speed = np.exp(rng.normal(np.log(12), 0.3, n))
    distance = np.round(speed * duration / 60, 2)
    fare = np.round(3 + 2.6 * distance + rng.normal(0, 1, n).clip(-2), 2)
    df = pd.DataFrame({
        "service_type": service,
        "provider_id": rng.choice(["1", "2"], n),
        "pickup_datetime": pickup,
        "dropoff_datetime": pickup + pd.to_timedelta(duration, unit="m"),
        "pickup_zone_id": rng.integers(1, 264, n),
        "dropoff_zone_id": rng.integers(1, 264, n),
        "payment_type": 1,
        "trip_distance": distance,
        "trip_duration_minutes": duration,
        "fare_amount": fare,
    })
    k = N_ANOM // 3
    anomalies = pd.DataFrame({
        "trip_duration_minutes": [20.0] * k + [10.0] * k + [300.0] * k,
        "trip_distance": [30.0] * k + [1.0] * k + [0.5] * k,
        "fare_amount": [80.0] * k + [250.0] * k + [15.0] * k,
    })
    rows = df.iloc[:N_ANOM].copy()
    rows["provider_id"] = "ANOM"
    for col in anomalies:
        rows[col] = anomalies[col].to_numpy()
    rows["dropoff_datetime"] = rows["pickup_datetime"] + pd.to_timedelta(
        rows["trip_duration_minutes"], unit="m"
    )
    df = pd.concat([rows, df.iloc[N_ANOM:]], ignore_index=True)
    if service == "yellow":
        flex = df.index[(df.index >= N_ANOM) & (df.index % 10 == 0)]
        df.loc[flex, "payment_type"] = 0
        df.loc[flex, "fare_amount"] = np.nan
        df.loc[N_ANOM, "trip_distance"] = 0.0
        df.loc[N_ANOM, "fare_amount"] = 12.0
        df.loc[N_ANOM, "payment_type"] = 1
    return df


def make_trips_db(root, n=3_000, seed=1, shuffle=None):
    """DuckDB catalog with a trips view over per-service Parquet files."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    full = pd.concat(
        [service_trips(s, n, rng) for s in an.SERVICES], ignore_index=True
    )
    if shuffle is not None:
        full = full.sample(frac=1.0, random_state=shuffle)
    for col, _ in CANONICAL:
        if col not in full:
            full[col] = np.nan
    cols = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in CANONICAL)
    con = duckdb.connect()
    con.register("full_df", full)
    paths = []
    for s in an.SERVICES:
        path = root / f"{s}.parquet"
        con.sql(
            f"COPY (SELECT {cols} FROM full_df WHERE service_type = '{s}') "
            f"TO '{path.as_posix()}' (FORMAT parquet)"
        )
        paths.append(f"'{path.as_posix()}'")
    con.close()
    db = root / "catalog.duckdb"
    with duckdb.connect(str(db)) as con:
        con.sql(
            "CREATE VIEW trips AS SELECT *, 2025 AS year, 1 AS month "
            f"FROM read_parquet([{', '.join(paths)}])"
        )
    return db


def sample_from(db, size):
    with duckdb.connect(str(db), read_only=True) as con:
        return an.sample_trips(con, size)


@pytest.fixture(scope="module")
def trips_db(tmp_path_factory):
    return make_trips_db(tmp_path_factory.mktemp("trips"))


@pytest.fixture(scope="module")
def scored_all(trips_db):
    sample, _ = sample_from(trips_db, 10_000)
    return an.detect_trip_anomalies(sample)


# ------------------------------------------------------ demand spike data
def pred_frame(hours, zones, actual, predicted, dst=()):
    idx = pd.MultiIndex.from_product([hours, zones],
                                     names=["pickup_hour", "zone_id"])
    df = idx.to_frame(index=False)[["zone_id", "pickup_hour"]]
    df[mt.TARGET] = np.asarray(actual, dtype=np.int64)
    df[mt.DST_FLAG] = df["pickup_hour"].isin(list(dst))
    df[mt.PREDICTION] = np.asarray(predicted, dtype=np.float64)
    return df


@pytest.fixture(scope="module")
def spike_frames():
    rng = np.random.default_rng(3)
    zones = [1, 2, 3]
    vh = pd.date_range("2025-09-01", periods=400, freq="h")
    base = np.tile([20.0, 0.0, 50.0], len(vh))
    noise = np.round(rng.normal(0, 2, base.size)) * (base > 0)
    val = pred_frame(vh, zones, base + noise, base)
    th = pd.date_range("2025-11-01", "2025-11-30 23:00", freq="h")
    tbase = np.tile([20.0, 0.0, 50.0], len(th))
    tnoise = np.round(rng.normal(0, 2, tbase.size)) * (tbase > 0)
    test = pred_frame(th, zones, tbase + tnoise, tbase,
                      dst=[pd.Timestamp("2025-11-02 01:00")])
    test[mt.TARGET] = test[mt.TARGET].clip(lower=0)
    key = test.set_index(["pickup_hour", "zone_id"]).index

    def put(ts, zone, value):
        test.loc[key == (pd.Timestamp(ts), zone), mt.TARGET] = value

    put("2025-11-27 18:00", 1, 70)
    put("2025-11-27 19:00", 1, 65)
    put("2025-11-27 23:00", 1, 60)
    put("2025-11-10 08:00", 3, 0)
    put("2025-11-12 09:00", 2, 3)
    put("2025-11-13 09:00", 2, 6)
    put("2025-11-02 01:00", 3, 500)
    return val, test


# ------------------------------------------------------- spike detection
def test_zone_scale_uses_validation_with_floor(spike_frames):
    val, _ = spike_frames
    scale = an.zone_scale(val).set_index("zone_id")
    assert scale.loc[2, "mad"] == 0 and scale.loc[2, "floored"]
    assert scale.loc[2, "mad_used"] == an.MAD_FLOOR
    assert not scale.loc[1, "floored"]
    resid = val.loc[val["zone_id"] == 1, mt.TARGET] - 20
    assert scale.loc[1, "median"] == resid.median()


def test_spikes_one_sided_with_floor_and_dst(spike_frames):
    val, test = spike_frames
    scored = an.score_spikes(test, an.zone_scale(val))
    assert len(scored) == len(test) - 3
    assert not (scored["pickup_hour"] == "2025-11-02 01:00").any()
    flags = scored.set_index(["pickup_hour", "zone_id"])["flag"]
    assert flags[(pd.Timestamp("2025-11-27 18:00"), 1)]
    assert not flags[(pd.Timestamp("2025-11-10 08:00"), 3)]
    assert not flags[(pd.Timestamp("2025-11-12 09:00"), 2)]
    assert flags[(pd.Timestamp("2025-11-13 09:00"), 2)]
    z = scored.set_index(["pickup_hour", "zone_id"])["z"]
    assert z[(pd.Timestamp("2025-11-13 09:00"), 2)] == pytest.approx(
        an.Z_CONST * 6 / an.MAD_FLOOR
    )
    assert (scored.loc[scored["flag"], "residual"] > 0).all()
    assert (scored.loc[scored["flag"], "z"] >= an.Z_THRESHOLD).all()


def test_events_group_consecutive_hours(spike_frames):
    val, test = spike_frames
    scored = an.score_spikes(test, an.zone_scale(val))
    flagged, events = an.spike_events(scored)
    zone1 = events[(events["zone_id"] == 1)
                   & (events["start"].dt.normalize() == "2025-11-27")
                   & (events["excess_trips"] >= 20)]
    assert sorted(zone1["hours"].tolist()) == [1, 2]
    two = zone1[zone1["hours"] == 2].iloc[0]
    assert two["start"] == pd.Timestamp("2025-11-27 18:00")
    assert two["end"] == pd.Timestamp("2025-11-27 19:00")
    assert two["holiday"] == "Thanksgiving"
    assert two["excess_trips"] == pytest.approx(50 + 45)
    assert events["event_id"].tolist() == list(range(1, len(events) + 1))
    assert events["excess_trips"].is_monotonic_decreasing
    assert flagged["event_id"].notna().all()
    assert len(flagged) == int(scored["flag"].sum())


def test_spike_days_mark_holidays(spike_frames):
    val, test = spike_frames
    days = an.spike_days(an.score_spikes(test, an.zone_scale(val)))
    row = days[days["day"] == pd.Timestamp("2025-11-27")].iloc[0]
    assert row["holiday"] == "Thanksgiving"
    assert row["flagged"] >= 3
    assert days.iloc[0]["flagged"] == days["flagged"].max()


def test_no_spikes_gives_empty_events(spike_frames):
    val, _ = spike_frames
    quiet = val.copy()
    quiet["pickup_hour"] = quiet["pickup_hour"] + pd.Timedelta(days=61)
    flagged, events = an.spike_events(
        an.score_spikes(quiet, an.zone_scale(val)).assign(flag=False)
    )
    assert flagged.empty and events.empty
    assert "event_id" in events.columns


# --------------------------------------------------------------- sampling
def test_sample_has_exact_size_and_no_seeded_sampling(trips_db):
    sample, meta = sample_from(trips_db, 1_500)
    assert sample["service_type"].value_counts().to_dict() == {
        s: 1_500 for s in an.SERVICES
    }
    assert meta["counts"] == {s: 3_000 for s in an.SERVICES}
    sql = an.sample_sql(meta["buckets"], 1_500).lower()
    for banned in ("sample", "random(", "setseed"):
        assert banned not in sql.replace("sample_size", "")
    assert sql.count("from trips") == 1


def test_sample_deterministic_and_order_independent(trips_db, tmp_path):
    a, _ = sample_from(trips_db, 1_500)
    b, _ = sample_from(trips_db, 1_500)
    pd.testing.assert_frame_equal(a, b)
    shuffled = make_trips_db(tmp_path / "s", shuffle=11)
    c, _ = sample_from(shuffled, 1_500)
    assert sorted(a["trip_hash"]) == sorted(c["trip_hash"])
    for s in an.SERVICES:
        h = a.loc[a["service_type"] == s, "trip_hash"]
        assert h.is_monotonic_increasing


def test_sample_is_prefilter_then_smallest_hashes(trips_db):
    small, meta = sample_from(trips_db, 500)
    full, _ = sample_from(trips_db, 10_000)
    assert len(full) == 3 * 3_000
    for s in an.SERVICES:
        h = full.loc[full["service_type"] == s, "trip_hash"]
        kept = h[h % an.HASH_BUCKETS < meta["buckets"][s]]
        assert len(kept) > 500
        got = small.loc[small["service_type"] == s, "trip_hash"]
        assert got.tolist() == kept.sort_values().head(500).tolist()


def test_prefilter_buckets():
    buckets = an.prefilter_buckets(
        {"yellow": 47_202_457, "green": 576_168, "hvfhv": 243_536_631},
        150_000,
    )
    for service, n in (("green", 576_168), ("yellow", 47_202_457)):
        assert buckets[service] == int(np.ceil(
            an.HASH_BUCKETS * an.PREFILTER_MARGIN * 150_000 / n
        ))
    assert 0 < buckets["hvfhv"] < buckets["yellow"] < buckets["green"]
    small = an.prefilter_buckets({s: 100 for s in an.SERVICES}, 150_000)
    assert set(small.values()) == {an.HASH_BUCKETS}


def test_features_and_fare_floor(scored_all):
    y = scored_all[scored_all["service_type"] == "yellow"]
    np.testing.assert_allclose(
        y["speed_mph"], y["distance_mi"] / (y["duration_min"] / 60)
    )
    zero = y[(y["distance_mi"] == 0) & y["fare_usd"].notna()]
    assert len(zero) == 1
    assert zero["fare_per_mile"].item() == pytest.approx(
        zero["fare_usd"].item() / an.MIN_DISTANCE
    )


# --------------------------------------------------------- trip scoring
def test_flex_fare_rows_get_z_only(scored_all):
    flex = scored_all[scored_all["fare_usd"].isna()]
    assert len(flex) > 0
    assert set(flex["service_type"]) == {"yellow"}
    assert not flex["if_eligible"].any()
    assert flex["if_score"].isna().all() and not flex["if_flag"].any()
    assert np.isfinite(flex["z_max"]).all()
    assert flex["z_fare_per_mile"].isna().all()


def test_isolation_forest_rate_near_contamination(scored_all):
    for s in an.SERVICES:
        d = scored_all[(scored_all["service_type"] == s)
                       & scored_all["if_eligible"]]
        rate = d["if_flag"].mean()
        assert 0.005 <= rate <= 0.015


def test_injected_anomalies_flagged(trips_db, scored_all):
    with duckdb.connect(str(trips_db), read_only=True) as con:
        anom = con.sql(
            "SELECT service_type, hash(" + an.TRIP_KEY + ") AS trip_hash "
            "FROM trips WHERE provider_id = 'ANOM'"
        ).df()
    hit = scored_all.merge(anom, on=["service_type", "trip_hash"])
    assert len(hit) == 3 * N_ANOM
    assert hit["z_flag"].all()
    assert hit["if_flag"].mean() >= 0.75
    fast = hit[hit["distance_mi"] == 30]
    assert set(fast["z_feature"]) <= {"speed_mph", "distance_mi"}
    assert (fast["z_direction"] == "high").all()
    pricey = hit[hit["fare_usd"] == 250]
    assert set(pricey["z_feature"]) == {"fare_per_mile"}


def test_scoring_is_deterministic(trips_db):
    sample, _ = sample_from(trips_db, 1_500)
    a = an.detect_trip_anomalies(sample)
    b = an.detect_trip_anomalies(sample)
    pd.testing.assert_frame_equal(a, b)


def test_summary_and_profiles(scored_all):
    summary = an.trip_summary(scored_all).set_index("service_type")
    for s in an.SERVICES:
        d = scored_all[scored_all["service_type"] == s]
        row = summary.loc[s]
        assert row["sampled"] == len(d)
        assert row["both"] == (d["if_flag"] & d["z_flag"]).sum()
        assert row["either"] == (d["if_flag"] | d["z_flag"]).sum()
        assert row["jaccard"] == pytest.approx(row["both"] / row["either"])
        triggers = sum(
            row[f"z_{f}_{d_}"] for f in an.TRIP_FEATURES
            for d_ in ("high", "low")
        )
        assert triggers == row["z_flagged"]
    assert summary.loc["yellow", "no_fare"] > 0
    profiles = an.trip_profiles(scored_all)
    assert len(profiles) == 3 * 4
    assert set(profiles["group"]) == {
        "all sampled", "isolation_forest", "robust_z", "both",
    }


# ------------------------------------------------------------ end to end
def build_inputs(root):
    store = make_store(root / "store")
    d = {k: root / k for k in ("predictions", "models", "tables", "agg")}
    for split in ("validation", "test"):
        frame = mt.load_split(split, features_dir=store)
        pred = frame["lag_24h"].to_numpy(np.float64)
        mt.save_predictions(frame, pred, "lightgbm", split,
                            d["predictions"])
    d["models"].mkdir()
    (d["models"] / td.MODELS_MANIFEST).write_text(json.dumps({
        "models": {}, "demand_winner": {"model": "lightgbm",
                                        "complete": True},
    }))
    d["agg"].mkdir()
    make_zones(d["agg"] / an.ZONES_FILE)
    (d["agg"] / an.AGG_MANIFEST).write_text(AGG_MANIFEST_TEXT)
    d["db"] = make_trips_db(root / "trips")
    return d


def run_inputs(d, **kwargs):
    return an.run(d["db"], d["predictions"], d["models"], d["tables"],
                  d["agg"], sample_size=kwargs.pop("sample_size", 1_500),
                  **kwargs)


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    d = build_inputs(tmp_path_factory.mktemp("e2e"))
    return d, run_inputs(d)


def test_spike_export(e2e):
    d, result = e2e
    path = d["agg"] / f"{an.SPIKES_NAME}.parquet"
    con = duckdb.connect()
    schema = {r[0]: r[1] for r in con.sql(
        f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')"
    ).fetchall()}
    rows = con.sql(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    con.close()
    assert schema == {
        "zone_id": "SMALLINT", "pickup_hour": "TIMESTAMP",
        "actual": "INTEGER", "predicted": "FLOAT", "residual": "FLOAT",
        "z": "FLOAT", "event_id": "INTEGER",
    }
    scored = result["spikes"]["scored"]
    assert len(rows) == int(scored["flag"].sum()) > 0
    assert (rows["z"] >= an.Z_THRESHOLD - 1e-3).all()
    assert (rows["actual"] > rows["predicted"]).all()
    manifest = json.loads(
        (d["agg"] / f"{an.SPIKES_NAME}_manifest.json").read_text()
    )
    assert manifest["rows"] == len(rows)
    assert manifest["forecast_model"] == "lightgbm"
    assert manifest["scored_zone_hours"] == 1_464 * 4 - 4
    assert manifest["sha256"] == an.sha256(path)


def test_trip_export(e2e):
    d, result = e2e
    path = d["agg"] / f"{an.TRIPS_NAME}.parquet"
    con = duckdb.connect()
    rows = con.sql(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    con.close()
    trips = result["trips"]
    assert len(rows) == int((trips["if_flag"] | trips["z_flag"]).sum())
    assert set(rows["method"]) <= {"both", "isolation_forest", "robust_z"}
    assert "trip_hash" not in rows.columns
    manifest = json.loads(
        (d["agg"] / f"{an.TRIPS_NAME}_manifest.json").read_text()
    )
    assert manifest["sample"]["size_per_service"] == 1_500
    assert manifest["rows"] == len(rows)
    assert sum(manifest["rows_by_method"].values()) == len(rows)
    assert (d["agg"] / an.AGG_MANIFEST).read_text() == AGG_MANIFEST_TEXT
    assert not list(d["agg"].glob("*.tmp"))


def test_report_files(e2e):
    d, _ = e2e
    md = (d["tables"] / an.REPORT_MD).read_text()
    for heading in ("## Demand spikes", "## Anomalous trips",
                    "Top 15 events", "Typical profiles"):
        assert heading in md
    assert md.endswith("\n") and not md.endswith("\n\n")
    events = pd.read_csv(d["tables"] / an.EVENTS_CSV)
    assert {"zone", "borough", "excess_trips", "holiday"} <= set(
        events.columns
    )
    summary = pd.read_csv(d["tables"] / an.TRIP_SUMMARY_CSV)
    assert summary["service_type"].tolist() == list(an.SERVICES)
    assert len(pd.read_csv(d["tables"] / an.TRIP_PROFILES_CSV)) == 12


def test_scale_never_sees_test(tmp_path):
    """Changing test predictions leaves the validation scale alone."""
    d = build_inputs(tmp_path)
    before = an.detect_spikes(d["predictions"], "lightgbm")
    frame = mt.load_split("test", features_dir=tmp_path / "store")
    mt.save_predictions(frame, np.zeros(len(frame)), "lightgbm", "test",
                        d["predictions"])
    after = an.detect_spikes(d["predictions"], "lightgbm")
    pd.testing.assert_frame_equal(before["scale"], after["scale"])
    assert after["scored"]["flag"].sum() > before["scored"]["flag"].sum()


def test_budget_and_guards(e2e, tmp_path, monkeypatch):
    d, _ = e2e
    monkeypatch.setattr(an, "SIZE_BUDGET_MB", 0.0001)
    with pytest.raises(an.AnomalyError, match="budget"):
        run_inputs(d)
    assert not list(d["agg"].glob("*.tmp"))
    monkeypatch.undo()
    bad = dict(d, models=tmp_path / "none")
    with pytest.raises(an.AnomalyError, match="train_demand"):
        run_inputs(bad)
    manifest = {"demand_winner": {"model": "lightgbm", "complete": False}}
    (tmp_path / td.MODELS_MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(an.AnomalyError, match="incomplete"):
        run_inputs(dict(d, models=tmp_path))
    with pytest.raises(an.AnomalyError, match="not found"):
        run_inputs(dict(d, db=tmp_path / "missing.duckdb"))


def test_main(e2e, capsys):
    d, _ = e2e
    args = [
        "--db-path", str(d["db"]), "--predictions-dir", str(d["predictions"]),
        "--models-dir", str(d["models"]), "--tables-dir", str(d["tables"]),
        "--agg-dir", str(d["agg"]), "--sample-size", "1500",
    ]
    assert an.main(args) == 0
    out = capsys.readouterr().out
    assert "Demand spikes (lightgbm residuals)" in out
    assert "Trip anomalies" in out
    assert an.main(args[:-2] + ["--sample-size", "1500",
                                "--models-dir", "/nonexistent"]) == 1
    assert "[FAIL]" in capsys.readouterr().err
