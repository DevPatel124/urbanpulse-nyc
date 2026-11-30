# DuckDB query and app load profile (Week 7)

Generated 2026-11-30T00:55:40+00:00 by `python -m src.profiling.profile_queries` on macOS-27.0.1, 10 CPU cores; DuckDB 2.0.0, 10 threads, memory limit 3.7 GiB. Catalog: `data/urbanpulse.duckdb` opened read-only (291,315,256 validated trips).

## Pipeline queries (DuckDB JSON profiling)

| Query | Builder | Wall (s) | DuckDB (s) | CPU (s) | Rows scanned | Row groups | Read (MB) | Peak memory (MB) | Spill (MB) | Rows out | Top operators (share of operator time) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| trips count | `count(*) as in build_aggregates.run` | 0.02 | 0.02 | 0.14 | 291,315,256 | 2,390 / 2,390 | 8.2 | 4.6 | 0.0 | 1 | TABLE_SCAN (READ_PARQUET) 86%; PROJECTION 10%; UNGROUPED_AGGREGATE 4% |
| trips by service | `build_panel.SOURCE_TOTALS_SQL` | 0.32 | 0.32 | 3.12 | 291,315,256 | 2,390 / 2,390 | 8.3 | 7.3 | 0.0 | 3 | HASH_GROUP_BY 74%; PROJECTION 20%; TABLE_SCAN (READ_PARQUET) 5% |
| aggregate correlations | `build_aggregates.q_correlations` | 22.40 | 22.39 | 222.68 | 291,315,256 | 2,390 / 2,390 | 3,947.2 | 125.5 | 0.0 | 198 | HASH_GROUP_BY 95%; TABLE_SCAN (READ_PARQUET) 4%; HASH_JOIN 1% |
| aggregate quantiles | `build_aggregates.q_quantiles` | 11.70 | 11.70 | 116.05 | 291,315,256 | 2,390 / 2,390 | 3,960.6 | 131.5 | 0.0 | 18 | HASH_GROUP_BY 90%; TABLE_SCAN (READ_PARQUET) 6%; PROJECTION 2% |
| aggregate histograms | `build_aggregates.q_histograms` | 7.86 | 7.86 | 76.74 | 291,315,256 | 2,390 / 2,390 | 3,055.7 | 135.1 | 0.0 | 1,362 | HASH_GROUP_BY 38%; UNNEST 29%; PROJECTION 18% |
| panel counts | `build_panel.COUNTS_SQL` | 0.98 | 0.98 | 9.62 | 291,315,256 | 2,390 / 2,390 | 614.9 | 366.6 | 0.0 | 2,218,119 | HASH_GROUP_BY 63%; TABLE_SCAN (READ_PARQUET) 25%; PROJECTION 12% |
| hash sample | `anomalies.sample_sql` | 1.75 | 1.75 | 16.74 | 291,315,256 | 2,390 / 2,390 | 3,132.5 | 276.5 | 0.0 | 450,000 | TABLE_SCAN (READ_PARQUET) 51%; PROJECTION 21%; FILTER 18% |

Each query is the real builder's SQL, run once as CREATE TEMP TABLE ... AS on the read-only catalog, so results stay in DuckDB: times exclude writing Parquet (build_aggregates adds COPY ... TO) and copying rows into Python. Wall = Python perf_counter around the statement; DuckDB and CPU = the profile's query total_time and cpu_time (CPU sums all threads). Aggregates profiled: the longest recorded builds in data/aggregates/_manifest.json. The spill directory and profile file were in a system temp folder, removed afterwards.

## App data loading (app/data.py, @st.cache_data)

| Source | File | Size (KB) | Cold (ms) | Warm (ms) |
|---|---|---:|---:|---:|
| zones | `data/aggregates/zones.parquet` | 19.5 | 48.3 | 0.095 |
| taxi_zones | `data/aggregates/taxi_zones.geojson` | 443.9 | 4.1 | 1.588 |
| volume_daily | `data/aggregates/volume_daily.parquet` | 164.7 | 3.9 | 0.098 |
| volume_hourly | `data/aggregates/volume_hourly.parquet` | 746.8 | 1.1 | 0.077 |
| zone_stats | `data/aggregates/zone_stats.parquet` | 229.3 | 1.4 | 0.084 |
| zone_hourly | `data/aggregates/zone_hourly.parquet` | 2,246.6 | 5.3 | 0.556 |
| cbd_monthly | `data/aggregates/cbd_monthly.parquet` | 36.8 | 1.0 | 0.075 |
| forecast_test | `data/aggregates/forecast_test.parquet` | 1,633.6 | 22.8 | 0.461 |
| demand_spikes | `data/aggregates/demand_spikes.parquet` | 132.6 | 2.5 | 0.075 |
| anomalous_trips | `data/aggregates/anomalous_trips.parquet` | 605.9 | 3.4 | 0.321 |
| aggregates_manifest | `data/aggregates/_manifest.json` | 4.8 | 0.4 | 0.046 |
| forecast_manifest | `data/aggregates/forecast_test_manifest.json` | 1.7 | 0.3 | 0.042 |
| spikes_manifest | `data/aggregates/demand_spikes_manifest.json` | 1.4 | 0.3 | 0.043 |
| trips_manifest | `data/aggregates/anomalous_trips_manifest.json` | 2.1 | 0.4 | 0.043 |
| model_metrics | `reports/tables/model_metrics.csv` | 1.4 | 1.0 | 0.087 |
| trip_anomaly_profiles | `reports/tables/trip_anomaly_profiles.csv` | 0.7 | 0.6 | 0.078 |
| data_quality | `reports/data_quality_report.json` | 46.5 | 2.3 | 0.074 |
| all sources (check_all) |  | 6,318.3 | 40.5 | 3.720 |

Cold = first call in the process after st.cache_data.clear(): it reads and checks the file and includes first-use costs (disk read, library warm-up). Warm = median of 5 cached calls. The check_all row clears the cache again and loads all sources once more, with the files already in the OS file cache, which is closer to a Streamlit server restart. Measured outside a Streamlit server, over the committed inputs.
