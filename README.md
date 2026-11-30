# UrbanPulse NYC

Interactive analytics for one year of New York City taxi and ride-hail
trips: 291.3 million validated 2025 trip records (Yellow taxi, Green taxi
and high-volume for-hire vehicles such as Uber and Lyft), processed out of
core with DuckDB, modelled with LightGBM, and explored in a five-page
Streamlit app.

**Live app:** https://urbanpulse-nyc.streamlit.app/ (public, no login; if
it has been idle for a while, the first visit wakes it in about a minute)

![Overview KPIs page of the live app](docs/screenshots/01_overview_kpis.png)

AAI 627 (Big Data Analytics) semester project by Dev D Patel.

## What it does

- **Pipeline (local, out of core).** Downloads the 2025 NYC TLC trip files
  (~6.5 GB of Parquet), harmonizes the three services into one schema,
  applies 13 data-quality rules (292,903,661 raw records in, 291,315,256
  kept, 99.46%), and builds 14 compact aggregate tables with DuckDB.
  Raw trips never enter pandas: it only sees aggregates and the
  2.3M-row zone-hour feature store.
- **Models.** 1-hour-ahead pickup forecasts for 263 taxi zones (LightGBM,
  XGBoost, Ridge and naive baselines). On the Nov-Dec 2025 test period
  the selected LightGBM model has a WAPE of 10.41% (Ridge 14.60%) and a
  28.7% lower MAE than Ridge. Demand-spike and anomalous-trip detection
  build on it.
- **App.** Five pages (Overview KPIs, Demand Map, Time Trends, Forecast
  Explorer, Anomaly Monitor) read only the committed
  `data/aggregates/` folder (12.95 MB) plus three small report files. There
  is no database and no live model inference in the app.

## Architecture

```mermaid
flowchart LR
    subgraph local["Local pipeline (macOS, DuckDB, out of core)"]
        raw["NYC TLC trip records 2025<br/>Parquet, ~6.5 GB"]
        clean["ingest, clean, validate<br/>13 rules + data-quality report"]
        catalog[("DuckDB catalog<br/>trips view, 291.3M rows")]
        agg["zones + build_aggregates<br/>14 tables"]
        model["panel, features, baselines,<br/>LightGBM / XGBoost, evaluate,<br/>anomalies"]
        raw --> clean --> catalog
        catalog --> agg
        catalog --> model
    end
    subgraph repo["GitHub repository (committed)"]
        inputs["data/aggregates + reports<br/>12.95 MB app inputs"]
    end
    subgraph cloud["Streamlit Community Cloud"]
        loader["app/data.py<br/>cached loaders, schema checks"]
        pages["Streamlit app<br/>5 pages"]
        loader --> pages
    end
    agg --> inputs
    model --> inputs
    inputs --> loader
```

## Quick start: run the app locally

Needs Python 3.13 and only the slim app requirements. The committed
aggregates are already in the repository, so no data download is needed.

```bash
git clone https://github.com/DevPatel124/urbanpulse-nyc.git
cd urbanpulse-nyc
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

Then open http://localhost:8501. On Windows, activate the environment
with `.venv\Scripts\activate`.

## Full rebuild from the raw TLC data

Rebuilding everything needs the full requirements and about 6.5 GB for
the raw download, plus space for the processed Parquet layers. LightGBM
and XGBoost need OpenMP on macOS:

```bash
brew install libomp
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.test_setup
```

Run every step from the repository root (the DuckDB catalog views use
repository-relative paths). Each step checks the outputs of the one
before it (manifests, checksums, row reconciliation) and refuses to run
on stale inputs. Times are those recorded on the development MacBook Air
(10 CPU cores).

| # | Step | Command | Time |
|---:|---|---|---:|
| 1 | Download and verify the 38 TLC files | `python -m src.ingestion.ingest` | ~8 min (connection-dependent) |
| 2 | Harmonize to one schema | `python -m src.processing.clean` | 27 s |
| 3 | Validate (13 rules) and data-quality report | `python -m src.processing.validate` | 71 s |
| 4 | Zone table, CBD zones, GeoJSON | `python -m src.eda.zones` | 3 s |
| 5 | 14 aggregate tables | `python -m src.eda.build_aggregates` | 77 s |
| 6 | Chapter 3 figures | `python -m src.eda.figures` | 3 s |
| 7 | Zone x hour demand panel | `python -m src.features.build_panel` | 1.4 s |
| 8 | Feature store and splits | `python -m src.features.build_features` | 0.6 s |
| 9 | Naive and Ridge baselines | `python -m src.models.baselines` | 12 s |
| 10 | LightGBM search and refit | `python -m src.models.train_demand --libraries lightgbm` | 450 s |
| 11 | XGBoost search and refit | `python -m src.models.train_demand --libraries xgboost` | 470 s |
| 12 | Baseline vs ML evaluation, forecast export | `python -m src.models.evaluate` | 1 s |
| 13 | Demand spikes and trip anomalies | `python -m src.models.anomalies` | 10 s |
| 14 | Trip-duration model | `python -m src.models.trip_duration` | 97 s |
| 15 | DuckDB and app-load profile (optional) | `python -m src.profiling.profile_queries` | 46 s |

After the download, the whole chain takes about 20 minutes, most of it
model training. The EDA notebook (`notebooks/01_eda.ipynb`) reads only
`data/aggregates/` and executes in about 10 seconds:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

## Testing and linting

```bash
python -m pytest
python -m pytest -m e2e
python -m flake8
```

- `python -m pytest` runs the full suite (483 tests, about 80 s on the
  development Mac). Tests use small synthetic inputs in temporary
  folders; the tests that check the committed app inputs skip themselves
  when `data/aggregates/` is absent.
- `python -m pytest -m e2e` runs the 10 end-to-end tests (about 15 s):
  the data pipeline (clean, validate, zones, aggregates), the modelling
  chain through the app's data contract, and filter paths on all five
  app pages with Streamlit's AppTest. The pipeline tests also fail if
  any committed output changes.
- `python -m flake8` uses `setup.cfg` (maximum line length 100); all code
  written from Week 2 on fits in 79 characters.

Query and app-load timings on the full data are in
`reports/tables/duckdb_profile.md`. The heaviest aggregate query takes
22 s over 291M rows on 10 threads without spilling, and the app loads all
17 inputs in about 40 ms.

## Repository layout

```
app/                  Streamlit app: entrypoint, data layer, helpers,
                      views/ (5 pages), slim requirements.txt
src/ingestion/        download and integrity checks
src/processing/       harmonize (clean) and validate
src/eda/              zones, aggregate tables, figures, invalid-fare diagnostic
src/features/         demand panel and feature store
src/models/           metrics, baselines, LightGBM/XGBoost, evaluation,
                      anomalies, trip duration
src/profiling/        DuckDB and app-load profiling
src/utils/            study window and TLC endpoints
scripts/              environment check
tests/                pytest suite
notebooks/            EDA notebook
data/aggregates/      committed app inputs (everything else in data/ is
                      git-ignored and rebuilt by the pipeline)
reports/              data-quality report, tables, figures
models/               model registry and trip-duration model (the large
                      demand models are rebuilt, not committed)
docs/                 vibe-coding log and app screenshots
.streamlit/           Streamlit configuration
```

## Data sources

Only official NYC Taxi and Limousine Commission (TLC) data is used:

- [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page):
  Yellow taxi, Green taxi and High Volume FHV trip records, January to
  December 2025 (Parquet).
- Data dictionaries:
  [Yellow](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf),
  [Green](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf),
  [High Volume FHV](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf).
- [Taxi Zone lookup table](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
  and [Taxi Zone shapefile](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip).

## Key limitations

- **One study year (2025).** There is no pre-2025 baseline, so the
  congestion-pricing (CBD fee) views are descriptive, not causal.
- **Forecasts and demand spikes cover the Nov-Dec 2025 test period
  only.** Spikes are flagged statistically; no external causes are
  attributed.
- **Trip anomalies come from a 150,000-trip sample per service**, and the
  taxi z-score flags mostly reflect record-quality patterns rather than
  unusual travel.
- **Zone level only.** Maps and models work per TLC taxi zone; zones 264
  and 265 (Unknown, Outside of NYC) have no polygon, and zone 265 is
  excluded from the demand panel.
- **Precomputed app.** The app reads committed aggregates; it does not
  ingest new data or run models.
- **Free hosting.** The app sleeps when idle, and Streamlit Community
  Cloud currently installs pyarrow 24.0.0 in place of the pinned 26.0.0
  (it reports a known segfault in 26.0.0).

## AI-assisted development

The project was built with AI-assisted ("vibe") coding. An AI assistant
(Claude) acted as technical lead and wrote code and tests against
synthetic data with the real schema; the developer ran every step on the
real data, reviewed the results and committed each verified step. The
prompts, the AI output, what was accepted, changed or rejected and why,
and how each step was verified are recorded in
[docs/vibe_coding_log.md](docs/vibe_coding_log.md).
