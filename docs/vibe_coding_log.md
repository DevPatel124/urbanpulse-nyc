# UrbanPulse NYC: Vibe-Coding Prompt Log (Week 6, Streamlit app)

AI-assisted build of the interactive Streamlit application. The AI assistant
(Claude, acting as technical lead) wrote code and tested it in its own
sandbox on synthetic inputs that use the real schema. The developer ran
everything on the real data in the project repository (macOS, Python 3.13.9,
Streamlit 1.66.1) and reviewed each change before committing. Each entry
records the goal, the prompt, what the AI produced, what was accepted,
changed or rejected and why, and how it was verified.

## Step 1: Data layer, configuration and app skeleton (2026-11-27)

**Goal.** Inspect `app/` and the app inputs; pin the app packages; build a
cached, validated data layer and a five-page navigation skeleton that is
ready for Streamlit Community Cloud.

**Prompt summary.** The full Week 6 brief: locked design decisions (read
only committed inputs, never import `src/` or heavy libraries in `app/`,
one data module, `st.navigation`, scoped per-page filters, st.error with
the rebuild command), a four-step plan, and working conventions. First
request: read the Week 1–5 notes and source files, confirm the decisions,
and give the inspection and install commands before writing any code.

**AI output.**
- Inspection commands: `app/` listing, a schema dump of every
  `data/aggregates` file (Arrow and pandas dtypes, nulls, ranges, distinct
  values), JSON keys, the two report CSVs, package versions, a pip
  dry run before installing, and a pin script that adds only missing pins.
- Follow-up checks: one `files` entry of `data_quality_report.json` and a
  crosstab of the holiday tag in `demand_spike_events.csv` against
  event start and end dates.
- `app/__init__.py`, `app/config.py` (repo root, mirrored palette and
  labels, `HOLIDAYS_2025`, `days_per_weekday`, `days_per_day_type`),
  `app/data.py` (a `SOURCES` registry of 17 inputs with required columns
  or keys and rebuild commands; uncached readers; `st.cache_data` loaders;
  `DataFileError`; `check_all`), `app/streamlit_app.py` (repo root on
  `sys.path`, `st.navigation` over five pages in `app/views/`, sidebar
  summary, `DataFileError` rendered as `st.error`), five placeholder pages.
- Tests: `tests/test_app_config.py` (mirror check against `src`, AST
  import guard for `app/`) and `tests/test_app_data.py` (synthetic
  real-schema inputs, every failure mode, plus checks of the committed
  inputs against the Week 5 counts).

**Accepted / changed / rejected and why.**
- Accepted `st.navigation` with pages in `app/views/`: Streamlit 1.66.1
  supports it, and avoiding a `pages/` folder keeps navigation to exactly
  the five `st.Page` entries. The empty, untracked `app/pages/` folder from
  Week 1 was removed.
- Changed by the schema dump: `pickup_date` is read as Python `date`
  objects and is converted to datetime64; zone keys differ in type
  (`LocationID` int32, `zone_id` int16) and are normalised to int32; several
  count columns are float64 and will be cast at display time.
- Changed by the follow-up checks: per-service data-quality counts come
  from summing `files` entries (the report has only overall `totals`), and
  the loader fails if the two disagree. A spike event is tagged with a
  holiday when its start or end date is a federal holiday (36 events are
  tagged by their end date only).
- Accepted reading only the required Parquet columns: less memory per
  cached copy and an explicit data contract per page. `od_flows` (6.3 MB),
  `cbd_daily`, histograms, quantiles, correlations and the `fare_tip_*`
  tables are outside the five pages' scope and are never loaded.
- Accepted model colours as app constants: they are defined in
  `src/models/evaluate.py`, not `figures.py`, so the mirror test covers the
  `figures.py` and `build_aggregates.py` values only.
- Rejected catching every exception in the entrypoint: only
  `DataFileError` becomes `st.error`. Other errors stay visible so that bugs
  surface in development and fail the AppTest smoke test in Step 4.
- No packages added: Streamlit 1.66.1, Plotly 7.1.0, pydeck 0.9.3 and
  pyarrow 26.0.0 were already installed and pinned, the dry run changed
  nothing, and `pip check` was clean.

**Verification.**
- AI sandbox (pandas 3.0, Streamlit 1.66.1): 63 tests passed (2 real-data
  tests skipped), flake8 clean. AppTest on synthetic inputs: all five
  pages render with no exceptions; a missing `_manifest.json` shows a
  sidebar warning; a missing `forecast_test.parquet` shows `st.error` with
  `python -m src.models.evaluate` and no traceback.
- Repository (real data): the two committed-input tests run as well
  (all 17 sources valid; 385,032 / 8,415 / 27,303 rows; 263 polygons;
  daily trips and data-quality kept rows both equal 291,315,256; test n
  384,769). Full suite and flake8 results are recorded in the Step 2
  entry.
