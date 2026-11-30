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
- Repository (real data, 2026-11-28): 65 app tests passed, including the
  two committed-input tests (all 17 sources valid; 385,032 / 8,415 /
  27,303 rows; 263 polygons; daily trips and data-quality kept rows both
  equal 291,315,256; test n 384,769). Full suite 404 passed, flake8 clean.
  The running app showed the five pages and the sidebar summary (study
  window 1 Jan to 31 Dec 2025, 291,315,256 validated trips).

## Step 2: Overview KPIs, Time Trends and Demand Map (2026-11-28)

**Goal.** Build the first three pages with bounded filters, plus unit
tests for the pure helpers behind them; prepare the repository for
Streamlit Community Cloud so the app can be deployed early.

**Prompt summary.** "Start the next step", plus a question: can the app
be hosted live, with a link and QR code for the presentation, via
GitHub?

**AI output.**
- `app/helpers.py`: pure functions for the three pages: number
  formatting; per-service KPIs recomputed from additive sums
  (`service_summary`); the test-split model table and Isolation Forest
  counts; the daily series with a centred 7-day mean; the weekday x hour
  grid (per weekday occurrence, as in Figure 3.3); CBD monthly speed with
  small cells masked; zone labels, trips per day by zone, a log colour
  scale on the report's blue ramp, a Pydeck-ready GeoJSON with native
  Python properties, a legend, and the zone hourly profile per calendar
  day type.
- `app/views/overview.py`: KPI cards (validated trips, share of records
  kept, CBD fees, LightGBM test WAPE vs Ridge), the trips-by-service table,
  per-service data quality, the test-period model table with the selected
  model flagged, and the anomaly headline (spike rate, events, Isolation
  Forest contamination).
- `app/views/time_trends.py`: service selector; daily trips with a 7-day
  mean, a date-range slider, holiday names on hover and the CBD fee start
  line; weekday x hour heatmap; monthly speed by CBD segment, titled and
  captioned as descriptive.
- `app/views/demand_map.py`: direction and service selectors and a
  searchable zone select box (defaulting to the busiest zone); Pydeck
  `GeoJsonLayer` choropleth on the token-free Carto Positron basemap with
  tooltips, a selected-zone outline and a colour legend; zone panel with
  trips per day, trip means and the weekday vs weekend/holiday hourly
  profile.
- `tests/test_app_helpers.py` (24 synthetic tests plus 2 on the committed
  inputs, checking the Week 3 figures: HVFHV 5.02 mi and $26.91, Yellow
  $20.17, HVFHV CBD fees $124,140,998).
- Deployment preparation: `app/requirements.txt` (six pinned packages;
  Community Cloud reads the requirements file next to the entrypoint
  before the root one) and `.streamlit/config.toml` (headless, no usage
  statistics, light theme with the report's primary blue).

**Accepted / changed / rejected and why.**
- Changed: the brief's headline "trip anomalies flagged at 1.00% per
  service" holds for the trips Isolation Forest scored, not for the full
  sample: Yellow is 1,428 of 150,000 (0.95%), because Flex Fare offset
  trips have no fare and are not scored, and that eligible count is not in
  any app input. The Overview therefore shows the contamination setting
  (1%) from the trips manifest, with the per-service flagged counts in the
  help text. The loader now checks those nested manifest keys.
- Changed after the AI reviewed screenshots of the running app (headless
  browser, synthetic data): the zone panel's three mean metrics were
  truncated in the narrow column and became one line of text; the service
  selector was widened to stop wrapping; trips per day are rounded; a
  long KPI label was shortened.
- Changed: `fmt_value` prints "n/a" for a missing mean instead of "$nan".
- Accepted `st.radio` for all single-choice filters (never empty) rather
  than segmented controls, which can be deselected. The rolling mean is
  computed on the full year before the date filter, so window edges stay
  correct.
- Accepted `MIN_TRIPS_FOR_MEAN = 1000`, mirrored from `figures.py`, to
  hide noisy segment-months (for example Green trips inside the CBD).
- Accepted deploying early (after this step) rather than in Week 7: the
  app URL is fixed at first deploy, every push redeploys, and
  Cloud-specific problems surface before the deadline.
- Rejected optional extras (an OD flow map, top-zone tables, map-click
  selection): outside the locked page scope.

**Verification.**
- AI sandbox: 89 tests passed (4 real-data tests skipped), flake8 clean.
  AppTest on a full-year synthetic dataset with the real schema: every
  page and filter combination ran without exceptions (each service; a
  one-day and a Feb-Apr date range; drop-offs; a zone with no trips shows
  `st.info`; a zone with a missing fare shows "n/a"). First render about
  1 s per page.
- Repository (real data, 2026-11-28): 93 app tests passed; full suite
  432 passed; flake8 clean; `git check-ignore` confirmed both deployment
  files are tracked. In the running app the Demand Map drew all zones on
  the Carto basemap, with tooltips and the LaGuardia Airport panel
  (13,484.4 HVFHV pickups per day; 11.67 mi, 34.5 min, $59.63 average).
  Review note: most HVFHV zones fell in the darkest colours, because one
  zone with 0.04 pickups per day stretched the log scale (fixed in Step 3).

## Step 3: Forecast Explorer and Anomaly Monitor (2026-11-28)

**Goal.** Build the last two pages with bounded filters and helper tests;
improve the map's colour contrast; give the deployment steps.

**Prompt summary.** Step 2 results and a Demand Map screenshot, the
developer's GitHub account, and a request to continue with deployment
and Step 3.

**AI output.**
- Helpers: `forecast_window`, `selection_metrics` (MAE and WAPE with
  the DST hour excluded, as in Week 5), `event_holiday`, `spike_events`
  (rebuilds the event table from `demand_spikes.parquet`: zone, start,
  last hour, hours, actual, forecast, excess trips, peak z and hour,
  holiday), `filter_events`, `spikes_per_day`, `filter_trips`,
  `z_breakdown`, `profile_table`; `log_colors` gained a percentile floor.
- `app/views/forecast_explorer.py`: searchable zone selector (default:
  busiest zone), date window inside Nov-Dec 2025 (default: the Figure 4.4
  week, 8-14 Dec), selection MAE, WAPE, hours and pickups, actual vs
  LightGBM line chart with the DST hour marked, and the city-level test
  metrics from the manifest.
- `app/views/anomaly_monitor.py`: two tabs, each with a short method note.
  Demand spikes: headline counts, a date range, flagged zone-hours per day
  (federal holidays in orange) and the events table with zone names and
  holidays. Anomalous trips: service and method filters, counts, the
  robust-z trigger breakdown by feature and direction, and the median
  profile table against all sampled trips, with the Week 5 record-quality
  caveat.
- 14 new helper tests plus 2 on the committed inputs: the exported
  forecasts reproduce the manifest's test MAE and WAPE (within 0.01), and
  the rebuilt events table matches all 6,250 rows of
  `reports/tables/demand_spike_events.csv` (zones, times, counts, excess
  trips, peak z, holidays).

**Accepted / changed / rejected and why.**
- Changed (map contrast): the colour scale starts at the 5th percentile of
  zones with trips instead of the minimum; the few near-empty zones get
  the lightest colour and the legend shows "<= value".
- Accepted rebuilding the events table in the app instead of reading
  `demand_spike_events.csv`, which keeps the app inside its committed
  inputs. The holiday rule (start or end date is a federal holiday) came
  from the Step 1 crosstab, and the real-data test pins the match.
- Accepted method labels that keep the two meanings apart: the trip
  filter uses the exclusive `method` column ("Isolation Forest only",
  "Robust z only", "Both methods"); the profile table uses the inclusive
  report groups ("all its flags") and says it ignores the filter.
- Accepted a multiselect for methods, the only filter that can be
  emptied; an empty selection shows `st.info`.
- Changed after screenshot review: the events table sizes to its content
  when short, missing holidays are blank instead of "None", the spike
  chart's date axis shows dates only, and the trip-tab service selector
  was widened.
- Rejected a per-trip records table and a spike map: outside the page
  scope (the brief asks for a flagged zone-hours chart or map).

**Verification.**
- AI sandbox: 103 tests passed (6 real-data tests skipped), flake8 clean.
  AppTest on full-year synthetic inputs: 11 page states ran without
  exceptions, including a window containing the DST hour (71 of 72 hours
  scored), a date range with no spikes and an empty method selection
  (both show `st.info`), and a service with no trips for the chosen method.
- Repository (real data, 2026-11-28): 42 helper tests passed, including
  the two real-data checks (manifest metrics reproduced; all 6,250 spike
  events match the Week 5 table); full suite 448 passed; flake8 clean.
  The map legend now starts at <= 68.88 HVFHV pickups per day; the Forecast
  Explorer opened on LaGuardia Airport, 8-14 Dec (168 hours, 134,399
  pickups, MAE 124.71, WAPE 15.6%); the spike chart's tallest bars are
  31 Dec, Thanksgiving (27 Nov) and 1 Nov, with 8,415 flagged zone-hours
  in 6,250 events. Steps 2 and 3 were committed together (`bf46120`);
  `.streamlit/config.toml` followed in `c82963c`.
- Follow-up requested by the developer: the page caption's "Precomputed
  in Week 5." was removed. The developer also asked why spikes cover only
  Nov-Dec. Answer: only the test months have honest out-of-sample
  forecasts (Jan-Aug trained the model; Sep-Oct tuned it and set the MAD
  scale), so spikes elsewhere would be meaningless or circular. A
  one-sentence scope note for the method text was offered and not
  applied. A full-year spike view would need rolling-origin forecasts:
  future work.

## Deployment: GitHub and Streamlit Community Cloud (2026-11-28)

Brought forward from Week 7 so the public URL and QR code exist before
the presentation.

**Goal.** Host the app publicly, with a link and QR code for the slides.

**Prompt summary.** "Would I be able to launch it? I need to host the
app live and attach its link/QR code on my ppt. I think we could do it
using git/GitHub."

**AI output.**
- Checked the current Community Cloud documentation: apps deploy from a
  GitHub repository and run from the repository root; the requirements
  file next to the entrypoint is used before the root one; Python is
  chosen under Advanced settings (default 3.12). This confirmed the slim
  `app/requirements.txt` design.
- A pre-push audit (clean tree, no secret-like files, no file over 10 MB
  anywhere in history, repository size), the push commands and the deploy
  settings: repository `DevPatel124/urbanpulse-nyc`, branch `main`, main
  file `app/streamlit_app.py`, Python 3.13, custom subdomain.
- A QR code (PNG and SVG) for https://urbanpulse-nyc.streamlit.app/,
  decoded back in the sandbox to verify it.

**Accepted / changed / rejected and why.**
- Accepted a public repository: viewers need no login, and the audit
  showed only code, docs, small report files and the 12.95 MB of
  aggregates would be published (raw data stays git-ignored).
- Changed during setup: GitHub rejects account passwords for `git push`,
  so a fine-grained personal access token was created; its first version
  returned 403 until it had Contents read and write on this repository.
- Changed: Community Cloud added its own commit on GitHub ("Added Dev
  Container Folder", `.devcontainer/devcontainer.json`), so the next push
  was rejected. It was inspected first (`git log main..origin/main`), then
  integrated with `git pull --rebase`; a force push was rejected because
  it would have deleted that commit.

**Verification.**
- Audit: no uncommitted files, no secret-like files, no file over 10 MB in
  any commit, about 21 MB of repository objects.
- Live at https://urbanpulse-nyc.streamlit.app/. All five pages, opened in
  a private window (no login), show the same results as the local run:
  291.3M trips, 99.46% kept, $150.0M CBD fees, 10.41% test WAPE; the
  LaGuardia zone panel; 8,415 flagged zone-hours in 6,250 events. Each
  later push redeployed automatically.
- QR code: decodes to the exact URL at 740 px and when shrunk to 200 px.

## Step 4: Smoke tests, load times, edge cases and screenshots (2026-11-28)

**Goal.** An AppTest smoke test of all five pages, load-time and edge-case
checks, the screenshot set, this log and the Week 6 project note.

**Prompt summary.** "These are the five pages that are working perfectly
on the Streamlit Cloud, now what's the next step?", then questions about
where to save screenshots and how to capture long pages.

**AI output.**
- `tests/test_app_smoke.py` (16 tests, all against the committed inputs
  through the real entrypoint, each from a cold cache): every page
  renders without exceptions or `st.error`; every page re-renders in
  under 1 s once cached; the sidebar total equals the manifest's
  `source_trips`; every Time Trends service; Demand Map drop-offs, Yellow
  taxi and a zone change; a Forecast Explorer window of 1-3 Nov scores
  71 hours (the DST hour is excluded); an empty method selection shows
  `st.info`; a missing forecast file shows `st.error` with
  `python -m src.models.evaluate`. The missing-file case points the
  loader at a non-existent path, so no committed file is touched.
- A load-time command (AppTest, cold cache vs warm re-render per page).
- A screenshot checklist: one image per page section, taken in a private
  window of the live app, plus a local screenshot of the missing-file
  error (the file was moved away, then restored with `git restore`).
  Images capped at 1600 px with `sips -Z 1600`.

**Accepted / changed / rejected and why.**
- Changed by the developer's measurement. The Mac load-time table showed
  every page at 0.09-0.39 s cold and 0.01-0.03 s warm, except the
  Forecast Explorer: 2.32 s cold and 2.25 s warm, so every click on that
  page waited over 2 s. Cause: `set(forecast["zone_id"])` sat inside a
  dict-comprehension condition, rebuilding a 385,032-row set 263 times
  per render. The sandbox's synthetic forecast data (6 zones) had hidden
  it; rebuilt at real scale (263 zones x 1,464 hours) it reproduced
  (4.19 s warm), and building the set once gave 0.04 s warm and 0.64 s
  cold. The warm-rerun guard was added and confirmed to fail on the old
  code. Lesson: synthetic test data must match production size, not only
  production schema, for performance checks.
- Changed: the first Demand Map smoke test passed a display label where
  the select box expects a zone ID; it now selects zone 1 (Newark Airport).
- Changed: the screenshot checklist grew from 10 to 16 images when the
  developer asked to cover sections below the fold; the developer combined
  some sections and committed 13.
- Rejected for Week 6: browser-driven end-to-end tests of the deployed app
  (Week 7).

**Verification.**
- Repository (real data): 11 smoke tests passed and the full suite 459.
  After the fix: 16 smoke tests passed in 2.78 s (the 11 earlier tests
  took 8.80 s) and the full suite 464 passed; flake8 clean. The fix
  (`a403f30`) was pushed and redeployed.
- Mac load times before the fix (AppTest; cold = empty cache, warm =
  re-render): Overview 0.39 / 0.01 s; Demand Map 0.14 / 0.02 s; Time
  Trends 0.09 / 0.01 s; Forecast Explorer 2.32 / 2.25 s (fixed; now under
  the 1 s guard); Anomaly Monitor 0.13 / 0.03 s.
- Screenshots: 13 PNGs in `docs/screenshots/`, 5.4 MB in total.

## Summary

Week 6 built and deployed the five-page app in four verified steps plus
an early deployment: 125 new tests (339 -> 464, all passing), flake8
clean, live at https://urbanpulse-nyc.streamlit.app/. The AI wrote all
code and tested it in its own sandbox on real-schema synthetic data,
reviewing its own screenshots of the running app. The developer ran
everything on the real data, and that real-data review drove four
changes: the map's colour contrast (seen in a Step 2 screenshot), the
Anomaly Monitor caption, the explanation of the spike period, and the
Forecast Explorer slowdown that only the real-data timing exposed.

# Week 7: Integration, testing and deployment

Same method as Week 6. The AI assistant (Claude) wrote code and ran it in
its own sandbox: a copy of the repository rebuilt from an inspection bundle,
with the exact pinned packages, synthetic data in the real schema, and a
full-scale synthetic stand-in for the committed app inputs. The developer
ran everything on the real data on the Mac and committed each verified
step.

## Week 7 Step 1: Inspection, dependency check and devcontainer (2026-11-29)

**Goal.** Check the locked Week 7 decisions against the code, inspect the
modules the new tests need, confirm the deployed app installs the slim
requirements, and settle the Community Cloud devcontainer.

**Prompt summary.** The Week 7 brief: frozen results (tests write only to
tmp_path; only `reports/tables/duckdb_profile.{csv,md}` may be added), two
decoupled pipeline E2E tests, App E2E filter tests, a requirements
consistency test, read-only DuckDB profiling with app-load timing, a
setup-first README, and a four-step plan. First request: read the Week 1-6
notes and source files, flag only real conflicts, and give inspection
commands before writing tests.

**AI output.**
- One inspection command that wrote git state, configuration,
  requirements and the full source of every module and test not in the
  Project into a single file.
- A DuckDB 2.0 profiling probe and `tests/test_requirements_consistency.py`
  (2 tests: app pins are exact `==` pins, and each matches the root pin).
- Flags: `build_aggregates.run` hard-codes its spill folder under `data/`;
  the Project's copies of `metrics.py` and `baselines.py` predated Week 5;
  profiled query times would exclude the Parquet write.

**Accepted / changed / rejected and why.**
- Accepted JSON profiling over EXPLAIN ANALYZE. In DuckDB 2.0 the JSON
  profile reports rows scanned, row groups, bytes read, peak memory and
  spill plus per-operator timings (the layout changed from 1.x: there is
  no top-level `children` list); EXPLAIN ANALYZE returns only a text plan.
- Accepted removing `.devcontainer/`: Community Cloud never reads it, and
  its Python 3.11 image conflicted with the Python 3.13 project.
- Left the requirements test without the `e2e` marker: it checks
  configuration, so `-m e2e` selects only end-to-end tests.
- Kept the pins unchanged after the Cloud build log showed pyarrow 26.0.0
  replaced by 24.0.0 (Cloud reports a known segfault): the swap is made by
  the platform, and the live click-through checks the app on 24.0.0.

**Verification.** Cloud build log: "Python dependencies were installed
from /mount/src/urbanpulse-nyc/app/requirements.txt using uv" on Python
3.13.18, so no second local environment was needed. Probe on the Mac:
DuckDB 2.0.0 with the same JSON fields as the sandbox. Requirements test:
2 passed, flake8 clean. Commit `7e947d0`.

## Week 7 Step 2: End-to-end tests (2026-11-29)

**Goal.** Fast end-to-end tests of the pipeline and the app that never
touch committed results.

**Prompt summary.** Locked decision 1 of the brief plus the inspection
bundle: two decoupled pipeline tests with synthetic fixtures (data chain;
modelling chain to the app contract), App E2E filter tests on all five
pages, an `e2e` marker, total E2E runtime under 60 s.

**AI output.**
- `tests/test_e2e_pipeline.py`:
  - (a) clean, validate, zones and build_aggregates through their command
    lines into tmp_path, reconciling rows at every hand-off, checking the
    Flex Fare offsets through to the aggregates, and ending at the app's
    data contract;
  - (b) build_panel, build_features, baselines and a small LightGBM fit on
    a synthetic 263-zone catalog, then the forecast, spike and
    trip-anomaly exports and the app's `check_all`;
  - a guard fixture that fails if anything under `data/aggregates`,
    `reports` or `models` changes, or if anything is added to `data/`.
- `tests/test_e2e_app.py` (8 tests): one session through all five pages,
  then each page's filters, with every expected value computed from the
  input files.
- The `e2e` marker in `setup.cfg`.

**Accepted / changed / rejected and why.**
- Accepted calling the export functions of `evaluate` and `anomalies`
  instead of their `run()`: both require XGBoost and a complete demand
  winner (the fallback named in the brief).
- Accepted pointing `build_aggregates.REPO_ROOT` at tmp_path in the test
  instead of editing the frozen module.
- Accepted a full 263-zone synthetic catalog for test (b): `build_panel`
  requires the complete grid, so the test runs at the real split sizes
  (1,489,632 / 385,032 / 385,032 rows; 384,769 scored test zone-hours).
- Accepted expected values computed from the data rather than hard-coded
  Week 6 numbers, so the App E2E tests check file-to-screen wiring and
  survive a rebuild.
- Changed after the sandbox run: synthetic trips are cast to the canonical
  column types (DuckDB `round()` returned DECIMAL, which pandas reads as
  Python Decimal), and two spikes are injected on different days (one
  spike day gave the Anomaly Monitor date slider equal minimum and maximum).
- Not changed: `tests/test_anomalies.py` already creates and removes
  `data/.duckdb_spill_anomalies` through `anomalies.run()`; recorded as a
  limitation rather than editing Week 5 tests.

**Verification.** Sandbox: the 286 existing tests of the copied modules
passed on the rebuilt repository; the App E2E tests ran against a
full-scale stand-in built with the real modules; breaking a caption total
and ignoring the method filter made 3 tests fail; the guard caught a
deliberate write to `reports/`. Mac: 10 E2E tests passed in 14.7 s
(modelling chain 9.7 s); 476 passed in 77.6 s; flake8 clean. Commit
`ec1aec3`.

## Week 7 Step 3: DuckDB and app-load profiling (2026-11-29)

**Goal.** Measure the heaviest pipeline queries and the app's data
loading on the real data without changing anything.

**Prompt summary.** Locked decision 2: one read-only script reusing the
real query builders, DuckDB spill and profile files in a system temp
folder, cold vs warm app loads, a committed summary table, and unit tests
on a tiny synthetic catalog.

**AI output.** `src/profiling/profile_queries.py` and
`tests/test_profile_queries.py` (7 tests). The script profiles `count(*)`,
the per-service scan, the three aggregate queries with the longest
recorded builds, the zone-hour panel aggregation and the hash sample,
then times all 17 app loaders cold and warm and writes
`reports/tables/duckdb_profile.{csv,md}`.

**Accepted / changed / rejected and why.**
- Accepted running each real query as `CREATE TEMP TABLE ... AS`: no rows
  are copied into Python, the optimizer cannot drop unused columns, and
  nothing is written to disk. The sandbox confirmed that DuckDB 2.0
  profiles such statements and allows temp tables on a read-only catalog.
- Accepted choosing aggregates from the build times recorded in the
  aggregates manifest instead of a fixed list.
- Changed after the 18M-row sandbox run: the app-timing note now explains
  that a loader's first cold call includes first-use costs, while the
  `check_all` row reloads with the files already in the OS file cache.
- Documented, not applied: the correlations query is the heaviest (95% of
  its time is hash aggregation over 66 feature pairs). A sample-based
  correlation would be faster, but Weeks 2-5 code is frozen.

**Verification.** Sandbox: 18.4M-row hive-partitioned catalog with a 1 GB
limit, 14.6 s, no spill and no temp folders left. Mac: 7 tests passed;
full profile in 45.7 s over 291,315,256 trips (10 threads, 3.7 GiB limit):
correlations 22.4 s (3.9 GB read), quantiles 11.7 s, histograms 7.9 s,
panel aggregation 0.98 s, hash sample 1.75 s, peak memory at most 367 MB,
no spill; app `check_all` 40.5 ms cold and 3.7 ms warm for 6.3 MB of
inputs. 483 passed. Commit `ac21c63`.

## Week 7 Step 4: README, release check and handoff (2026-11-29)

**Goal.** A setup-first README, a final verification of the suite, a push
to the live app with a manual click-through, and the Week 7 handoff for
the report and slides.

**Prompt summary.** Locked decision 4 (README contents: overview, live
URL, hero screenshot, Mermaid architecture, quick start, full rebuild with
actual Mac run times, testing and linting, layout, official TLC sources,
limitations, AI-assisted note) and decision 3 (verify the live app after
the final push; hold the v1.0 tag for Week 8).

**AI output.**
- A command that read the recorded run times from the pipeline manifests
  and the ingest log, plus timed runs of zones and figures with their
  outputs in `/tmp`.
- `README.md`, a comment-only fix of the `requirements.txt` header
  (Python 3.11 to 3.13), the Week 7 log entries, a 13-row live
  click-through checklist, and `claude/week7-integration-release.md`.

**Accepted / changed / rejected and why.**
- Accepted only recorded or measured times in the README: ingest from
  its log (about 8 minutes including verification), clean and validate
  as the sum of their per-file manifest times (27 s and 71 s), zones and
  figures timed on the Mac (3 s each). Model training uses the wall times
  from the Week 5 notes (450 s and 470 s); the model manifest records
  in-process times of 437.9 s and 460.0 s.
- Changed the linting claim: `setup.cfg` sets flake8's limit to 100
  characters; all code from Week 2 on fits in 79, and the 5 longer lines
  are Week 1 URL constants. Kept the configuration rather than edit Week 1
  files.
- Changed three draft README statements before delivery: pandas does load
  the 2.3M-row feature store (only raw trips never enter it), only the
  pipeline E2E tests carry the committed-output guard, and the hardware
  line states only what was measured (10 CPU cores).
- Accepted checking the Mermaid diagram with the mermaid parser before
  pushing (a deliberately broken diagram was rejected by the same check).
- Held the v1.0 tag for the Week 8 code freeze, as the brief requires.

**Verification.** 483 passed, flake8 clean. Commit `add56ee` pushed
(`d598ade..add56ee`); the Cloud log shows the update pulled without a
dependency reinstall ("Updated app!"), because `app/requirements.txt`
did not change. GitHub renders the README with the screenshot and the
architecture diagram. Live click-through in a private window: all 13
checks passed, including the Overview cards (291.3M trips, 99.46% kept,
$150.0M CBD fees, test WAPE 10.41%, -4.19 pts vs Ridge), LaGuardia at
13,484.4 HVFHV pickups per day, the LaGuardia 8-14 Dec forecast window
(168 hours, 134,399 pickups, MAE 124.71, WAPE 15.6%), the 1-3 Nov window
with 71 scored hours and the DST marker, the spike headline (8,415
zone-hours, 2.19%, 6,250 events), the Thanksgiving filter, the
empty-method info message, and error-free navigation across all pages.
