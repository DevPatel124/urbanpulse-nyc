# Chapter 4 figures (Week 5)

**Figure 4.1** (`fig4_01_model_metrics.png`). MAE and WAPE of every demand model on validation (Sep-Oct 2025; models fit on train) and test (Nov-Dec 2025; models refit on train + validation). Naive models need no fitting. DST transition hours are excluded.

**Figure 4.2** (`fig4_02_wape_by_borough.png`). Test-period WAPE by pickup borough for the same-hour-last-week baseline, Ridge, LightGBM and XGBoost. Boroughs with under 0.1% of test pickups (EWR) are listed in error_analysis.md only.

**Figure 4.3** (`fig4_03_wape_by_hour.png`). Test-period WAPE by hour of day for the four key models. WAPE is pooled over all zones in each hour.

**Figure 4.4** (`fig4_04_actual_vs_predicted.png`). Actual vs LightGBM 1-hour-ahead forecasts, Mon 08 Dec to Sun 14 Dec 2025, for representative zones by test-period pickups (busiest: LaGuardia Airport (Queens); 75th percentile: Mott Haven/Port Morris (Bronx); median: Pelham Parkway (Bronx)).
