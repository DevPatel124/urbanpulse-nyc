# Baseline vs ML: 1-hour-ahead pickups per zone-hour

Target: total pickups (Yellow + Green + HVFHV) per taxi zone (263 zones) and hour. Validation = Sep-Oct 2025, test = Nov-Dec 2025. MAE and RMSE in trips per zone-hour.

| Model | Validation MAE | Validation RMSE | Validation MAPE | Validation WAPE | Test MAE | Test RMSE | Test MAPE | Test WAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence (previous hour) | 25.106 | 48.612 | 33.04% | 19.64% | 25.271 | 48.270 | 31.11% | 19.01% |
| Seasonal naive (same hour yesterday) | 30.582 | 71.309 | 37.84% | 23.93% | 32.701 | 73.810 | 39.15% | 24.59% |
| Seasonal naive (same hour last week) | 19.662 | 43.713 | 25.97% | 15.38% | 29.307 | 68.468 | 33.01% | 22.04% |
| Ridge (raw target, alpha = 10000) | 16.343 | 32.651 | 28.48% | 12.79% | 19.414 | 39.000 | 30.16% | 14.60% |
| **LightGBM (Poisson, deep profile, 1,315 trees)** (overall winner) | 12.249 | 25.160 | 17.29% | 9.58% | 13.840 | 28.500 | 17.57% | 10.41% |
| XGBoost (Poisson, regularized profile, 1,500 trees) | 12.306 | 25.717 | 17.19% | 9.63% | 13.949 | 29.246 | 17.59% | 10.49% |

Scored zone-hours: validation 385,032 (369,690 with actual > 0), test 384,769 (369,098 with actual > 0).

Note: MAPE is computed only on zone-hours with actual > 0 (zero-demand hours have no defined percentage error); WAPE = sum|error| / sum actual covers all zone-hours. DST transition hours (2025-03-09 02:00, 2025-11-02 01:00) are excluded from all metrics.

Protocol: every configuration was chosen on validation only (Ridge: alpha and target transform; LightGBM / XGBoost: objective, profile and early-stopped tree count). Test rows come from refitting the chosen configuration on train + validation and scoring test once. The overall winner has the lowest validation MAE among Ridge, LightGBM and XGBoost. Predictions are clipped at 0.

Test MAE of the overall winner vs Ridge: 13.840 vs 19.414 (28.7% lower).
