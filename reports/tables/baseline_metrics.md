# Baseline metrics: 1-hour-ahead pickups per zone-hour

Target: total pickups (Yellow + Green + HVFHV) per taxi zone (263 zones) and hour. Validation = Sep-Oct 2025, test = Nov-Dec 2025. MAE and RMSE in trips per zone-hour.

| Model | Validation MAE | Validation RMSE | Validation MAPE | Validation WAPE | Test MAE | Test RMSE | Test MAPE | Test WAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence (previous hour) | 25.106 | 48.612 | 33.04% | 19.64% | 25.271 | 48.270 | 31.11% | 19.01% |
| Seasonal naive (same hour yesterday) | 30.582 | 71.309 | 37.84% | 23.93% | 32.701 | 73.810 | 39.15% | 24.59% |
| Seasonal naive (same hour last week) | 19.662 | 43.713 | 25.97% | 15.38% | 29.307 | 68.468 | 33.01% | 22.04% |
| Ridge (raw target, alpha = 10000) | 16.343 | 32.651 | 28.48% | 12.79% | 19.414 | 39.000 | 30.16% | 14.60% |

Scored zone-hours: validation 385,032 (369,690 with actual > 0), test 384,769 (369,098 with actual > 0).

Note: MAPE is computed only on zone-hours with actual > 0 (zero-demand hours have no defined percentage error); WAPE = sum|error| / sum actual covers all zone-hours. DST transition hours (2025-03-09 02:00, 2025-11-02 01:00) are excluded from all metrics.

Protocol: Ridge alpha and target transform were chosen on validation MAE only; the test row refits that configuration on train + validation and scores the test set once. Naive baselines need no fitting. Negative Ridge predictions are clipped at 0.

## Ridge tuning (validation)

| Target | Alpha | MAE | RMSE | MAPE | WAPE |
|---|---:|---:|---:|---:|---:|
| raw | 0.1 | 16.433 | 32.394 | 30.39% | 12.86% |
| raw | 1 | 16.433 | 32.394 | 30.39% | 12.86% |
| raw | 10 | 16.432 | 32.394 | 30.38% | 12.86% |
| raw | 100 | 16.427 | 32.396 | 30.32% | 12.85% |
| raw | 1000 | 16.392 | 32.415 | 29.86% | 12.83% |
| raw (selected) | 10000 | 16.343 | 32.651 | 28.48% | 12.79% |
| raw | 100000 | 17.448 | 35.350 | 27.57% | 13.65% |
| log1p | 0.1 | 16.384 | 36.632 | 20.23% | 12.82% |
| log1p | 1 | 16.384 | 36.632 | 20.23% | 12.82% |
| log1p | 10 | 16.384 | 36.628 | 20.23% | 12.82% |
| log1p | 100 | 16.379 | 36.591 | 20.23% | 12.82% |
| log1p | 1000 | 16.362 | 36.383 | 20.26% | 12.80% |
| log1p | 10000 | 16.590 | 36.553 | 20.54% | 12.98% |
| log1p | 100000 | 19.077 | 41.295 | 22.92% | 14.93% |
