# Trip-duration regression (pre-trip features)

Deterministic hash sample of 500,000 validated trips (pickup 2025-01-08 to 2025-12-31), split by pickup time like the demand models: train 324,928, validation 85,907, test 89,165. Target: trip duration in minutes. Features: pickup_zone_id, dropoff_zone_id, pickup_borough, dropoff_borough, pickup_cbd, dropoff_cbd, same_zone, centroid_distance_mi, hour, day_of_week, is_holiday, service (no trip distance, fare, drop-off time or month).

| Model | Validation MAE | Validation RMSE | Validation MAPE | Test MAE | Test RMSE | Test MAPE |
|---|---:|---:|---:|---:|---:|---:|
| OD-median baseline (global median fallback) | 6.180 | 10.434 | 37.18% | 5.950 | 10.005 | 37.26% |
| LightGBM (L2, regularized profile, 386 trees) | 4.711 | 7.664 | 33.74% | 4.665 | 7.548 | 35.46% |

MAE and RMSE in minutes. Protocol: LightGBM objective, profile and tree count chosen on validation MAE (train-only fit); the test row refits on train + validation and scores test once. The OD-median baseline uses train medians for validation and train + validation medians for test.

Test MAE, LightGBM vs OD median: 21.6% lower.

## LightGBM search (validation)

| Objective | Profile | Trees | MAE | RMSE | MAPE | Seconds |
|---|---|---:|---:|---:|---:|---:|
| L2 | shallow | 348 | 4.716 | 7.659 | 33.64% | 4.4 |
| L2 | deep | 109 | 4.737 | 7.699 | 33.80% | 6.3 |
| L2 (selected) | regularized | 386 | 4.711 | 7.664 | 33.74% | 9.5 |
| L1 | shallow | 921 | 4.821 | 8.061 | 30.72% | 13.0 |
| L1 | deep | 389 | 4.811 | 8.017 | 30.68% | 18.1 |
| L1 | regularized | 1,395 | 4.781 | 7.981 | 30.58% | 32.8 |
