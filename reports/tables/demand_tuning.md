# Demand forecaster search (validation)

Each configuration is fit on train (DST rows dropped) with early stopping on validation MAE (patience 50, cap 1,500 trees); seed 627. Features: 20 store features (month dropped); categorical: hour, day_of_week, zone_id, borough_code, service_zone_code. The selected configuration per library is refit on train + validation with its early-stopped tree count and scores test once.

## Profiles

| Library | Profile | Parameters |
|---|---|---|
| LightGBM | shallow | num_leaves = 63, learning_rate = 0.1, min_data_in_leaf = 100, lambda_l2 = 0 |
| LightGBM | deep | num_leaves = 255, learning_rate = 0.1, min_data_in_leaf = 200, lambda_l2 = 1, feature_fraction = 0.9, bagging_fraction = 0.8, bagging_freq = 1 |
| LightGBM | regularized | num_leaves = 127, learning_rate = 0.05, min_data_in_leaf = 500, lambda_l2 = 10, feature_fraction = 0.8, bagging_fraction = 0.8, bagging_freq = 1 |
| XGBoost | shallow | max_depth = 6, eta = 0.1, min_child_weight = 1, lambda = 1 |
| XGBoost | deep | max_depth = 8, eta = 0.1, min_child_weight = 10, lambda = 1, subsample = 0.8, colsample_bytree = 0.9 |
| XGBoost | regularized | max_depth = 10, eta = 0.05, min_child_weight = 50, lambda = 10, subsample = 0.8, colsample_bytree = 0.8 |

## Results

| Library | Objective | Profile | Trees | MAE | RMSE | MAPE | WAPE | Seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| LightGBM | L2 | shallow | 1,496 | 12.407 | 25.225 | 18.20% | 9.71% | 30.4 |
| LightGBM | L2 | deep | 596 | 12.524 | 25.420 | 18.51% | 9.80% | 39.0 |
| LightGBM | L2 | regularized | 1,497 | 12.466 | 25.247 | 18.39% | 9.75% | 65.7 |
| LightGBM | Poisson | shallow | 1,500 | 12.341 | 25.182 | 17.41% | 9.66% | 40.7 |
| LightGBM | Poisson (selected) | deep | 1,315 | 12.249 | 25.160 | 17.29% | 9.58% | 91.5 |
| LightGBM | Poisson | regularized | 1,500 | 12.319 | 25.068 | 17.50% | 9.64% | 76.3 |
| XGBoost | L2 | shallow | 1,500 | 12.448 | 25.682 | 18.24% | 9.74% | 35.9 |
| XGBoost | L2 | deep | 1,282 | 12.556 | 26.215 | 18.13% | 9.82% | 48.2 |
| XGBoost | L2 | regularized | 1,497 | 12.444 | 25.740 | 18.16% | 9.74% | 64.8 |
| XGBoost | Poisson | shallow | 1,500 | 12.486 | 25.652 | 17.54% | 9.77% | 45.7 |
| XGBoost | Poisson | deep | 1,499 | 12.318 | 25.533 | 17.27% | 9.64% | 74.4 |
| XGBoost | Poisson (selected) | regularized | 1,500 | 12.306 | 25.717 | 17.19% | 9.63% | 90.4 |

Overall demand winner: **lightgbm** (validation MAE: lightgbm 12.249, ridge 16.343, xgboost 12.306).
