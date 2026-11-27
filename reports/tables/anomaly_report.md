# Anomaly detection (Week 5)

## Demand spikes (test period, Nov-Dec 2025)

Forecast: lightgbm (overall demand winner). Residual = actual - forecast. Per zone, median and MAD of validation residuals; z = 0.6745 x (residual - median) / max(MAD, 1 trip). Flag: z >= 3.5 and actual > forecast. DST transition hour not scored.

- Scored zone-hours: 384,769; flagged: 8,415 (2.19%) in 6,250 events.
- Zones on the MAD floor (validation MAD < 1): 14 (1, 2, 8, 27, 30, 99, 103, 104, 105, 110, 111, 154, 199, 253).

### Top 15 events by excess trips

| # | Zone | Start | Hours | Actual | Forecast | Excess | Peak z | Holiday |
|---|---|---|---|---|---|---|---|---|
| 1 | East Village (Manhattan) | Sat 2025-11-01 01:00 | 4 | 8,424 | 5,382 | 3,042 | 31.7 | - |
| 2 | East Village (Manhattan) | Sat 2025-12-06 21:00 | 7 | 13,267 | 10,570 | 2,697 | 21.2 | - |
| 3 | East Village (Manhattan) | Fri 2025-12-05 23:00 | 5 | 9,288 | 6,890 | 2,398 | 24.0 | - |
| 4 | LaGuardia Airport (Queens) | Mon 2025-12-01 22:00 | 3 | 6,116 | 4,068 | 2,048 | 10.2 | - |
| 5 | Bushwick South (Brooklyn) | Sat 2025-11-01 00:00 | 6 | 9,192 | 7,177 | 2,015 | 26.4 | - |
| 6 | Crown Heights North (Brooklyn) | Wed 2025-12-31 18:00 | 6 | 6,893 | 4,883 | 2,010 | 17.2 | - |
| 7 | LaGuardia Airport (Queens) | Sat 2025-12-27 20:00 | 4 | 5,151 | 3,156 | 1,995 | 5.6 | - |
| 8 | LaGuardia Airport (Queens) | Fri 2025-12-12 01:00 | 2 | 2,606 | 611 | 1,995 | 10.9 | - |
| 9 | Bushwick South (Brooklyn) | Wed 2025-12-31 18:00 | 6 | 6,358 | 4,401 | 1,957 | 21.4 | - |
| 10 | LaGuardia Airport (Queens) | Mon 2025-11-17 01:00 | 2 | 2,404 | 457 | 1,947 | 12.8 | - |
| 11 | LaGuardia Airport (Queens) | Mon 2025-12-15 00:00 | 2 | 2,874 | 1,075 | 1,799 | 9.8 | - |
| 12 | Stuyvesant Heights (Brooklyn) | Wed 2025-12-31 18:00 | 6 | 4,876 | 3,162 | 1,714 | 26.4 | - |
| 13 | University Heights/Morris Heights (Bronx) | Thu 2025-11-27 15:00 | 12 | 4,401 | 2,752 | 1,649 | 18.6 | Thanksgiving |
| 14 | East Concourse/Concourse Village (Bronx) | Thu 2025-11-27 13:00 | 14 | 5,097 | 3,524 | 1,573 | 14.8 | Thanksgiving |
| 15 | Crown Heights North (Brooklyn) | Sat 2025-11-01 00:00 | 5 | 4,312 | 2,762 | 1,550 | 16.9 | - |

### Top 10 days by flagged zone-hours

| Date | Flagged zone-hours | Share | Excess trips | Holiday |
|---|---|---|---|---|
| Wed 2025-12-31 | 859 | 13.61% | 78,118 | - |
| Thu 2025-11-27 | 650 | 10.30% | 46,538 | Thanksgiving |
| Sat 2025-11-01 | 428 | 6.78% | 54,157 | - |
| Wed 2025-12-24 | 404 | 6.40% | 25,467 | - |
| Fri 2025-12-19 | 324 | 5.13% | 23,351 | - |
| Fri 2025-12-05 | 277 | 4.39% | 23,032 | - |
| Wed 2025-11-26 | 238 | 3.77% | 14,547 | - |
| Tue 2025-12-02 | 221 | 3.50% | 16,524 | - |
| Sat 2025-12-06 | 220 | 3.49% | 20,481 | - |
| Thu 2025-12-04 | 206 | 3.26% | 21,642 | - |

## Anomalous trips

Deterministic hash sample of 150,000 validated trips per service (pre-filter on hash buckets, then ORDER BY hash LIMIT). Features on log1p scale: duration, distance, speed, fare per mile (fare / max(distance, 0.1 mi)). Isolation Forest: 200 trees, contamination 0.01, seed 627, rows with all four features. Robust z: |z| >= 3.5 on any feature. Flex Fare offset rows (no fare) get the z-score on the other three features only.

| Service | Sampled | No fare | IF flagged | z flagged | Both | Jaccard | IF also z | z also IF |
|---|---|---|---|---|---|---|---|---|
| yellow | 150,000 | 6,544 | 1,428 (1.00%) | 8,515 (5.68%) | 1,428 | 0.17 | 100.0% | 16.8% |
| green | 150,000 | 0 | 1,499 (1.00%) | 16,400 (10.93%) | 1,499 | 0.09 | 100.0% | 9.1% |
| hvfhv | 150,000 | 0 | 1,500 (1.00%) | 1,560 (1.04%) | 672 | 0.28 | 44.8% | 43.1% |

### What triggered the z-score flags

| Service | duration high | duration low | distance high | distance low | speed high | speed low | fare per mile high | fare per mile low |
|---|---|---|---|---|---|---|---|---|
| yellow | 13 | 44 | 1,023 | 0 | 74 | 1,382 | 4,880 | 1,099 |
| green | 95 | 26 | 1,286 | 0 | 533 | 989 | 7,282 | 6,189 |
| hvfhv | 1 | 0 | 116 | 0 | 5 | 42 | 1,134 | 262 |

### Typical profiles (medians)

| Service | Group | n | Duration (min) | Distance (mi) | Speed (mph) | Fare per mile ($) | Fare ($) |
|---|---|---|---|---|---|---|---|
| yellow | all sampled | 150,000 | 13.7 | 1.86 | 9.3 | 7.31 | 14.51 |
| yellow | isolation_forest | 1,428 | 0.2 | 0.00 | 0.0 | 400.00 | 40.80 |
| yellow | robust_z | 8,515 | 15.0 | 0.01 | 0.0 | 58.00 | 18.12 |
| yellow | both | 1,428 | 0.2 | 0.00 | 0.0 | 400.00 | 40.80 |
| green | all sampled | 150,000 | 12.6 | 2.00 | 10.0 | 6.84 | 13.50 |
| green | isolation_forest | 1,499 | 0.6 | 0.00 | 0.0 | 405.00 | 42.90 |
| green | robust_z | 16,400 | 17.9 | 1.39 | 7.4 | 13.69 | 7.00 |
| green | both | 1,499 | 0.6 | 0.00 | 0.0 | 405.00 | 42.90 |
| hvfhv | all sampled | 150,000 | 16.1 | 2.98 | 11.5 | 6.41 | 19.57 |
| hvfhv | isolation_forest | 1,500 | 25.7 | 1.18 | 8.2 | 24.00 | 42.73 |
| hvfhv | robust_z | 1,560 | 9.6 | 0.89 | 6.6 | 35.80 | 26.89 |
| hvfhv | both | 672 | 9.9 | 0.48 | 4.1 | 38.96 | 22.48 |
