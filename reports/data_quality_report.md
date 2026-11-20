# UrbanPulse NYC: Data Quality Report

Generated 2026-11-20T07:26:35+00:00 by `src/processing/validate.py` from the harmonized
TLC trip records: 2025-01 to 2025-12 (12 months); services: yellow, green, hvfhv.

## Summary

| Service |    Initial rows |       Removed |      Final rows |   Retained |
| ------- | --------------: | ------------: | --------------: | ---------: |
| yellow  |      48,722,602 |     1,520,145 |      47,202,457 |     96.88% |
| green   |         591,375 |        15,207 |         576,168 |     97.43% |
| hvfhv   |     243,589,684 |        53,053 |     243,536,631 |     99.98% |
| **all** | **292,903,661** | **1,588,405** | **291,315,256** | **99.46%** |

Reconciliation: 292,903,661 initial − 1,588,405 removed = 291,315,256 final → **PASS**

## Flex Fare offset records kept

Flex Fare trips (payment_type 0) whose fare_amount is negative are not
refunds: the fare only cancels the fixed surcharges and the upfront price is
settled outside the trip record. They pass every other rule as real trips,
so they are kept with fare_amount and total_amount set to NULL. Count them
in trip volumes; fare and total statistics skip them automatically.

| Service | Kept with NULL fare/total | % of final rows |
| ------- | ------------------------: | --------------: |
| yellow  |                 2,046,176 |           4.33% |
| green   |                         0 |           0.00% |
| hvfhv   |                         0 |           0.00% |
| **all** |             **2,046,176** |       **0.70%** |

## Rows removed per rule

Rules run in order; each removed row is counted under the first rule it
fails, so this column adds up to the total removed.

| Rule                       |        yellow |      green |      hvfhv |         Total | % of initial |
| -------------------------- | ------------: | ---------: | ---------: | ------------: | -----------: |
| 1. `missing_timestamp`     |             0 |          0 |          0 |             0 |        0.00% |
| 2. `missing_zone`          |       148,902 |      6,501 |      3,794 |       159,197 |        0.05% |
| 3. `outside_study_year`    |            29 |         20 |          0 |            49 |        0.00% |
| 4. `outside_source_month`  |           185 |        215 |          0 |           400 |        0.00% |
| 5. `dropoff_before_pickup` |         2,226 |      1,344 |     12,203 |        15,773 |        0.01% |
| 6. `non_positive_duration` |       537,095 |        161 |         27 |       537,283 |        0.18% |
| 7. `excessive_duration`    |        14,782 |      2,458 |        466 |        17,706 |        0.01% |
| 8. `invalid_distance`      |             0 |          0 |          0 |             0 |        0.00% |
| 9. `invalid_fare`          |       804,845 |      1,672 |     13,449 |       819,966 |        0.28% |
| 10. `extreme_distance`     |         2,567 |        205 |     22,226 |        24,998 |        0.01% |
| 11. `extreme_total`        |            31 |          0 |         15 |            46 |        0.00% |
| 12. `excessive_speed`      |         9,332 |      2,629 |        225 |        12,186 |        0.00% |
| 13. `duplicate_trip`       |           151 |          2 |        648 |           801 |        0.00% |
| **Total removed**          | **1,520,145** | **15,207** | **53,053** | **1,588,405** |    **0.54%** |

## Rows failing each rule in any order

Many bad records fail several rules. "Also caught earlier" counts rows that
fail this rule but were already removed by an earlier one.

| Rule                    | Failing rows | Removed here | Also caught earlier |
| ----------------------- | -----------: | -----------: | ------------------: |
| `missing_timestamp`     |            0 |            0 |                   0 |
| `missing_zone`          |      159,197 |      159,197 |                   0 |
| `outside_study_year`    |           50 |           49 |                   1 |
| `outside_source_month`  |          462 |          400 |                  62 |
| `dropoff_before_pickup` |       15,783 |       15,773 |                  10 |
| `non_positive_duration` |      560,445 |      537,283 |              23,162 |
| `excessive_duration`    |       17,856 |       17,706 |                 150 |
| `invalid_distance`      |            0 |            0 |                   0 |
| `invalid_fare`          |      821,776 |      819,966 |               1,810 |
| `extreme_distance`      |       25,476 |       24,998 |                 478 |
| `extreme_total`         |          634 |           46 |                 588 |
| `excessive_speed`       |       15,749 |       12,186 |               3,563 |
| `duplicate_trip`        |          801 |          801 |                   0 |

## Final rows by month (share retained)

| Month   |             yellow |           green |               hvfhv |
| ------- | -----------------: | --------------: | ------------------: |
| 2025-01 | 3,396,159 (97.72%) | 47,297 (97.87%) | 20,401,700 (99.98%) |
| 2025-02 | 3,502,193 (97.89%) | 45,232 (97.02%) | 19,337,597 (99.99%) |
| 2025-03 | 4,038,791 (97.43%) | 49,842 (96.71%) | 20,534,892 (99.99%) |
| 2025-04 | 3,848,452 (96.92%) | 50,503 (96.88%) | 19,752,129 (99.99%) |
| 2025-05 | 4,433,913 (96.56%) | 53,719 (96.97%) | 21,088,989 (99.99%) |
| 2025-06 | 4,165,975 (96.37%) | 47,803 (96.79%) | 19,864,658 (99.98%) |
| 2025-07 | 3,754,974 (96.31%) | 47,161 (97.83%) | 19,649,322 (99.98%) |
| 2025-08 | 3,438,054 (96.19%) | 45,187 (97.58%) | 19,267,283 (99.98%) |
| 2025-09 | 4,103,175 (96.52%) | 47,920 (98.01%) | 19,431,078 (99.98%) |
| 2025-10 | 4,278,344 (96.60%) | 48,372 (97.89%) | 21,304,446 (99.98%) |
| 2025-11 | 4,057,511 (97.04%) | 45,967 (97.99%) | 20,801,478 (99.92%) |
| 2025-12 | 4,184,916 (97.21%) | 47,165 (97.78%) | 22,103,059 (99.98%) |

## Rule definitions

1. **missing_timestamp** (Null keys): Pickup or dropoff timestamp is null.
2. **missing_zone** (Null keys): Pickup or dropoff zone is null, not in the TLC zone lookup or marked Unknown (zone 264).
3. **outside_study_year** (Timestamps): Pickup is outside the study window (2025-01-01 to 2026-01-01, exclusive).
4. **outside_source_month** (Timestamps): Pickup is outside the month of the TLC file that reported it.
5. **dropoff_before_pickup** (Timestamps): Dropoff is earlier than pickup.
6. **non_positive_duration** (Timestamps): Trip duration is zero or negative.
7. **excessive_duration** (Timestamps): Trip lasts longer than 360 minutes.
8. **invalid_distance** (Financial and distance): Trip distance is null or negative.
9. **invalid_fare** (Financial and distance): Fare or total amount is null or negative; Flex Fare offset records (payment_type 0, negative fare) are exempt and kept with both amounts set to NULL.
10. **extreme_distance** (Physical outliers): Trip distance exceeds 100 miles.
11. **extreme_total** (Physical outliers): Total amount exceeds $1,000.
12. **excessive_speed** (Physical outliers): Average speed exceeds 100 mph.
13. **duplicate_trip** (Duplicates): Repeats the trip key (pickup and dropoff time and zone) of a trip that passed every other rule; the first is kept.

Settings used:
- Thresholds: speed 100 mph, distance 100 miles, duration 360 minutes, total $1,000
- Valid zones: 265 IDs from `taxi_zone_lookup.csv`
- Duplicate key: pickup_datetime, dropoff_datetime, pickup_zone_id, dropoff_zone_id
