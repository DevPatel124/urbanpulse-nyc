# Yellow invalid_fare diagnostic

Generated 2026-11-20T07:30:57+00:00 by `python -m src.eda.diagnose_invalid_fare`.

Rule 9 (invalid_fare): fare_amount or total_amount NULL or negative.

## Summary

- 804,845 Yellow rows were first rejected by invalid_fare (1.652% of Yellow, 52.95% of Yellow rejections).
- Fare state: 799,897 negative (99.39%), 0 null (0.00%), 4,948 with a valid fare but a null/negative total (0.61%).
- Largest payment_type groups: Dispute 63.79%, Cash 23.7%, No charge 12.37%.
- Rejected Flex Fare rows (1): median fare 0.0, median total -4.75; 0.0% have total = tip + tolls + airport fee and 0.0% have fare = -(congestion surcharge + CBD fee + $1.50).
- Of 799,897 negative-fare rows, 89.44% share timestamps and zones with a positive-fare Yellow row and 89.44% carry its exact opposite fare (reversal records); 89.41% mirror a trip that is in the validated layer.
- 807,418 Yellow rows have an invalid fare in total: 804,845 reached rule 9 and 2,573 were removed first by an earlier rule.

## Schema check: `trips` view

Canonical order matches: True. Extra columns: month, year.

| position | column | type |
|---|---|---|
| 1 | service_type | VARCHAR |
| 2 | provider_id | VARCHAR |
| 3 | pickup_datetime | TIMESTAMP |
| 4 | dropoff_datetime | TIMESTAMP |
| 5 | pickup_zone_id | INTEGER |
| 6 | dropoff_zone_id | INTEGER |
| 7 | passenger_count | INTEGER |
| 8 | payment_type | INTEGER |
| 9 | trip_distance | DOUBLE |
| 10 | trip_duration_minutes | DOUBLE |
| 11 | fare_amount | DOUBLE |
| 12 | tip_amount | DOUBLE |
| 13 | tolls_amount | DOUBLE |
| 14 | congestion_surcharge | DOUBLE |
| 15 | cbd_congestion_fee | DOUBLE |
| 16 | airport_fee | DOUBLE |
| 17 | total_amount | DOUBLE |

## Fare state x total state

| fare_state | total_state | n_rows | pct |
|---|---|---|---|
| negative | negative | 799,896 | 99.39 |
| zero | negative | 4,948 | 0.61 |
| negative | positive | 1 | 0.00 |

## Breakdown by payment_type

| payment_type | payment_label | n_rows | pct | fare_null | fare_negative | total_null | total_negative | avg_fare | avg_total |
|---|---|---|---|---|---|---|---|---|---|
| 4 | Dispute | 513,447 | 63.79 | 0 | 513,317 | 0 | 513,446 | -24.10 | -30.29 |
| 2 | Cash | 190,728 | 23.70 | 0 | 185,959 | 0 | 190,728 | -24.48 | -30.68 |
| 3 | No charge | 99,549 | 12.37 | 0 | 99,510 | 0 | 99,549 | -22.01 | -27.82 |
| 1 | Credit card | 1,120 | 0.14 | 0 | 1,111 | 0 | 1,120 | -12.94 | -20.92 |
| 0 | Flex Fare trip | 1 | 0.00 | 0 | 0 | 0 | 1 | 0.00 | -4.75 |

## Rejection rate within each payment_type (all Yellow)

| payment_type | payment_label | n_all | n_invalid | pct_invalid |
|---|---|---|---|---|
| 0 | Flex Fare trip | 11,611,894 | 1 | 0.00 |
| 1 | Credit card | 31,054,000 | 1,120 | 0.00 |
| 2 | Cash | 4,654,345 | 190,728 | 4.10 |
| 3 | No charge | 308,147 | 99,549 | 32.31 |
| 4 | Dispute | 1,094,213 | 513,447 | 46.92 |
| 5 | Unknown | 3 | 0 | 0.00 |

## Breakdown by provider_id (VendorID)

| provider_id | n_rows | pct | fare_null | fare_negative |
|---|---|---|---|---|
| 2 | 804,845 | 100.00 | 0 | 799,897 |

## Breakdown by pickup month

| month | n_yellow | n_invalid | pct_invalid | fare_null | fare_negative |
|---|---|---|---|---|---|
| 1 | 3,475,234 | 59,499 | 1.71 | 0 | 59,182 |
| 2 | 3,577,542 | 55,046 | 1.54 | 0 | 54,659 |
| 3 | 4,145,229 | 68,525 | 1.65 | 0 | 68,119 |
| 4 | 3,970,568 | 72,447 | 1.82 | 0 | 72,150 |
| 5 | 4,591,844 | 77,983 | 1.70 | 0 | 77,448 |
| 6 | 4,322,949 | 73,787 | 1.71 | 0 | 73,296 |
| 7 | 3,898,971 | 76,265 | 1.96 | 0 | 75,980 |
| 8 | 3,574,080 | 77,385 | 2.17 | 0 | 77,140 |
| 9 | 4,251,019 | 78,333 | 1.84 | 0 | 77,954 |
| 10 | 4,428,708 | 68,312 | 1.54 | 0 | 67,904 |
| 11 | 4,181,432 | 48,505 | 1.16 | 0 | 48,015 |
| 12 | 4,304,997 | 48,758 | 1.13 | 0 | 48,050 |

## Trip profile by fare state

| fare_state | n_rows | median_distance | pct_zero_distance | median_duration_min | median_fare | median_total | pct_tip_negative | pct_cbd_fee_negative | pct_congestion_negative |
|---|---|---|---|---|---|---|---|---|---|
| negative | 799,897 | 1.48 | 6.77 | 11.32 | -13.50 | -18.95 | 0.21 | 63.21 | 78.88 |
| zero | 4,948 | 0.06 | 32.54 | 3.05 | 0.00 | -3.25 | 0.04 | 68.71 | 88.22 |

## Most frequent negative fare values

| fare_amount | n_rows | pct_of_negative |
|---|---|---|
| -3.00 | 57,531 | 7.19 |
| -70.00 | 51,960 | 6.50 |
| -7.20 | 27,988 | 3.50 |
| -7.90 | 27,822 | 3.48 |
| -8.60 | 27,613 | 3.45 |
| -9.30 | 27,421 | 3.43 |
| -6.50 | 26,744 | 3.34 |
| -10.00 | 26,553 | 3.32 |
| -10.70 | 25,115 | 3.14 |
| -11.40 | 23,940 | 2.99 |
| -5.80 | 23,842 | 2.98 |
| -12.10 | 22,508 | 2.81 |
| -12.80 | 20,649 | 2.58 |
| -5.10 | 20,291 | 2.54 |
| -13.50 | 19,418 | 2.43 |

## Rejected Flex Fare rows: most frequent amount combinations

| fare_amount | congestion_surcharge | cbd_congestion_fee | total_minus_tip_tolls_airport | n_rows | pct |
|---|---|---|---|---|---|
| 0.00 | NULL | -0.75 | -4.75 | 1 | 100.00 |

## Flex Fare accounting tests (rejected vs. validated)

| grp | n_rows | median_fare | median_total | median_tip | median_distance | median_duration_min | pct_total_is_passthrough | pct_fare_offsets_fixed | pct_congestion_null |
|---|---|---|---|---|---|---|---|---|---|
| rejected Flex Fare (invalid_fare) | 1 | 0.00 | -4.75 | 0.00 | 5.64 | 32.10 | 0.00 | 0.00 | 100.00 |
| validated Flex Fare | 11,600,469 | 18.83 | 23.50 | 0.00 | 2.52 | 16.40 | 0.01 | 0.00 | 100.00 |
| validated Credit card | 30,460,434 | 13.50 | 22.29 | 3.30 | 1.71 | 12.80 | 0.00 | 0.00 | 0.00 |

## Yellow provider x payment_type (all rows)

| provider_id | payment_type | payment_label | n_all | n_invalid | pct_invalid |
|---|---|---|---|---|---|
| 1 | 0 | Flex Fare trip | 1,579,612 | 0 | 0.00 |
| 1 | 1 | Credit card | 6,897,876 | 0 | 0.00 |
| 1 | 2 | Cash | 936,578 | 0 | 0.00 |
| 1 | 3 | No charge | 104,331 | 0 | 0.00 |
| 1 | 4 | Dispute | 68,473 | 0 | 0.00 |
| 1 | 5 | Unknown | 3 | 0 | 0.00 |
| 2 | 0 | Flex Fare trip | 10,008,300 | 1 | 0.00 |
| 2 | 1 | Credit card | 23,695,509 | 1,120 | 0.00 |
| 2 | 2 | Cash | 3,649,535 | 190,728 | 5.23 |
| 2 | 3 | No charge | 199,259 | 99,549 | 49.96 |
| 2 | 4 | Dispute | 1,023,243 | 513,447 | 50.18 |
| 6 | 0 | Flex Fare trip | 23,982 | 0 | 0.00 |
| 7 | 1 | Credit card | 460,615 | 0 | 0.00 |
| 7 | 2 | Cash | 68,232 | 0 | 0.00 |
| 7 | 3 | No charge | 4,557 | 0 | 0.00 |
| 7 | 4 | Dispute | 2,497 | 0 | 0.00 |

## All invalid-fare Yellow rows by first failing rule

| rejection_rule | n_rows | pct |
|---|---|---|
| invalid_fare | 804,845 | 99.68 |
| missing_zone | 1,874 | 0.23 |
| extreme_distance | 362 | 0.04 |
| excessive_duration | 107 | 0.01 |
| non_positive_duration | 103 | 0.01 |
| dropoff_before_pickup | 94 | 0.01 |
| excessive_speed | 21 | 0.00 |
| duplicate_trip | 10 | 0.00 |
| outside_source_month | 2 | 0.00 |

## Reversal (mirror) check

Keys: pickup_datetime, dropoff_datetime, pickup_zone_id, dropoff_zone_id; counterpart fare > 0.

| metric | rows | pct of negative-fare rows |
|---|---|---|
| n_negative_fare | 799,897 | NULL |
| same_trip_any | 715,441 | 89.44 |
| exact_reversal_any | 715,441 | 89.44 |
| same_trip_validated | 715,221 | 89.41 |
| exact_reversal_validated | 715,221 | 89.41 |

### Exact reversals by payment_type

| payment_type | payment_label | n_negative_fare | same_trip_any | exact_reversal_any | pct_exact_reversal |
|---|---|---|---|---|---|
| 4 | Dispute | 513,317 | 458,349 | 458,349 | 89.29 |
| 2 | Cash | 185,959 | 166,106 | 166,106 | 89.32 |
| 3 | No charge | 99,510 | 89,938 | 89,938 | 90.38 |
| 1 | Credit card | 1,111 | 1,048 | 1,048 | 94.33 |

## Timings (s)

schema 0.0, headline 0.03, state_matrix 0.01, by_payment_type 0.01, payment_rate 0.04, by_provider 0.0, by_month 0.12, amount_profile 0.04, top_negative_fares 0.01, flex_fare_components 0.01, flex_fare_identity 2.47, provider_payment 0.08, incidence_by_rule 0.01, mirror_check 3.23
