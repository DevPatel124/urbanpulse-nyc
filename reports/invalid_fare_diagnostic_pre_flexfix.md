# Yellow invalid_fare diagnostic

Generated 2026-11-20T06:56:43+00:00 by `python -m src.eda.diagnose_invalid_fare`.

Rule 9 (invalid_fare): fare_amount or total_amount NULL or negative.

## Summary

- 2,851,414 Yellow rows were first rejected by invalid_fare (5.852% of Yellow, 79.95% of Yellow rejections).
- Fare state: 2,846,466 negative (99.83%), 0 null (0.00%), 4,948 with a valid fare but a null/negative total (0.17%).
- Largest payment_type groups: Flex Fare trip 71.77%, Dispute 18.01%, Cash 6.69%.
- Rejected Flex Fare rows (2,046,570): median fare -4.75, median total 3.48; 0.0% have total = tip + tolls + airport fee and 9.4% have fare = -(congestion surcharge + CBD fee + $1.50).
- Of 2,846,466 negative-fare rows, 25.13% share timestamps and zones with a positive-fare Yellow row and 25.13% carry its exact opposite fare (reversal records); 25.13% mirror a trip that is in the validated layer.
- 2,853,594 Yellow rows have an invalid fare in total: 2,851,414 reached rule 9 and 2,180 were removed first by an earlier rule.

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
| negative | positive | 1,879,420 | 65.91 |
| negative | negative | 967,046 | 33.91 |
| zero | negative | 4,948 | 0.17 |

## Breakdown by payment_type

| payment_type | payment_label | n_rows | pct | fare_null | fare_negative | total_null | total_negative | avg_fare | avg_total |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Flex Fare trip | 2,046,570 | 71.77 | 0 | 2,046,569 | 0 | 167,151 | -4.33 | 3.67 |
| 4 | Dispute | 513,447 | 18.01 | 0 | 513,317 | 0 | 513,446 | -24.10 | -30.29 |
| 2 | Cash | 190,728 | 6.69 | 0 | 185,959 | 0 | 190,728 | -24.48 | -30.68 |
| 3 | No charge | 99,549 | 3.49 | 0 | 99,510 | 0 | 99,549 | -22.01 | -27.82 |
| 1 | Credit card | 1,120 | 0.04 | 0 | 1,111 | 0 | 1,120 | -12.94 | -20.92 |

## Rejection rate within each payment_type (all Yellow)

| payment_type | payment_label | n_all | n_invalid | pct_invalid |
|---|---|---|---|---|
| 0 | Flex Fare trip | 11,611,894 | 2,046,570 | 17.62 |
| 1 | Credit card | 31,054,000 | 1,120 | 0.00 |
| 2 | Cash | 4,654,345 | 190,728 | 4.10 |
| 3 | No charge | 308,147 | 99,549 | 32.31 |
| 4 | Dispute | 1,094,213 | 513,447 | 46.92 |
| 5 | Unknown | 3 | 0 | 0.00 |

## Breakdown by provider_id (VendorID)

| provider_id | n_rows | pct | fare_null | fare_negative |
|---|---|---|---|---|
| 2 | 2,851,414 | 100.00 | 0 | 2,846,466 |

## Breakdown by pickup month

| month | n_yellow | n_invalid | pct_invalid | fare_null | fare_negative |
|---|---|---|---|---|---|
| 1 | 3,475,234 | 144,299 | 4.15 | 0 | 143,982 |
| 2 | 3,577,542 | 182,879 | 5.11 | 0 | 182,492 |
| 3 | 4,145,229 | 208,946 | 5.04 | 0 | 208,540 |
| 4 | 3,970,568 | 186,835 | 4.71 | 0 | 186,538 |
| 5 | 4,591,844 | 325,578 | 7.09 | 0 | 325,043 |
| 6 | 4,322,949 | 275,849 | 6.38 | 0 | 275,358 |
| 7 | 3,898,971 | 247,171 | 6.34 | 0 | 246,886 |
| 8 | 3,574,080 | 261,238 | 7.31 | 0 | 260,993 |
| 9 | 4,251,019 | 252,921 | 5.95 | 0 | 252,542 |
| 10 | 4,428,708 | 321,551 | 7.26 | 0 | 321,143 |
| 11 | 4,181,432 | 395,354 | 9.45 | 0 | 394,864 |
| 12 | 4,304,997 | 48,793 | 1.13 | 0 | 48,085 |

## Trip profile by fare state

| fare_state | n_rows | median_distance | pct_zero_distance | median_duration_min | median_fare | median_total | pct_tip_negative | pct_cbd_fee_negative | pct_congestion_negative |
|---|---|---|---|---|---|---|---|---|---|
| negative | 2,846,466 | 2.25 | 8.60 | 15.38 | -4.75 | 2.64 | 0.06 | 17.77 | 22.17 |
| zero | 4,948 | 0.06 | 32.54 | 3.05 | 0.00 | -3.25 | 0.04 | 68.71 | 88.22 |

## Most frequent negative fare values

| fare_amount | n_rows | pct_of_negative |
|---|---|---|
| -4.75 | 1,048,363 | 36.83 |
| -1.50 | 192,075 | 6.75 |
| -4.00 | 159,335 | 5.60 |
| -3.00 | 58,296 | 2.05 |
| -70.00 | 51,960 | 1.83 |
| -11.69 | 29,598 | 1.04 |
| -7.20 | 28,197 | 0.99 |
| -7.90 | 27,998 | 0.98 |
| -8.60 | 27,742 | 0.97 |
| -9.30 | 27,545 | 0.97 |
| -6.50 | 27,018 | 0.95 |
| -10.00 | 26,671 | 0.94 |
| -10.70 | 25,222 | 0.89 |
| -5.80 | 24,334 | 0.85 |
| -11.40 | 24,015 | 0.84 |

## Rejected Flex Fare rows: most frequent amount combinations

| fare_amount | congestion_surcharge | cbd_congestion_fee | total_minus_tip_tolls_airport | n_rows | pct |
|---|---|---|---|---|---|
| -4.75 | NULL | 0.75 | 3.00 | 87,850 | 4.29 |
| -4.75 | NULL | 0.75 | 1.00 | 66,630 | 3.26 |
| -4.75 | NULL | 0.75 | 5.00 | 47,300 | 2.31 |
| -1.50 | NULL | 0.00 | 3.00 | 35,367 | 1.73 |
| -1.50 | NULL | 0.00 | 1.00 | 28,960 | 1.42 |
| -4.00 | NULL | 0.00 | 3.00 | 28,651 | 1.40 |
| -4.75 | NULL | 0.75 | 2.00 | 23,355 | 1.14 |
| -4.00 | NULL | 0.00 | 1.00 | 21,645 | 1.06 |
| -1.50 | NULL | 0.00 | 5.00 | 16,022 | 0.78 |
| -4.75 | NULL | 0.75 | 4.00 | 13,298 | 0.65 |
| -4.00 | NULL | 0.00 | 5.00 | 12,467 | 0.61 |
| -1.50 | NULL | 0.00 | 2.00 | 7,813 | 0.38 |
| -4.75 | NULL | 0.75 | 10.00 | 7,714 | 0.38 |
| -4.75 | NULL | 0.75 | 6.00 | 6,542 | 0.32 |
| -4.00 | NULL | 0.00 | 2.00 | 5,486 | 0.27 |

## Flex Fare accounting tests (rejected vs. validated)

| grp | n_rows | median_fare | median_total | median_tip | median_distance | median_duration_min | pct_total_is_passthrough | pct_fare_offsets_fixed | pct_congestion_null |
|---|---|---|---|---|---|---|---|---|---|
| rejected Flex Fare (invalid_fare) | 2,046,570 | -4.75 | 3.48 | 0.00 | 2.52 | 16.50 | 0.00 | 9.40 | 100.00 |
| validated Flex Fare | 9,554,296 | 18.83 | 23.50 | 0.00 | 2.51 | 16.30 | 0.01 | 0.00 | 100.00 |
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
| 2 | 0 | Flex Fare trip | 10,008,300 | 2,046,570 | 20.45 |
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
| invalid_fare | 2,851,414 | 99.92 |
| missing_zone | 1,874 | 0.07 |
| excessive_duration | 107 | 0.00 |
| non_positive_duration | 103 | 0.00 |
| dropoff_before_pickup | 94 | 0.00 |
| outside_source_month | 2 | 0.00 |

## Reversal (mirror) check

Keys: pickup_datetime, dropoff_datetime, pickup_zone_id, dropoff_zone_id; counterpart fare > 0.

| metric | rows | pct of negative-fare rows |
|---|---|---|
| n_negative_fare | 2,846,466 | NULL |
| same_trip_any | 715,450 | 25.13 |
| exact_reversal_any | 715,441 | 25.13 |
| same_trip_validated | 715,230 | 25.13 |
| exact_reversal_validated | 715,221 | 25.13 |

### Exact reversals by payment_type

| payment_type | payment_label | n_negative_fare | same_trip_any | exact_reversal_any | pct_exact_reversal |
|---|---|---|---|---|---|
| 0 | Flex Fare trip | 2,046,569 | 9 | 0 | 0.00 |
| 4 | Dispute | 513,317 | 458,349 | 458,349 | 89.29 |
| 2 | Cash | 185,959 | 166,106 | 166,106 | 89.32 |
| 3 | No charge | 99,510 | 89,938 | 89,938 | 90.38 |
| 1 | Credit card | 1,111 | 1,048 | 1,048 | 94.33 |

## Timings (s)

schema 0.0, headline 0.03, state_matrix 0.01, by_payment_type 0.01, payment_rate 0.05, by_provider 0.01, by_month 0.13, amount_profile 0.14, top_negative_fares 0.01, flex_fare_components 0.03, flex_fare_identity 2.86, provider_payment 0.1, incidence_by_rule 0.02, mirror_check 4.64
