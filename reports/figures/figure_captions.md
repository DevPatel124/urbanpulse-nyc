# Chapter 3 figures

**Figure 3.1** (`fig3_01_daily_volume.png`). Daily validated trips per service in 2025 (thin line: daily count; bold: centred 7-day mean). Dashed line: start of the MTA CBD congestion fee on 5 January 2025. Panels use separate y-scales.

**Figure 3.2** (`fig3_02_hourly_profile.png`). Share of each day type's trips by pickup hour, per service. Normalising to shares makes services of very different size comparable on one axis.

**Figure 3.3** (`fig3_03_weekday_hour_heatmap.png`). Average pickups per hour by weekday and hour of day, 2025 (total trips divided by the number of each weekday in the year). Each panel has its own colour scale.

**Figure 3.4** (`fig3_04_pickup_choropleth.png`). Average pickups per day by TLC taxi zone, 2025, on a log colour scale per service. Grey zones recorded no pickups for that service.

**Figure 3.5** (`fig3_05_dropoff_choropleth.png`). Average drop-offs per day by TLC taxi zone, 2025, on a log colour scale per service. Grey zones recorded no drop-offs.

**Figure 3.6** (`fig3_06_distributions.png`). Distributions of trip duration, distance and average speed (share of trips per fixed-width bin, computed in DuckDB over all validated trips). The share of trips beyond the plotted range is noted in each panel.

**Figure 3.7** (`fig3_07_speed_by_hour.png`). Distance-weighted average speed (total miles / total hours) by pickup hour, weekdays vs. weekends and federal holidays.

**Figure 3.8** (`fig3_08_fare_by_borough.png`). Average fare (meter or base passenger fare, before tips, tolls and surcharges) by pickup borough and service. Yellow Flex Fare offset records carry no fare and are excluded; cells with fewer than 1,000 trips are hidden.

**Figure 3.9** (`fig3_09_tip_by_hour.png`). Weekday tipping by pickup hour: tips as a percentage of fare and the share of trips with a tip. Yellow and Green use card payments only (cash tips are not recorded); HVFHV includes all in-app tips.

**Figure 3.10** (`fig3_10_cbd_fee_map.png`). Manhattan taxi zones shaded by the share of pickups (all services, 5 January to 31 December 2025) charged the CBD congestion fee. The outline marks the CBD zone set derived from the zone geometry at or south of 60th Street.

**Figure 3.11** (`fig3_11_cbd_monthly_speed.png`). Monthly distance-weighted speed by CBD trip segment for Yellow taxi and HVFHV trips. Descriptive only: the study covers 2025 alone, so seasonal effects cannot be separated from congestion pricing.

**Figure 3.12** (`fig3_12_cbd_launch.png`). Average speed by CBD segment on Thursday-Saturday 2-4 January (before the fee) vs. the same weekdays 9-25 January (after), with the change in trips per day. New Year's Day is excluded; the pre-fee days fall in the holiday week, so differences are descriptive, not causal.

**Figure 3.13** (`fig3_13_correlations.png`). Pearson correlations between numeric trip features per service, computed with DuckDB corr() over all validated trips (pairwise complete observations). Blank cells are undefined (for example, HVFHV records no passenger counts).
