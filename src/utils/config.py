"""Study window and dataset scope for UrbanPulse NYC.

Study window: calendar year 2025 (Jan-Dec), the first full year of
MTA congestion pricing (Congestion Relief Zone fee began Jan 5, 2025).
"""
import os
from datetime import date

TLC_BASE_URL = os.getenv("TLC_BASE_URL", "https://d37ci6vzurychx.cloudfront.net")

STUDY_START = date(2025, 1, 1)
STUDY_END = date(2025, 12, 1)

DATASETS = {
    "yellow": {"prefix": "yellow_tripdata", "pickup_col": "tpep_pickup_datetime"},
    "green": {"prefix": "green_tripdata", "pickup_col": "lpep_pickup_datetime"},
    "fhvhv": {"prefix": "fhvhv_tripdata", "pickup_col": "pickup_datetime"},
}

ZONE_LOOKUP_URL = f"{TLC_BASE_URL}/misc/taxi_zone_lookup.csv"
ZONE_SHAPEFILE_URL = f"{TLC_BASE_URL}/misc/taxi_zones.zip"


def study_months() -> list[str]:
    """Return months in the study window as 'YYYY-MM' strings."""
    months = []
    y, m = STUDY_START.year, STUDY_START.month
    while (y, m) <= (STUDY_END.year, STUDY_END.month):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def trip_url(dataset: str, month: str) -> str:
    """Return the TLC Parquet URL for a dataset and 'YYYY-MM' month."""
    prefix = DATASETS[dataset]["prefix"]
    return f"{TLC_BASE_URL}/trip-data/{prefix}_{month}.parquet"
