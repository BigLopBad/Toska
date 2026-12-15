
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
    "weather_code",
]

NUMERIC_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
    "weather_code",
]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load and validate hourly weather data."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce"
    )

    invalid_times = df["time"].isna().sum()

    if invalid_times:
        print(f"Removing {invalid_times} rows with invalid timestamps.")

        df = df.dropna(subset=["time"])

    if df.empty:
        raise ValueError("Dataset is empty after timestamp validation.")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove completely duplicated records.
    df = df.drop_duplicates()

    # Conflicting records at the same timestamp must be investigated.
    duplicate_times = df["time"].duplicated(keep=False)

    if duplicate_times.any():
        duplicate_count = int(duplicate_times.sum())

        raise ValueError(
            f"Found {duplicate_count} records with duplicate timestamps. "
            "Resolve duplicate timestamps before training."
        )

    df = (
        df.sort_values("time")
        .reset_index(drop=True)
    )

    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print a concise data quality report."""

    print("\n--- Dataset Overview ---")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n--- Duplicate Rows ---")
    print(df.duplicated().sum())

    print("\n--- Time Range ---")

    if "time" in df.columns and not df.empty:
        print(f"Start: {df['time'].min()}")
        print(f"End:   {df['time'].max()}")

    print("\n--- Numerical Statistics ---")
    print(df.describe())
