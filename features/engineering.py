
import pandas as pd


WEATHER_CONDITIONS = {
    "Clear": [0],
    "Cloudy": [1, 2, 3],
    "Fog": [45, 48],
    "Drizzle": [51, 53, 55, 56, 57],
    "Rain": [61, 63, 65, 66, 67, 80, 81, 82],
    "Snow": [71, 73, 75, 77, 85, 86],
    "Thunderstorm": [95, 96, 99],
}


def weather_condition(code) -> str:
    """Convert WMO weather codes into readable categories."""

    if pd.isna(code):
        return "Unknown"

    try:
        code = int(code)
    except (TypeError, ValueError):
        return "Unknown"

    for condition, codes in WEATHER_CONDITIONS.items():
        if code in codes:
            return condition

    return "Unknown"


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time-based features and next-hour prediction targets."""

    required_columns = [
        "time",
        "temperature_2m",
        "weather_code",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns for feature engineering: {missing_columns}"
        )

    df = df.copy()

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce"
    )

    df = (
        df.dropna(subset=["time"])
        .sort_values("time")
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("No valid timestamps available.")

    if df["time"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps detected. "
            "Clean the dataset before feature engineering."
        )

    # Time-based features
    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    df["day_of_week"] = df["time"].dt.dayofweek

    # Current weather condition
    df["condition"] = df["weather_code"].apply(
        weather_condition
    )

    # Verify that the next observation is exactly one hour later.
    next_time_difference = (
        df["time"].shift(-1) - df["time"]
    )

    valid_next_hour = (
        next_time_difference == pd.Timedelta(hours=1)
    )

    # Regression target: next-hour temperature
    df["temperature_next_hour"] = (
        df["temperature_2m"]
        .shift(-1)
        .where(valid_next_hour)
    )

    # Classification target: next-hour weather condition
    df["condition_next_hour"] = (
        df["condition"]
        .shift(-1)
        .where(valid_next_hour)
    )

    # Remove rows without valid next-hour targets.
    df = df.dropna(
        subset=[
            "temperature_next_hour",
            "condition_next_hour",
        ]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid consecutive hourly observations were found."
        )

    return df
