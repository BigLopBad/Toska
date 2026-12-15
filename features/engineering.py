import pandas as pd


def weather_condition(code):
    if code == 0:
        return "Clear"

    elif code in [1, 2, 3]:
        return "Cloudy"

    elif code in [45, 48]:
        return "Fog"

    elif code in [51, 53, 55, 56, 57,
                  61, 63, 65, 66, 67,
                  80, 81, 82]:
        return "Rain"

    elif code in [71, 73, 75, 77, 85, 86]:
        return "Snow"

    elif code in [95, 96, 99]:
        return "Storm"

    return "Unknown"


def create_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    df["day_of_week"] = df["time"].dt.dayofweek

    # Regression target
    df["temperature_next_hour"] = (
        df["temperature_2m"].shift(-1)
    )

    # Classification target
    df["condition"] = df["weather_code"].apply(weather_condition)

    # Future weather condition
    df["condition_next_hour"] = (
        df["condition"].shift(-1)
    )

    df = df.dropna(
        subset=[
            "temperature_next_hour",
            "condition_next_hour"
        ]
    )

    return df