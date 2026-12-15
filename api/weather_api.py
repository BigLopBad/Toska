
from datetime import date

import requests


HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
    "weather_code",
]


def get_historical_weather(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timezone: str = "Asia/Tehran",
):
    """Retrieve historical hourly weather data from Open-Meteo."""

    try:
        latitude = float(latitude)
        longitude = float(longitude)

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Latitude and longitude must be numeric."
        ) from error

    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")

    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")

    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Dates must use YYYY-MM-DD format."
        ) from error

    if start > end:
        raise ValueError(
            "Start date cannot be later than end date."
        )

    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("A valid timezone must be provided.")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": timezone,
    }

    try:
        response = requests.get(
            HISTORICAL_URL,
            params=params,
            timeout=30,
        )

        response.raise_for_status()

        data = response.json()

    except requests.RequestException as error:
        raise RuntimeError(
            f"Open-Meteo request failed: {error}"
        ) from error

    except ValueError as error:
        raise RuntimeError(
            "Open-Meteo returned an invalid JSON response."
        ) from error

    if not isinstance(data, dict) or "hourly" not in data:
        reason = (
            data.get("reason", "Missing hourly data.")
            if isinstance(data, dict)
            else "Unexpected response format."
        )

        raise ValueError(
            f"Invalid Open-Meteo response: {reason}"
        )

    hourly = data["hourly"]

    missing_variables = [
        variable
        for variable in HOURLY_VARIABLES
        if variable not in hourly
    ]

    if missing_variables:
        raise ValueError(
            f"Missing weather variables: {missing_variables}"
        )

    lengths = {
        len(hourly[variable])
        for variable in ["time"] + HOURLY_VARIABLES
        if variable in hourly
    }

    if len(lengths) != 1:
        raise ValueError(
            "Open-Meteo returned inconsistent hourly data lengths."
        )

    return data
