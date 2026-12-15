import requests


HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive?"


def get_historical_weather(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str
):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "pressure_msl,"
            "cloud_cover,"
            "wind_speed_10m,"
            "precipitation,"
            "weather_code"
        ),
        "timezone": "auto"
    }

    response = requests.get(
        HISTORICAL_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()