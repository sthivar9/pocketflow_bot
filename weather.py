from __future__ import annotations

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def describe_weather_code(code: int | None) -> str:
    if code is None:
        return "Unknown conditions"
    return WMO_WEATHER_CODES.get(code, f"Weather code {code}")


def fetch_weather(
    city: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 10.0,
) -> str:
    """Fetch current weather for a city using the free Open-Meteo API."""
    clean_city = city.strip()
    if not clean_city:
        raise ValueError("City name cannot be empty")

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout)

    try:
        geo_resp = active_client.get(
            GEOCODING_URL,
            params={"name": clean_city, "count": 1, "language": "en", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []
        if not results:
            raise ValueError(f"Could not find location '{clean_city}'")

        place = results[0]
        name = place.get("name") or clean_city
        country = place.get("country") or ""
        lat = place["latitude"]
        lon = place["longitude"]

        weather_resp = active_client.get(
            FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        )
        weather_resp.raise_for_status()
        current = weather_resp.json().get("current") or {}

        temp = current.get("temperature_2m")
        feels_like = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind = current.get("wind_speed_10m")
        condition = describe_weather_code(current.get("weather_code"))

        location_label = f"{name}, {country}" if country else name
        return (
            f"Weather in {location_label}: {condition}, {temp}°C "
            f"(feels like {feels_like}°C), humidity {humidity}%, wind {wind} km/h."
        )
    finally:
        if owns_client:
            active_client.close()
