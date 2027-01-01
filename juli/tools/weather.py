from __future__ import annotations

import httpx

from juli.cache import get_cache, ttl_minutes_from_env
from juli.time_utils import format_timezone_label, get_local_now
from juli.tools.http_pool import get_http_client
from juli.tools.registry import ToolContext, ToolRegistry, ToolResult, ToolSpec
from juli.tools.security import make_http_timeout

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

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


def _describe_aqi(us_aqi: int | float | None) -> str:
    if us_aqi is None:
        return "N/A"
    val = int(round(us_aqi))
    if val <= 50:
        label = "Good"
    elif val <= 100:
        label = "Moderate"
    elif val <= 150:
        label = "Unhealthy for sensitive groups"
    elif val <= 200:
        label = "Unhealthy"
    elif val <= 300:
        label = "Very unhealthy"
    else:
        label = "Hazardous"
    return f"{val} ({label})"


def fetch_weather(
    city: str,
    *,
    client: httpx.Client | None = None,
    include_forecast: bool = True,
    forecast_days: int = 3,
    timeout: httpx.Timeout | float | None = None,
) -> str:
    """Fetch current weather, multi-day forecast, UV, and air quality via Open-Meteo."""
    clean_city = city.strip()
    if not clean_city:
        raise ValueError("City name cannot be empty")

    active_timeout = timeout if timeout is not None else make_http_timeout(connect=5.0, read=10.0)
    active_client = client or get_http_client(timeout=active_timeout)

    cache = get_cache("weather")
    ttl = ttl_minutes_from_env("WEATHER_CACHE_TTL_MINUTES", 30)
    # Only cache pool-driven calls (no injected client, caching enabled) so tests stay isolated.
    cache_key = (clean_city.lower(), include_forecast, max(1, min(forecast_days, 7)))
    if client is None and ttl > 0:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    try:
        geo_resp = active_client.get(
            GEOCODING_URL,
            params={"name": clean_city, "count": 1, "language": "en", "format": "json"},
        )
        geo_resp.raise_for_status()
        results = (geo_resp.json().get("results")) or []
        if not results:
            raise ValueError(f"Could not find location '{clean_city}'")

        place = results[0]
        name = place.get("name") or clean_city
        country = place.get("country") or ""
        lat = place["latitude"]
        lon = place["longitude"]

        weather_params: dict[str, str | int | float] = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "timezone": "auto",
        }
        if include_forecast:
            weather_params["daily"] = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max"
            weather_params["forecast_days"] = max(1, min(forecast_days, 7))

        weather_resp = active_client.get(FORECAST_URL, params=weather_params)
        weather_resp.raise_for_status()
        payload = weather_resp.json()
        current = payload.get("current") or {}

        temp = current.get("temperature_2m")
        feels_like = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        wind = current.get("wind_speed_10m")
        condition = describe_weather_code(current.get("weather_code"))

        location_label = f"{name}, {country}" if country else name
        lines = [
            f"Weather in {location_label}: {condition}, {temp}°C "
            f"(feels like {feels_like}°C), humidity {humidity}%, wind {wind} km/h."
        ]

        if include_forecast:
            daily = payload.get("daily") or {}
            dates = daily.get("time") or []
            highs = daily.get("temperature_2m_max") or []
            lows = daily.get("temperature_2m_min") or []
            rain_probs = daily.get("precipitation_probability_max") or []
            uv_max = daily.get("uv_index_max") or []
            codes = daily.get("weather_code") or []

            if dates:
                if uv_max and uv_max[0] is not None:
                    lines.append(f"Today's max UV index: {uv_max[0]}.")
                forecast_lines = ["Forecast:"]
                for i, day in enumerate(dates[:forecast_days]):
                    cond = describe_weather_code(codes[i] if i < len(codes) else None)
                    hi = highs[i] if i < len(highs) else "?"
                    lo = lows[i] if i < len(lows) else "?"
                    rain = rain_probs[i] if i < len(rain_probs) and rain_probs[i] is not None else 0
                    forecast_lines.append(f"- {day}: {cond}, {lo}°C–{hi}°C, rain {rain}%")
                lines.append("\n".join(forecast_lines))

            try:
                aq_resp = active_client.get(
                    AIR_QUALITY_URL,
                    params={"latitude": lat, "longitude": lon, "current": "us_aqi,pm2_5"},
                )
                aq_resp.raise_for_status()
                aq_current = aq_resp.json().get("current") or {}
                us_aqi = aq_current.get("us_aqi")
                pm25 = aq_current.get("pm2_5")
                if us_aqi is not None or pm25 is not None:
                    lines.append(f"Air Quality: US AQI {_describe_aqi(us_aqi)}, PM2.5 {pm25} µg/m³.")
            except Exception:
                # Air quality is supplementary; keep core weather report intact.
                pass

        report = "\n".join(lines)
        if client is None and ttl > 0:
            cache.set(cache_key, report, ttl_seconds=ttl)
        return report
    finally:
        # Shared per-thread client is owned by the pool; nothing to close here.
        pass


def _handle_get_weather(ctx: ToolContext, args: dict) -> ToolResult:
    city = str(args.get("city") or ctx.city).strip()
    days = int(args.get("days") or 3)
    report = fetch_weather(city, include_forecast=True, forecast_days=days)
    return ToolResult(ok=True, output=report)


def _handle_get_local_time(ctx: ToolContext, args: dict) -> ToolResult:
    tz_arg = str(args.get("timezone") or ctx.timezone).strip()
    now = get_local_now(tz_arg)
    label = format_timezone_label(tz_arg)
    return ToolResult(
        ok=True,
        output=f"Local time ({label}): {now.strftime('%A, %B %d, %Y at %I:%M %p')} {label}",
    )


def register_weather_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="get_weather",
            description="Get current weather, multi-day forecast (high/low, rain chance), UV index, and air quality for a city.",
            parameters={"city": "string (optional, defaults to user's saved city)", "days": "int (optional, 1-7, default 3)"},
            handler=_handle_get_weather,
            status_label="🌤️ Checking weather & air quality...",
        )
    )
    registry.register(
        ToolSpec(
            name="get_local_time",
            description="Get the current date and time (uses IST for Asia/Kolkata).",
            parameters={"timezone": "string (optional IANA timezone, defaults to user's timezone)"},
            handler=_handle_get_local_time,
            status_label="🕒 Checking the time...",
        )
    )
