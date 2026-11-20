"""Fetch Bay Wheels station information and Bay Area hourly weather data."""

import argparse
import csv
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


STATION_INFORMATION_URL = (
    "https://gbfs.lyft.com/gbfs/2.3/bay/en/station_information.json"
)
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

WEATHER_LOCATIONS = (
    ("Berkeley", 37.8715, -122.2730),
    ("San Francisco", 37.7749, -122.4194),
    ("San Jose", 37.3382, -121.8863),
)
WEATHER_VARIABLES = ("temperature_2m", "precipitation", "wind_speed_10m")
START_DATE = "2026-01-01"
END_DATE = "2026-10-31"


def fetch_json(url: str, params: dict[str, str] | None = None) -> object:
    """Fetch and decode a JSON response."""
    request_url = url
    if params:
        request_url = f"{url}?{urlencode(params)}"

    request = Request(request_url, headers={"User-Agent": "baywheels-demand-prediction"})
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not fetch {request_url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Response from {request_url} was not valid JSON") from exc


def fetch_station_information(output_path: Path) -> None:
    """Download the current Bay Wheels station information JSON."""
    station_information = fetch_json(STATION_INFORMATION_URL)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(station_information, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def fetch_weather(output_path: Path) -> None:
    """Download hourly weather for the Bay Area locations into one CSV."""
    latitudes = ",".join(str(latitude) for _, latitude, _ in WEATHER_LOCATIONS)
    longitudes = ",".join(str(longitude) for _, _, longitude in WEATHER_LOCATIONS)
    weather_data = fetch_json(
        OPEN_METEO_ARCHIVE_URL,
        {
            "latitude": latitudes,
            "longitude": longitudes,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": ",".join(WEATHER_VARIABLES),
            "timezone": "America/Los_Angeles",
        },
    )

    if not isinstance(weather_data, list):
        weather_data = [weather_data]
    if len(weather_data) != len(WEATHER_LOCATIONS):
        raise RuntimeError(
            "Open-Meteo returned an unexpected number of location responses"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["location", "datetime", *WEATHER_VARIABLES]
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for (location_name, _, _), location_data in zip(
            WEATHER_LOCATIONS, weather_data
        ):
            hourly = location_data.get("hourly")
            if not isinstance(hourly, dict):
                raise RuntimeError(f"Open-Meteo response has no hourly data for {location_name}")

            timestamps = hourly.get("time", [])
            values = [hourly.get(variable, []) for variable in WEATHER_VARIABLES]
            if any(len(series) != len(timestamps) for series in values):
                raise RuntimeError(f"Hourly weather series lengths differ for {location_name}")

            for index, timestamp in enumerate(timestamps):
                writer.writerow(
                    {
                        "location": location_name,
                        "datetime": timestamp,
                        **{
                            variable: series[index]
                            for variable, series in zip(WEATHER_VARIABLES, values)
                        },
                    }
                )


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    project_root = Path(__file__).resolve().parents[1]
    default_external_dir = project_root / "data" / "external"
    parser = argparse.ArgumentParser(
        description="Fetch Bay Wheels station information and hourly weather data."
    )
    parser.add_argument(
        "--station-output",
        type=Path,
        default=default_external_dir / "station_information.json",
        help="Output path for station information JSON.",
    )
    parser.add_argument(
        "--weather-output",
        type=Path,
        default=default_external_dir / "weather_hourly_2026.csv",
        help="Output path for hourly weather CSV.",
    )
    return parser.parse_args()


def main() -> int:
    """Fetch both external datasets."""
    args = parse_args()
    fetch_station_information(args.station_output)
    fetch_weather(args.weather_output)
    print(f"Saved station information to {args.station_output}")
    print(f"Saved hourly weather to {args.weather_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)