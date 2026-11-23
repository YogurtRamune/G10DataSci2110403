from pathlib import Path

import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "100_cameras" / "cctv_info.csv"
OUTPUT_CSV = ROOT / "data" / "cctv_weather.csv"
CACHE_PATH = ROOT / "scraper" / ".cache"

URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2026-08-25"
END_DATE = "2026-08-31"
TIMEZONE = "Asia/Bangkok"
BATCH_SIZE = 20
PLACEHOLDER_LABEL = "connect BMAcctv"

WEATHER_COLUMNS = {
    "temperature_2m": "temperature_c",
    "rain": "rain_mm",
    "wind_speed_10m": "wind_speed_kmh",
    "wind_gusts_10m": "wind_gust_kmh",
}


def create_client():
    cache_session = requests_cache.CachedSession(str(CACHE_PATH), expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    return openmeteo_requests.Client(session=retry_session)


def clean_label(english, thai):
    label = english.replace(PLACEHOLDER_LABEL, pd.NA).fillna(thai)
    return label.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()


def load_cameras():
    cameras = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    return pd.DataFrame(
        {
            "camera_id": cameras["camera_id"],
            "location": clean_label(cameras["location_en"], cameras["location"]),
            "direction": clean_label(cameras["location_detail_en"], cameras["location_detail"]),
            "latitude": cameras["latitude"],
            "longitude": cameras["longitude"],
        }
    )


def fetch_batch(client, batch):
    params = {
        "latitude": batch["latitude"].tolist(),
        "longitude": batch["longitude"].tolist(),
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": list(WEATHER_COLUMNS),
        "timezone": TIMEZONE,
    }
    return client.weather_api(URL, params=params)


def to_rows(camera, response):
    hourly = response.Hourly()
    timestamps = pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left",
    ).tz_convert(TIMEZONE)

    rows = pd.DataFrame(
        {
            "camera_id": camera.camera_id,
            # "location": camera.location,
            # "direction": camera.direction,
            # "latitude": camera.latitude,
            # "longitude": camera.longitude,
            "date": timestamps.strftime("%Y-%m-%d"),
            "time": timestamps.strftime("%H:%M"),
        }
    )
    for index, column in enumerate(WEATHER_COLUMNS.values()):
        values = pd.Series(hourly.Variables(index).ValuesAsNumpy()).astype("float64")
        rows[column] = values.round(1)
    return rows


def main():
    client = create_client()
    cameras = load_cameras()
    tables = []

    for start in range(0, len(cameras), BATCH_SIZE):
        batch = cameras.iloc[start : start + BATCH_SIZE]
        responses = fetch_batch(client, batch)
        for camera, response in zip(batch.itertuples(index=False), responses):
            tables.append(to_rows(camera, response))
        print(f"Fetched {start + len(batch)}/{len(cameras)} cameras")

    weather = pd.concat(tables, ignore_index=True)
    weather = weather.sort_values(["camera_id", "date", "time"])
    weather.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(weather):,} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
