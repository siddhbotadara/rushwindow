from pathlib import Path
import sys
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, TIMEZONE

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
SUN_URL = "https://archive-api.open-meteo.com/v1/archive"


def get_json(url, params):
    r = requests.get(url, params=params, timeout=60,
                     headers={"User-Agent": "RushWindow-StudentDataScienceProject/1.0"})
    r.raise_for_status()
    return r.json()


def main():
    index = pd.read_parquet(DATA_DIR / "file_index.parquet")
    meta = pd.read_parquet(DATA_DIR / "camera_metadata_clean.parquet")
    ts = pd.to_datetime(index["timestamp"], errors="coerce").dropna()
    start, end = ts.min().date().isoformat(), ts.max().date().isoformat()
    lat, lon = float(meta["latitude"].median()), float(meta["longitude"].median())
    status = []

    try:
        payload = get_json(AIR_URL, {
            "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            "hourly": "pm2_5,pm10,us_aqi", "timezone": TIMEZONE})
        air = pd.DataFrame(payload["hourly"]).rename(columns={"time": "timestamp_hour"})
        air["timestamp_hour"] = pd.to_datetime(air["timestamp_hour"])
        air.to_parquet(DATA_DIR / "air_quality_hourly.parquet", index=False)
        status.append({"source": "Open-Meteo Air Quality API", "endpoint": AIR_URL,
                       "status": "success", "records": len(air),
                       "notes": f"Hourly PM2.5/PM10/US AQI, {start} to {end}, city-grid context."})
        print(f"[OK] air quality: {len(air)} rows")
    except Exception as exc:
        status.append({"source": "Open-Meteo Air Quality API", "endpoint": AIR_URL,
                       "status": "failed", "records": 0, "notes": str(exc)[:300]})
        print(f"[FAILED] air quality: {exc}")

    try:
        payload = get_json(SUN_URL, {
            "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            "daily": "sunrise,sunset,precipitation_sum", "timezone": TIMEZONE})
        sun = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
        sun["sunrise"] = pd.to_datetime(sun["sunrise"])
        sun["sunset"] = pd.to_datetime(sun["sunset"])
        sun.to_parquet(DATA_DIR / "sun_times_daily.parquet", index=False)
        status.append({"source": "Open-Meteo daily sunrise/sunset", "endpoint": SUN_URL,
                       "status": "success", "records": len(sun),
                       "notes": "Used to separate true night from daytime low light."})
        print(f"[OK] sun times: {len(sun)} rows")
    except Exception as exc:
        status.append({"source": "Open-Meteo daily sunrise/sunset", "endpoint": SUN_URL,
                       "status": "failed", "records": 0, "notes": str(exc)[:300]})
        print(f"[FAILED] sun times: {exc}")

    path = DATA_DIR / "external_sources_status.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not old.empty:
        old = old[~old["source"].isin([s["source"] for s in status])]
    pd.concat([old, pd.DataFrame(status)], ignore_index=True).to_csv(path, index=False)
    print(f"Status updated: {path}")


if __name__ == "__main__":
    main()
