from pathlib import Path
import sys
import time
import math
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, TIMEZONE

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
THAI_HOLIDAYS_JSON = (
    "https://raw.githubusercontent.com/ppraserts/thailand-open-data/main/"
    "data/thai-public-holidays/{year}.json"
)
HOLIDAY_SOURCE_NAME = "Thailand Open Data public holidays JSON (DGA/Cabinet-sourced)"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "RushWindow-StudentDataScienceProject/1.0 (Bangkok CCTV analysis)"})


def request_json(url, *, params=None, data=None, timeout=90, retries=2):
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = SESSION.get(url, params=params, timeout=timeout) if data is None else SESSION.post(url, data=data, timeout=timeout)
            response.raise_for_status()
            try:
                return response.json()
            except ValueError as exc:
                preview = response.text[:180].replace("\n", " ")
                raise RuntimeError(
                    f"Non-JSON response (HTTP {response.status_code}, "
                    f"Content-Type={response.headers.get('Content-Type')!r}, "
                    f"body preview={preview!r})"
                ) from exc
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Request failed for {url}: {last_error}")


def save_parquet(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def collect_weather(index: pd.DataFrame, metadata: pd.DataFrame):
    timed = index["timestamp"].dropna()
    if timed.empty:
        raise RuntimeError("No timestamps available; cannot request historical weather for the image period.")
    start_date = timed.min().date().isoformat()
    end_date = timed.max().date().isoformat()
    lat = float(metadata["latitude"].median())
    lon = float(metadata["longitude"].median())
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        "timezone": TIMEZONE,
    }
    payload = request_json(WEATHER_URL, params=params, timeout=90)
    hourly = payload.get("hourly", {})
    if "time" not in hourly:
        raise RuntimeError(f"Weather API returned no hourly time series: {payload}")
    weather = pd.DataFrame(hourly).rename(columns={"time": "timestamp_hour"})
    weather["timestamp_hour"] = pd.to_datetime(weather["timestamp_hour"], errors="coerce")
    weather["source"] = "Open-Meteo Historical Weather API"
    save_parquet(weather, DATA_DIR / "weather_hourly.parquet")
    return {
        "source": "Open-Meteo Historical Weather API",
        "endpoint": WEATHER_URL,
        "status": "success",
        "records": len(weather),
        "notes": f"Bangkok city-centre/median camera coordinate {lat:.5f},{lon:.5f}; {start_date} to {end_date}; hourly grid context, not street-level weather.",
    }


def collect_osm(metadata: pd.DataFrame):

    clauses = []
    for row in metadata.itertuples(index=False):
        clauses.append(
            f'way(around:120,{float(row.latitude):.6f},{float(row.longitude):.6f})["highway"];'
        )
    query = "[out:json][timeout:90];\n(" + "\n".join(clauses) + "\n);\nout geom;"
    last_error = None
    payload = None
    endpoint_used = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            payload = request_json(endpoint, data={"data": query}, timeout=120, retries=1)
            endpoint_used = endpoint
            break
        except Exception as exc:
            last_error = exc
    if payload is None:
        raise RuntimeError(f"All Overpass endpoints failed: {last_error}")

    roads = []
    for element in payload.get("elements", []):
        tags = element.get("tags", {})
        geometry = element.get("geometry", [])
        if not geometry:
            continue
        roads.append({
            "osm_way_id": element.get("id"),
            "road_name": tags.get("name"),
            "highway_type": tags.get("highway"),
            "lanes_tag": tags.get("lanes"),
            "width_tag": tags.get("width"),
            "maxspeed_tag": tags.get("maxspeed"),
            "surface_tag": tags.get("surface"),
            "geometry": geometry,
        })
    if not roads:
        raise RuntimeError("Overpass returned no nearby highway ways with geometry for the CCTV cameras.")

    def point_to_segment_distance_m(camera_lat, camera_lon, a, b):
 
        scale_x = 111320.0 * math.cos(math.radians(camera_lat))
        scale_y = 110540.0
        ax = (float(a["lon"]) - camera_lon) * scale_x
        ay = (float(a["lat"]) - camera_lat) * scale_y
        bx = (float(b["lon"]) - camera_lon) * scale_x
        by = (float(b["lat"]) - camera_lat) * scale_y
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom == 0:
            return math.hypot(ax, ay)
        t = max(0.0, min(1.0, -(ax * dx + ay * dy) / denom))
        return math.hypot(ax + t * dx, ay + t * dy)

    def distance_to_way(camera_lat, camera_lon, geometry):
        if len(geometry) == 1:
            return point_to_segment_distance_m(camera_lat, camera_lon, geometry[0], geometry[0])
        return min(
            point_to_segment_distance_m(camera_lat, camera_lon, geometry[i], geometry[i + 1])
            for i in range(len(geometry) - 1)
        )


    compact_roads = [{k: v for k, v in road.items() if k != "geometry"} for road in roads]
    roads_df = pd.DataFrame(compact_roads).drop_duplicates(subset=["osm_way_id"])
    save_parquet(roads_df, DATA_DIR / "osm_roads.parquet")

    matches = []
    for camera in metadata.itertuples(index=False):
        candidates = []
        for road in roads:
            distance = distance_to_way(float(camera.latitude), float(camera.longitude), road["geometry"])
            if distance <= 150:
                candidates.append((distance, road))
        if candidates:
            distance, best = min(candidates, key=lambda item: item[0])
        else:
            distance, best = None, None

        lanes_raw = best.get("lanes_tag") if best else None
        lanes_number = None
        if pd.notna(lanes_raw):
            import re
            lane_match = re.search(r"\d+(?:\.\d+)?", str(lanes_raw))
            if lane_match:
                lanes_number = float(lane_match.group())
        width_raw = best.get("width_tag") if best else None
        width_number = None
        if pd.notna(width_raw):
            import re
            width_match = re.search(r"\d+(?:\.\d+)?", str(width_raw))
            if width_match:
                width_number = float(width_match.group())
                if "ft" in str(width_raw).lower():
                    width_number *= 0.3048
        if best is None:
            context = "No nearby mapped road within 150 m"
        elif lanes_number is None:
            context = "Nearby road found; lane count not mapped"
        elif lanes_number <= 2:
            context = "Nearby OSM road tagged with 1-2 lanes (context only)"
        else:
            context = "Nearby OSM road tagged with 3+ lanes (context only)"
        matches.append({
            "camera_id": int(camera.camera_id),
            "nearest_osm_way_id": best.get("osm_way_id") if best else None,
            "nearest_road_name": best.get("road_name") if best else None,
            "nearest_highway_type": best.get("highway_type") if best else None,
            "nearest_lanes_tag": lanes_raw,
            "nearest_lanes_numeric": lanes_number,
            "nearest_width_tag": width_raw,
            "nearest_width_m_approx": width_number,
            "nearest_maxspeed_tag": best.get("maxspeed_tag") if best else None,
            "nearest_surface_tag": best.get("surface_tag") if best else None,
            "nearest_road_distance_m": distance,
            "road_context_label": context,
        })
    camera_context = pd.DataFrame(matches)
    save_parquet(camera_context, DATA_DIR / "camera_road_context.parquet")
    return {
        "source": "OpenStreetMap Overpass API",
        "endpoint": endpoint_used,
        "status": "success",
        "records": len(roads_df),
        "notes": f"Fetched {len(roads_df)} unique road ways near camera points; nearest polyline-segment match within 150 m. Lane/width tags may be absent; matching is approximate.",
    }


def collect_holidays(index: pd.DataFrame):
    """Fetch Thailand public-holiday JSON for each year represented in the CCTV data.

    The JSON is hosted in a public GitHub repository whose README attributes the
    holiday data to DGA / Cabinet resolutions and the Royal Gazette. It is a
    community-maintained mirror, not a government-operated API.
    """
    timed = pd.to_datetime(index["timestamp"], errors="coerce").dropna()
    if timed.empty:
        raise RuntimeError("No timestamps available; cannot identify holiday years.")

    years = sorted(timed.dt.year.unique().tolist())
    rows = []
    endpoints_used = []

    for year in years:
        url = THAI_HOLIDAYS_JSON.format(year=year)
        payload = request_json(url, timeout=45, retries=2)

        if not isinstance(payload, dict):
            raise RuntimeError(f"Holiday source returned an unexpected JSON structure for {year}.")
        payload_year = payload.get("year")
        holiday_items = payload.get("holidays")
        if payload_year is not None and int(payload_year) != int(year):
            raise RuntimeError(
                f"Holiday file year mismatch: requested {year}, received {payload_year}."
            )
        if not isinstance(holiday_items, list) or not holiday_items:
            raise RuntimeError(f"Holiday source returned no holiday records for {year}.")

        endpoints_used.append(url)
        for item in holiday_items:
            holiday_date = pd.to_datetime(item.get("date"), errors="coerce")
            if pd.isna(holiday_date):
                continue
            rows.append({
                "date": holiday_date,
                "holiday_name": item.get("name_en") or item.get("name_th"),
                "holiday_name_th": item.get("name_th"),
                "country_code": "TH",
                "is_national_holiday": True,
                "holiday_type": item.get("type"),
                "is_substitution": item.get("is_substitution"),
                "note": item.get("note"),
                "source": HOLIDAY_SOURCE_NAME,
            })

    holidays = pd.DataFrame(rows)
    if holidays.empty:
        raise RuntimeError("Holiday source returned no usable dated records for the dataset year(s).")

    holidays["date"] = pd.to_datetime(holidays["date"], errors="coerce").dt.date.astype(str)
    save_parquet(holidays, DATA_DIR / "thai_public_holidays.parquet")
    return {
        "source": HOLIDAY_SOURCE_NAME,
        "endpoint": " ; ".join(endpoints_used),
        "status": "success",
        "records": len(holidays),
        "notes": (
            f"Thailand public-holiday JSON for years {', '.join(map(str, years))}; "
            "community-maintained mirror whose README attributes data to DGA / Cabinet "
            "resolutions and the Royal Gazette. Verify against official announcements "
            "for formal use."
        ),
    }


def main():
    index_path = DATA_DIR / "file_index.parquet"
    metadata_path = DATA_DIR / "camera_metadata_clean.parquet"
    if not index_path.exists() or not metadata_path.exists():
        raise SystemExit("Run scripts/01_build_file_index.py and scripts/02_prepare_metadata.py first.")
    index = pd.read_parquet(index_path)
    index["timestamp"] = pd.to_datetime(index["timestamp"], errors="coerce")
    metadata = pd.read_parquet(metadata_path)

    status_path = DATA_DIR / "external_sources_status.csv"
    previous = {}
    if status_path.exists():
        try:
            previous_df = pd.read_csv(status_path)
            for record in previous_df.to_dict(orient="records"):
                previous[str(record.get("source", ""))] = record
        except Exception:
            previous = {}

    collectors = [
        (collect_weather, "Open-Meteo Historical Weather API", [DATA_DIR / "weather_hourly.parquet"]),
        (collect_osm, "OpenStreetMap Overpass API", [DATA_DIR / "osm_roads.parquet", DATA_DIR / "camera_road_context.parquet"]),
        (collect_holidays, HOLIDAY_SOURCE_NAME, [DATA_DIR / "thai_public_holidays.parquet"]),
    ]
    status = []
    for collector, name, output_files in collectors:
        old_row = previous.get(name)
        outputs_exist = all(path.exists() for path in output_files)
        if old_row and str(old_row.get("status", "")).lower() == "success" and outputs_exist:
            print(f"[SKIP] {name}: previous successful result reused")
            status.append(old_row)
            continue
        try:
          
            if collector is collect_weather:
                row = collect_weather(index, metadata)
            elif collector is collect_osm:
                row = collect_osm(metadata)
            else:
                row = collect_holidays(index)
            print(f"[OK] {row['source']}: {row['records']} records")
            status.append(row)
        except Exception as exc:
            print(f"[FAILED] {name}: {exc}")
            status.append({"source": name, "endpoint": "see script constants", "status": "failed", "records": 0, "notes": str(exc)[:500]})
    status_df = pd.DataFrame(status)
    status_df.to_csv(DATA_DIR / "external_sources_status.csv", index=False)
    successes = int((status_df["status"] == "success").sum())
    print(f"\nExternal sources successful: {successes}/3")
    print(f"Status report: {DATA_DIR / 'external_sources_status.csv'}")
    if successes < 3:
        print("ACTION REQUIRED: The assignment requires at least 3 simple web/API sources. Resolve failed source(s) and rerun this script.")


if __name__ == "__main__":
    main()
