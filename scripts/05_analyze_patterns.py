# Old File Not Using
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR

MIN_DAYS_FOR_LABEL = 3
REPEATABLE_THRESHOLD = 0.70
OCCASIONAL_THRESHOLD = 0.35


def load_parquet(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the earlier pipeline step first.")
    return pd.read_parquet(path)


def main():
    detections = load_parquet("detections.parquet")
    metadata = load_parquet("camera_metadata_clean.parquet")
    index = load_parquet("file_index.parquet")

    detections["timestamp"] = pd.to_datetime(detections["timestamp"], errors="coerce")
    detections = detections.dropna(subset=["timestamp", "camera_id"]).copy()
    if detections.empty:
        raise SystemExit("No timestamped detection records. Fix timestamp extraction and rerun detection.")

    
    keep_meta = [c for c in ["camera_id", "camera_label", "location_en", "location_detail_en", "latitude", "longitude"] if c in metadata.columns]
    enriched = detections.merge(metadata[keep_meta], on="camera_id", how="left")
    enriched["date"] = enriched["timestamp"].dt.strftime("%Y-%m-%d")
    enriched["hour"] = enriched["timestamp"].dt.hour
    enriched["weekday"] = enriched["timestamp"].dt.day_name()
    enriched["timestamp_hour"] = enriched["timestamp"].dt.floor("h")


    for column in ["vehicles_total", "vehicle_box_area_ratio_pct"]:
        enriched[column] = pd.to_numeric(enriched[column], errors="coerce").fillna(0)
    enriched["frame_count_percentile"] = enriched.groupby("camera_id")["vehicles_total"].rank(pct=True, method="average")
    enriched["frame_box_area_percentile"] = enriched.groupby("camera_id")["vehicle_box_area_ratio_pct"].rank(pct=True, method="average")
    enriched["frame_load_percentile"] = (
        0.70 * enriched["frame_count_percentile"] + 0.30 * enriched["frame_box_area_percentile"]
    )
    enriched["is_high_relative_load"] = enriched["frame_load_percentile"] >= 0.75
    enriched["motorcycle_share_pct"] = np.where(
        enriched["vehicles_total"] > 0,
        enriched["motorcycle_count"] / enriched["vehicles_total"] * 100.0,
        np.nan,
    )

   
    camera_day_hour = (
        enriched.groupby(["camera_id", "date", "hour"], as_index=False)
        .agg(
            frames_observed=("file_path", "count"),
            mean_vehicles=("vehicles_total", "mean"),
            mean_motorcycles=("motorcycle_count", "mean"),
            mean_load_percentile=("frame_load_percentile", "mean"),
            high_load_frame_share=("is_high_relative_load", "mean"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            camera_label=("camera_label", "first"),
        )
    )
    camera_day_hour["is_high_load_day_hour"] = camera_day_hour["mean_load_percentile"] >= 0.75


    camera_hour = (
        camera_day_hour.groupby(["camera_id", "hour"], as_index=False)
        .agg(
            days_observed=("date", "nunique"),
            high_load_days=("is_high_load_day_hour", "sum"),
            mean_vehicles=("mean_vehicles", "mean"),
            median_vehicles=("mean_vehicles", "median"),
            mean_motorcycles=("mean_motorcycles", "mean"),
            mean_load_percentile=("mean_load_percentile", "mean"),
            observed_frames=("frames_observed", "sum"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            camera_label=("camera_label", "first"),
        )
    )
    camera_hour["reliability_score"] = np.where(
        camera_hour["days_observed"] > 0,
        camera_hour["high_load_days"] / camera_hour["days_observed"],
        np.nan,
    )
    camera_hour["reliability_pct"] = camera_hour["reliability_score"] * 100.0
    camera_hour["mean_motorcycle_share_pct"] = np.where(
        camera_hour["mean_vehicles"] > 0,
        camera_hour["mean_motorcycles"] / camera_hour["mean_vehicles"] * 100.0,
        np.nan,
    )

    def label_reliability(row):
        if row["days_observed"] < MIN_DAYS_FOR_LABEL:
            return "Insufficient observations"
        if row["reliability_score"] >= REPEATABLE_THRESHOLD:
            return "Repeatably high relative load"
        if row["reliability_score"] <= OCCASIONAL_THRESHOLD:
            return "Usually below high-load range"
        return "Mixed / variable pattern"

    camera_hour["reliability_label"] = camera_hour.apply(label_reliability, axis=1)
    camera_hour["mean_camera_load_percentile_pct"] = camera_hour["mean_load_percentile"] * 100.0
    camera_hour["rider_planning_label"] = np.where(
        (camera_hour["days_observed"] >= MIN_DAYS_FOR_LABEL) & (camera_hour["mean_load_percentile"] <= 0.35),
        "Lower relative-load candidate",
        "No lower-load label",
    )

  
    road_path = DATA_DIR / "camera_road_context.parquet"
    if road_path.exists():
        road = pd.read_parquet(road_path)
        camera_hour = camera_hour.merge(road, on="camera_id", how="left")
        enriched = enriched.merge(road, on="camera_id", how="left")
    else:
        camera_hour["road_context_label"] = "OSM context unavailable"
        enriched["road_context_label"] = "OSM context unavailable"

 
    weather_path = DATA_DIR / "weather_hourly.parquet"
    if weather_path.exists():
        weather = pd.read_parquet(weather_path)
        weather["timestamp_hour"] = pd.to_datetime(weather["timestamp_hour"], errors="coerce")
        weather = weather.drop_duplicates(subset=["timestamp_hour"])
        weather_columns = [c for c in ["timestamp_hour", "temperature_2m", "relative_humidity_2m", "precipitation", "weather_code", "wind_speed_10m"] if c in weather.columns]
        enriched = enriched.merge(weather[weather_columns], on="timestamp_hour", how="left")
    else:
        enriched["precipitation"] = np.nan

    holiday_path = DATA_DIR / "thai_public_holidays.parquet"
    if holiday_path.exists():
        holidays = pd.read_parquet(holiday_path)
        holidays["date"] = holidays["date"].astype(str)
        enriched = enriched.merge(holidays[["date", "holiday_name"]].drop_duplicates("date"), on="date", how="left")
        enriched["is_public_holiday"] = enriched["holiday_name"].notna()
    else:
        enriched["holiday_name"] = pd.NA
        enriched["is_public_holiday"] = False

   
    if "nearest_lanes_numeric" in camera_hour.columns:
        camera_hour["lane_context"] = camera_hour["nearest_lanes_numeric"].apply(
            lambda value: "1-2 mapped lanes" if pd.notna(value) and value <= 2
            else ("3+ mapped lanes" if pd.notna(value) else "Unknown / not mapped")
        )
    else:
        camera_hour["lane_context"] = "Unknown / not mapped"

    
    enriched["weather_group"] = np.where(
        enriched["precipitation"].fillna(0) >= 0.2, "Rain observed (>=0.2 mm/h)", "No/low rain or missing"
    )
    enriched["calendar_group"] = np.where(enriched["is_public_holiday"], "Thailand public holiday", "Non-holiday / unknown")
    context_frames = []
    for group_col in ["weather_group", "calendar_group"]:
        grouped = enriched.groupby(group_col, dropna=False).agg(
            images=("file_path", "count"),
            mean_vehicles=("vehicles_total", "mean"),
            mean_motorcycles=("motorcycle_count", "mean"),
            motorcycle_share_pct=("motorcycle_count", "sum"),
            total_vehicles=("vehicles_total", "sum"),
        ).reset_index().rename(columns={group_col: "context"})
        grouped["motorcycle_share_pct"] = np.where(
            grouped["total_vehicles"] > 0,
            grouped["motorcycle_share_pct"] / grouped["total_vehicles"] * 100.0,
            np.nan,
        )
        grouped["comparison_type"] = group_col
        context_frames.append(grouped)
    context_comparison = pd.concat(context_frames, ignore_index=True)

   
    findings = []
    reliable = camera_hour[camera_hour["reliability_label"] == "Repeatably high relative load"].copy()
    reliable = reliable.sort_values(["reliability_score", "days_observed", "mean_vehicles"], ascending=False)
    for row in reliable.head(20).itertuples(index=False):
        findings.append({
            "finding_type": "repeatable_high_load_window",
            "camera_id": row.camera_id,
            "camera": row.camera_label,
            "hour": int(row.hour),
            "evidence": f"High relative load on {int(row.high_load_days)} of {int(row.days_observed)} observed dates ({row.reliability_pct:.0f}%).",
            "mean_vehicles_per_image": round(float(row.mean_vehicles), 2),
            "motorcycle_share_pct": None if pd.isna(row.mean_motorcycle_share_pct) else round(float(row.mean_motorcycle_share_pct), 1),
            "road_context": getattr(row, "road_context_label", "Unknown"),
            "interpretation_limit": "Relative camera-specific image-load pattern; not measured speed or proof of congestion.",
        })
    lower_load = camera_hour[
        (camera_hour["days_observed"] >= MIN_DAYS_FOR_LABEL)
        & (camera_hour["mean_load_percentile"] <= 0.35)
    ].sort_values(["mean_load_percentile", "days_observed"], ascending=[True, False])
    for row in lower_load.head(20).itertuples(index=False):
        findings.append({
            "finding_type": "lower_relative_load_candidate",
            "camera_id": row.camera_id,
            "camera": row.camera_label,
            "hour": int(row.hour),
            "evidence": f"Mean camera-relative load percentile {row.mean_camera_load_percentile_pct:.1f}% across {int(row.days_observed)} observed dates.",
            "mean_vehicles_per_image": round(float(row.mean_vehicles), 2),
            "motorcycle_share_pct": None if pd.isna(row.mean_motorcycle_share_pct) else round(float(row.mean_motorcycle_share_pct), 1),
            "road_context": getattr(row, "road_context_label", "Unknown"),
            "interpretation_limit": "Potential lower relative image-load window only; travel speed and delivery productivity were not measured.",
        })
    if not findings:
        findings.append({
            "finding_type": "coverage_or_no_repeatable_pattern",
            "camera_id": None,
            "camera": None,
            "hour": None,
            "evidence": "No camera-hour met the repeatability threshold with at least three observed dates.",
            "mean_vehicles_per_image": None,
            "motorcycle_share_pct": None,
            "road_context": None,
            "interpretation_limit": "Report this as a data/coverage result; do not force a congestion conclusion.",
        })

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    camera_day_hour.to_parquet(DATA_DIR / "camera_day_hour.parquet", index=False)
    camera_hour.to_parquet(DATA_DIR / "camera_hour_summary.parquet", index=False)
    enriched.to_parquet(DATA_DIR / "image_level_enriched.parquet", index=False)
    context_comparison.to_csv(DATA_DIR / "context_comparison.csv", index=False)
    pd.DataFrame(findings).to_csv(DATA_DIR / "findings.csv", index=False)

    index_total = len(index)
    timestamped = int(pd.to_datetime(index["timestamp"], errors="coerce").notna().sum())
    external_status_path = DATA_DIR / "external_sources_status.csv"
    external_successes = 0
    if external_status_path.exists():
        ext = pd.read_csv(external_status_path)
        external_successes = int((ext["status"] == "success").sum())
    report = {
        "indexed_images": int(index_total),
        "detection_records": int(len(detections)),
        "timestamped_images": timestamped,
        "timestamp_coverage_pct": round(timestamped / max(index_total, 1) * 100, 2),
        "cameras_in_metadata": int(metadata["camera_id"].nunique()),
        "cameras_with_detections": int(detections["camera_id"].nunique()),
        "date_start": str(detections["timestamp"].min()),
        "date_end": str(detections["timestamp"].max()),
        "vehicle_detections": int(detections["vehicles_total"].sum()),
        "motorcycle_detections": int(detections["motorcycle_count"].sum()),
        "camera_hour_rows": int(len(camera_hour)),
        "repeatably_high_load_camera_hours": int((camera_hour["reliability_label"] == "Repeatably high relative load").sum()),
        "external_sources_successful": external_successes,
        "important_note": "Snapshot-derived relative vehicle-load indicators are not speed, travel time, measured road capacity, or accident risk.",
    }
    (DATA_DIR / "data_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("PATTERN ANALYSIS COMPLETE")
    print(f"Detection records                     : {len(detections):,}")
    print(f"Cameras represented                   : {detections['camera_id'].nunique()}")
    print(f"Camera-hour records                   : {len(camera_hour):,}")
    print(f"Repeatably high-load windows          : {report['repeatably_high_load_camera_hours']}")
    print(f"External sources successful           : {external_successes}/3")
    print(f"Findings table                        : {DATA_DIR / 'findings.csv'}")
    print(f"Dashboard summary                     : {DATA_DIR / 'camera_hour_summary.parquet'}")
    print("Remember: high relative image load is not a measured traffic speed or accident risk.")


if __name__ == "__main__":
    main()
