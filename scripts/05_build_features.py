from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR
from rei import road_score, rain_component, air_component, compute_rei, compute_traffic_score

BIN = "30min"
BLUR_REL_CUTOFF = 0.10   


def read(name, required=True):
    path = DATA_DIR / name
    if not path.exists():
        if required:
            raise SystemExit(f"Missing {path}. Run the earlier steps first.")
        print(f"[note] {name} not found; continuing without it.")
        return None
    return pd.read_parquet(path)


def key(s):
    return s.astype(str).str.replace("\\", "/", regex=False).str.lower()


def as_bool(s):
    return s.astype("boolean").fillna(False).astype(bool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-frozen", action="store_true", help="Do not exclude cameras flagged as frozen.")
    args = parser.parse_args()

    det = read("detections.parquet")
    meta = read("camera_metadata_clean.parquet")
    index = read("file_index.parquet")
    quality = read("image_quality.parquet", required=False)
    weather = read("weather_hourly.parquet", required=False)
    air = read("air_quality_hourly.parquet", required=False)
    sun = read("sun_times_daily.parquet", required=False)
    holidays = read("thai_public_holidays.parquet", required=False)
    road = read("camera_road_context.parquet", required=False)

    audit = {"indexed_images": int(len(index)), "detection_records_raw": int(len(det))}

   
    det["timestamp"] = pd.to_datetime(det["timestamp"], errors="coerce")
    if "detection_error" in det.columns:
        bad = det["detection_error"].notna()
        audit["detection_errors_dropped"] = int(bad.sum())
        det = det[~bad]
    det = det.dropna(subset=["timestamp", "camera_id"]).drop_duplicates("file_path").copy()
    det["camera_id"] = det["camera_id"].astype(int)

    
    det["_k"] = key(det["file_path"])
    quality_cols = {"brightness": np.nan, "blur_score": np.nan, "is_dark": False, "is_blurry": False,
                    "is_duplicate_of_prev": False, "camera_duplicate_share": 0.0,
                    "camera_possibly_frozen": False, "blur_pct_in_camera": 0.5,
                    "quality_flag": "unknown", "low_confidence_frame": False}
    if quality is not None:
        q = quality.copy()
        q["_k"] = key(q["file_path"])
        q = q[["_k"] + [c for c in quality_cols if c in q.columns]].drop_duplicates("_k")
        det = det.merge(q, on="_k", how="left")
        audit["quality_match_pct"] = round(float(det["brightness"].notna().mean() * 100), 2)
        if audit["quality_match_pct"] < 95:
            print(f"WARNING: only {audit['quality_match_pct']}% of detections matched an image-quality row. "
                  "Check that 02b ran on the same file_index.")
    for col, default in quality_cols.items():
        if col not in det.columns:
            det[col] = default
    for col in ["is_dark", "is_blurry", "is_duplicate_of_prev", "camera_possibly_frozen", "low_confidence_frame"]:
        det[col] = as_bool(det[col])
    det["camera_duplicate_share"] = pd.to_numeric(det["camera_duplicate_share"], errors="coerce").fillna(0)
    det["blur_pct_in_camera"] = pd.to_numeric(det["blur_pct_in_camera"], errors="coerce").fillna(0.5)

    frozen = sorted(det.loc[det["camera_possibly_frozen"], "camera_id"].unique().tolist())
    pd.DataFrame({"camera_id": frozen, "reason": "over 50% near-identical consecutive frames"}).to_csv(
        DATA_DIR / "cameras_excluded.csv", index=False)
    audit["cameras_flagged_frozen"] = len(frozen)
    if frozen and not args.keep_frozen:
        det = det[~det["camera_id"].isin(frozen)].copy()
        print(f"Excluded {len(frozen)} possibly-frozen cameras (use --keep-frozen to keep them): {frozen[:15]}")
    audit["cameras_excluded"] = 0 if args.keep_frozen else len(frozen)

    
    ts = det["timestamp"]
    det["date"] = ts.dt.strftime("%Y-%m-%d")
    det["hour"] = ts.dt.hour
    det["bin_start"] = ts.dt.floor(BIN)
    det["timestamp_hour"] = ts.dt.floor("h")
    det["weekday"] = ts.dt.day_name()
    det["is_weekend"] = ts.dt.weekday >= 5

    for col in ["precipitation", "temperature_2m", "pm2_5", "us_aqi"]:
        det[col] = np.nan
    if weather is not None:
        w = weather.copy()
        w["timestamp_hour"] = pd.to_datetime(w["timestamp_hour"], errors="coerce")
        w = w.drop_duplicates("timestamp_hour")
        keep = [c for c in ["timestamp_hour", "temperature_2m", "precipitation"] if c in w.columns]
        det = det.drop(columns=["precipitation", "temperature_2m"]).merge(w[keep], on="timestamp_hour", how="left")
    if air is not None:
        a = air.copy()
        a["timestamp_hour"] = pd.to_datetime(a["timestamp_hour"], errors="coerce")
        a = a.drop_duplicates("timestamp_hour")
        keep = [c for c in ["timestamp_hour", "pm2_5", "us_aqi"] if c in a.columns]
        det = det.drop(columns=["pm2_5", "us_aqi"]).merge(a[keep], on="timestamp_hour", how="left")

    det["sunrise"] = pd.NaT
    det["sunset"] = pd.NaT
    if sun is not None:
        s = sun.copy()
        s["date"] = s["date"].astype(str).str[:10]
        det = det.drop(columns=["sunrise", "sunset"]).merge(s[["date", "sunrise", "sunset"]], on="date", how="left")
    night_sun = (det["timestamp"] < det["sunrise"]) | (det["timestamp"] > det["sunset"])
    det["is_night_sun"] = np.where(det["sunrise"].notna(), night_sun, det["is_dark"])
    det["is_dark_or_night"] = det["is_dark"] | det["is_night_sun"].astype(bool)

    det["is_holiday"] = False
    if holidays is not None and len(holidays):
        h = holidays[["date"]].copy()
        h["date"] = h["date"].astype(str).str[:10]
        det["is_holiday"] = det["date"].isin(set(h["date"]))
    audit["holiday_days_in_window"] = int(det.loc[det["is_holiday"], "date"].nunique())

    
    for col in ["vehicles_total", "car_count", "motorcycle_count", "bus_count", "truck_count", "vehicle_box_area_ratio_pct"]:
        det[col] = pd.to_numeric(det[col], errors="coerce").fillna(0)
    det["heavy_count"] = det["bus_count"] + det["truck_count"]
    cnt_pct = det.groupby("camera_id")["vehicles_total"].rank(pct=True, method="average")
    area_pct = det.groupby("camera_id")["vehicle_box_area_ratio_pct"].rank(pct=True, method="average")
    det["frame_load_percentile"] = 0.7 * cnt_pct + 0.3 * area_pct
    det["c_visibility"] = np.where(det["is_dark_or_night"], 1.0,
                                   np.where(det["blur_pct_in_camera"] < BLUR_REL_CUTOFF, 0.5, 0.0))

    enriched_cols = ["camera_id", "file_path", "timestamp", "bin_start", "date", "hour", "weekday", "is_weekend",
                     "vehicles_total", "car_count", "motorcycle_count", "bus_count", "truck_count", "heavy_count",
                     "vehicle_box_area_ratio_pct", "frame_load_percentile", "brightness", "blur_score",
                     "quality_flag", "low_confidence_frame", "is_dark", "is_night_sun", "is_dark_or_night",
                     "c_visibility", "precipitation", "temperature_2m", "pm2_5", "us_aqi", "is_holiday"]
    det[enriched_cols].to_parquet(DATA_DIR / "image_level_enriched.parquet", index=False)

    
    bins = det.groupby(["camera_id", "bin_start"], as_index=False).agg(
        n_frames=("file_path", "count"),
        total_vehicles=("vehicles_total", "sum"),
        mean_vehicles=("vehicles_total", "mean"),
        cars=("car_count", "sum"), motos=("motorcycle_count", "sum"),
        heavy=("heavy_count", "sum"),
        c_crowding=("frame_load_percentile", "mean"),
        c_visibility=("c_visibility", "mean"),
        low_conf_share=("low_confidence_frame", "mean"),
        dark_share=("is_dark_or_night", "mean"),
        precip=("precipitation", "mean"), temperature=("temperature_2m", "mean"),
        pm25=("pm2_5", "mean"), us_aqi=("us_aqi", "mean"),
        is_holiday=("is_holiday", "max"),
    )
    bins["heavy_share"] = np.where(bins["total_vehicles"] > 0, bins["heavy"] / bins["total_vehicles"], np.nan)
    bins["moto_share"] = np.where(bins["total_vehicles"] > 0, bins["motos"] / bins["total_vehicles"], np.nan)


    busy = bins[bins["total_vehicles"] >= 10]
    p95_heavy = float(busy["heavy_share"].quantile(0.95)) if len(busy) > 20 else 0.2
    p95_moto = float(busy["moto_share"].quantile(0.95)) if len(busy) > 20 else 0.6
    p95_heavy = p95_heavy if p95_heavy > 0 else 0.2
    p95_moto = p95_moto if p95_moto > 0 else 0.6
    bins["c_heavy"] = (bins["heavy_share"] / p95_heavy).clip(0, 1).fillna(0)
    bins["c_moto"] = (bins["moto_share"] / p95_moto).clip(0, 1).fillna(0)
    bins["c_rain"] = rain_component(bins["precip"])
    bins["c_air"] = air_component(bins["pm25"])

    bins["date"] = bins["bin_start"].dt.strftime("%Y-%m-%d")
    bins["hour"] = bins["bin_start"].dt.hour
    bins["tod"] = bins["hour"] + bins["bin_start"].dt.minute / 60.0
    bins["weekday"] = bins["bin_start"].dt.day_name()
    bins["is_weekend"] = bins["bin_start"].dt.weekday >= 5
    bins["is_offday"] = bins["is_weekend"] | bins["is_holiday"].astype(bool)
    bins["day_type"] = np.where(bins["is_offday"], "Weekend / holiday", "Weekday")

    meta_cols = [c for c in ["camera_id", "camera_label", "location_en", "location_detail_en", "latitude", "longitude"] if c in meta.columns]
    bins = bins.merge(meta[meta_cols], on="camera_id", how="left")
    road_cols = ["nearest_highway_type", "nearest_lanes_numeric", "nearest_road_name", "nearest_road_distance_m", "road_context_label"]
    if road is not None:
        bins = bins.merge(road[["camera_id"] + [c for c in road_cols if c in road.columns]], on="camera_id", how="left")
    for col in road_cols:
        if col not in bins.columns:
            bins[col] = np.nan
    bins["c_road"] = bins["nearest_highway_type"].map(road_score)

    bins["traffic_score"] = compute_traffic_score(bins)
    bins["rei"] = compute_rei(bins)
    bins = bins.rename(columns={"latitude": "lat", "longitude": "lon"})
    bins.to_parquet(DATA_DIR / "camera_bin.parquet", index=False)

    scales = {"p95_heavy_share": p95_heavy, "p95_moto_share": p95_moto,
              "rei_q33": float(bins["rei"].quantile(0.33)), "rei_q66": float(bins["rei"].quantile(0.66)),
              "bin": BIN}
    (DATA_DIR / "rei_scales.json").write_text(json.dumps(scales, indent=2), encoding="utf-8")

    audit.update({
        "detection_records_used": int(len(det)),
        "cameras_used": int(det["camera_id"].nunique()),
        "camera_bins": int(len(bins)),
        "date_start": str(det["timestamp"].min()), "date_end": str(det["timestamp"].max()),
        "vehicle_detections": int(det["vehicles_total"].sum()),
        "motorcycle_detections": int(det["motorcycle_count"].sum()),
        "low_confidence_frames_pct": round(float(det["low_confidence_frame"].mean() * 100), 2),
        "dark_or_night_frames_pct": round(float(det["is_dark_or_night"].mean() * 100), 2),
        "rainy_frames_pct": round(float((det["precipitation"].fillna(0) >= 0.2).mean() * 100), 2),
        "weather_join_pct": round(float(det["precipitation"].notna().mean() * 100), 2),
        "air_join_pct": round(float(det["pm2_5"].notna().mean() * 100), 2),
        "road_context_pct": round(float(bins["nearest_highway_type"].notna().mean() * 100), 2),
    })
    (DATA_DIR / "pipeline_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\nFEATURES BUILT")
    for k, v in audit.items():
        print(f"  {k:28s}: {v}")
    print(f"  REI tertile cut-offs         : {scales['rei_q33']:.1f} / {scales['rei_q66']:.1f}")
    print("Next: python scripts/06_analysis_insights.py")


if __name__ == "__main__":
    main()
