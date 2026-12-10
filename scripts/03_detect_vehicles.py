from pathlib import Path
import argparse
import math
import sys
import time
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import (
    DATA_DIR, REPORTS_DIR, MODEL_NAME, YOLO_CONFIDENCE, YOLO_IMAGE_SIZE,
    DEFAULT_SAMPLE_EVERY, CHECKPOINT_EVERY, VEHICLE_CLASSES
)


def parse_args():
    parser = argparse.ArgumentParser(description="Detect cars, motorcycles, buses, and trucks in sampled CCTV frames.")
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY,
                        help="Keep every Nth timestamp-sorted image per camera. Default: 3. Use 1 for every image.")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Optional balanced smoke-test cap. Omit for the full sampled run.")
    parser.add_argument("--device", default="", help="Ultralytics device, e.g. cpu, 0. Default auto-selects available device.")
    parser.add_argument("--conf", type=float, default=YOLO_CONFIDENCE)
    parser.add_argument("--imgsz", type=int, default=YOLO_IMAGE_SIZE)
    return parser.parse_args()


def write_checkpoint(rows, output_path: Path):
    if not rows:
        return
    batch_df = pd.DataFrame(rows)
    if output_path.exists():
        try:
            previous = pd.read_parquet(output_path)
            combined = pd.concat([previous, batch_df], ignore_index=True)
        except Exception:
            combined = batch_df
    else:
        combined = batch_df
    combined = combined.drop_duplicates(subset=["file_path"], keep="last")
    temp = output_path.with_suffix(".tmp.parquet")
    combined.to_parquet(temp, index=False)
    temp.replace(output_path)


def main():
    args = parse_args()
    if args.sample_every < 1:
        raise SystemExit("--sample-every must be at least 1")
    index_path = DATA_DIR / "file_index.parquet"
    if not index_path.exists():
        raise SystemExit("Missing data/file_index.parquet. Run scripts/01_build_file_index.py first.")
    index = pd.read_parquet(index_path)
    index["timestamp"] = pd.to_datetime(index["timestamp"], errors="coerce")
    timestamp_coverage = index["timestamp"].notna().mean() if len(index) else 0.0
    index = index[index["is_valid_image"].fillna(False) & index["timestamp"].notna() & index["camera_id"].notna()].copy()
    if index.empty:
        raise SystemExit("No valid images with timestamps. Inspect the file index and resolve timestamp extraction first.")
    if timestamp_coverage < 0.80:
        print("WARNING: timestamp coverage is below 80%; the hourly reliability analysis may be biased.")

    index = index.sort_values(["camera_id", "timestamp", "file_path"])
    index["camera_sequence"] = index.groupby("camera_id").cumcount()
    selected = index[index["camera_sequence"] % args.sample_every == 0].copy()
    if args.max_images:
        
        per_camera = max(1, math.ceil(args.max_images / max(selected["camera_id"].nunique(), 1)))
        selected = selected.groupby("camera_id", group_keys=False).head(per_camera)
        selected = selected.sort_values(["camera_id", "timestamp"]).head(args.max_images)

    output_path = DATA_DIR / "detections.parquet"
    completed = set()
    if output_path.exists():
        try:
            previous = pd.read_parquet(output_path)
            completed = set(previous["file_path"].astype(str))
            print(f"Resuming: {len(completed):,} images already have detection records.")
        except Exception:
            print("Existing detections file could not be read; starting a fresh run.")
    pending = selected[~selected["file_path"].astype(str).isin(completed)].copy()
    print("DETECTION PLAN")
    print(f"Images available with timestamps : {len(index):,}")
    print(f"Sample interval per camera       : every {args.sample_every} image(s)")
    print(f"Images selected in this run      : {len(selected):,}")
    print(f"Images still to process          : {len(pending):,}")
    print(f"Model                            : {MODEL_NAME}")
    print("Classes                          : car, motorcycle, bus, truck")
    print("The first run downloads model weights if they are not cached.")
    if pending.empty:
        print("Nothing to do; detections are already complete for this selection.")
        return

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is not installed. Run: python -m pip install -r requirements.txt") from exc

    model = YOLO(MODEL_NAME)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    annotated_dir = REPORTS_DIR / "annotated_sample"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    paths = pending["file_path"].astype(str).tolist()
    inference_started = time.perf_counter()
    metadata_by_path = pending.set_index(pending["file_path"].astype(str)).to_dict("index")
    result_rows = []
    annotated_count = 0
    annotated_cameras = set()
    
    batch_size = 16
    progress = tqdm(total=len(paths), desc="YOLO vehicle detection", unit="image")

    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        try:
            predictions = model.predict(
                source=batch_paths,
                imgsz=args.imgsz,
                conf=args.conf,
                classes=list(VEHICLE_CLASSES.keys()),
                device=(args.device or None),
                verbose=False,
                batch=batch_size,
                stream=False,
            )
        except Exception as exc:
            
            for image_path in batch_paths:
                meta = metadata_by_path[image_path]
                result_rows.append({
                    "camera_id": int(meta["camera_id"]), "file_path": image_path,
                    "timestamp": meta["timestamp"], "vehicles_total": 0,
                    "car_count": 0, "motorcycle_count": 0, "bus_count": 0, "truck_count": 0,
                    "vehicle_box_area_ratio_pct": 0.0, "detection_error": str(exc)[:240],
                })
            progress.update(len(batch_paths))
            continue

        for result in predictions:
            image_path = str(getattr(result, "path", ""))
            if image_path not in metadata_by_path:
               
                matched = next((p for p in batch_paths if Path(p).name == Path(image_path).name), batch_paths[0])
                image_path = matched
            meta = metadata_by_path[image_path]
            counts = {name: 0 for name in VEHICLE_CLASSES.values()}
            area_sum = 0.0
            image_area = max(int(result.orig_shape[0]) * int(result.orig_shape[1]), 1)
            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                cls_values = boxes.cls.detach().cpu().tolist()
                xyxy_values = boxes.xyxy.detach().cpu().tolist()
                for cls_id, xyxy in zip(cls_values, xyxy_values):
                    class_name = VEHICLE_CLASSES.get(int(cls_id))
                    if class_name:
                        counts[class_name] += 1
                    x1, y1, x2, y2 = [float(v) for v in xyxy]
                    area_sum += max(0.0, x2 - x1) * max(0.0, y2 - y1)

            vehicles_total = sum(counts.values())
            result_rows.append({
                "camera_id": int(meta["camera_id"]),
                "file_path": image_path,
                "timestamp": meta["timestamp"],
                "vehicles_total": vehicles_total,
                "car_count": counts["car"],
                "motorcycle_count": counts["motorcycle"],
                "bus_count": counts["bus"],
                "truck_count": counts["truck"],
                "vehicle_box_area_ratio_pct": min((area_sum / image_area) * 100.0, 100.0),
                "detection_error": None,
            })

           
            camera_key = int(meta["camera_id"])
            if annotated_count < 30 and camera_key not in annotated_cameras and boxes is not None:
                annotated = result.plot()
                import cv2
                safe_name = f"camera_{camera_key}_{Path(image_path).stem[:45]}.jpg"
                annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(annotated_dir / safe_name), annotated_bgr)
                annotated_cameras.add(camera_key)
                annotated_count += 1

        progress.update(len(batch_paths))
        if len(result_rows) >= CHECKPOINT_EVERY:
            write_checkpoint(result_rows, output_path)
            result_rows = []

    progress.close()
    write_checkpoint(result_rows, output_path)

    final = pd.read_parquet(output_path)
    final["timestamp"] = pd.to_datetime(final["timestamp"], errors="coerce")
    final = final.drop_duplicates(subset=["file_path"], keep="last")
    final.to_parquet(output_path, index=False)
    print("\nDETECTION COMPLETE")
    print(f"Detection records saved: {len(final):,}")
    print(f"Cameras represented    : {final['camera_id'].nunique()}")
    print(f"Annotated audit images : {annotated_count} (reports/annotated_sample/)")
    print(f"Total detections       : {int(final['vehicles_total'].sum()):,}")
    print(f"Motorcycle detections  : {int(final['motorcycle_count'].sum()):,}")
    elapsed_seconds = time.perf_counter() - inference_started
    rate = len(pending) / elapsed_seconds if elapsed_seconds > 0 else 0.0
    projected_seconds = len(selected) / rate if rate > 0 else 0.0
    print(f"Inference elapsed      : {elapsed_seconds / 60:.1f} minutes")
    if rate > 0:
        print(f"Observed throughput    : {rate:.2f} images/second")
        print(f"Estimated sampled run  : {projected_seconds / 3600:.2f} hours at this rate (includes the smoke-test images)")
    print(f"Output                 : {output_path}")


if __name__ == "__main__":
    main()
