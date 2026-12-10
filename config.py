from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

IMAGE_DIR = RAW_DIR / "cctv_images"
METADATA_CSV = RAW_DIR / "cctv_info.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODEL_NAME = os.getenv("RUSHWINDOW_MODEL", "yolov8m.pt")
YOLO_CONFIDENCE = float(os.getenv("RUSHWINDOW_CONFIDENCE", "0.2"))
YOLO_IMAGE_SIZE = int(os.getenv("RUSHWINDOW_IMAGE_SIZE", "960"))
DEFAULT_SAMPLE_EVERY = int(os.getenv("RUSHWINDOW_SAMPLE_EVERY", "3"))
CHECKPOINT_EVERY = 200

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

REQUIRED_METADATA_COLUMNS = {
    "camera_id", "location", "location_detail", "location_en",
    "location_detail_en", "latitude", "longitude", "image_count"
}

TIMEZONE = "Asia/Bangkok"


def resolve_image_dir() -> Path:
    candidates = [IMAGE_DIR, ROOT / "cctv_images"]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return IMAGE_DIR


def resolve_metadata_csv() -> Path:
    candidates = [
        METADATA_CSV,
        RAW_DIR / "cctv_info_1.csv",
        RAW_DIR / "cctv_info(2).csv",
        ROOT / "cctv_info.csv",
        ROOT / "cctv_info_1.csv",
        ROOT / "cctv_info(2).csv",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return METADATA_CSV
