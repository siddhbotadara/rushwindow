from pathlib import Path
import re
import sys
from datetime import datetime
import pandas as pd
from PIL import Image, ExifTags

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, IMAGE_EXTENSIONS, resolve_image_dir

PATTERNS = [
    
    re.compile(r"(?P<y>20\d{2})[-_.]?(?P<m>0[1-9]|1[0-2])[-_.]?(?P<d>0[1-9]|[12]\d|3[01])[T _.-]?(?P<h>[01]\d|2[0-3])[-_.:]?(?P<mi>[0-5]\d)(?:[-_.:]?(?P<s>[0-5]\d))?"),
   
    re.compile(r"(?P<d>[0-3]\d)[-_.](?P<m>0[1-9]|1[0-2])[-_.](?P<y>20\d{2})[T _.-]+(?P<h>[01]\d|2[0-3])[-_.:]?(?P<mi>[0-5]\d)(?:[-_.:]?(?P<s>[0-5]\d))?"),
]


def parse_filename_timestamp(filename: str):
    stem = Path(filename).stem
    for pattern in PATTERNS:
        match = pattern.search(stem)
        if not match:
            continue
        parts = match.groupdict()
        try:
            return datetime(
                int(parts["y"]), int(parts["m"]), int(parts["d"]),
                int(parts["h"]), int(parts["mi"]), int(parts.get("s") or 0)
            ), "filename"
        except ValueError:
            continue
    iso_match = re.search(r"(20\d{2}-\d{2}-\d{2}[T _]\d{2}[-:]\d{2}(?:[-:]\d{2})?)", stem)
    if iso_match:
        value = iso_match.group(1).replace("_", "T").replace(" ", "T")
        try:
            return datetime.fromisoformat(value), "filename"
        except ValueError:
            pass
    return None, None


def parse_exif_timestamp(path: Path):
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None
            tags = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
            raw = tags.get("DateTimeOriginal") or tags.get("DateTime")
            if raw:
                return datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S"), "exif"
    except Exception:
        return None
    return None


def main() -> None:
    image_dir = resolve_image_dir()
    if not image_dir.exists():
        raise SystemExit(f"Image folder not found: {image_dir}. Run scripts/00_preflight.py first.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise SystemExit(f"No supported image files found under {image_dir}")

    records = []
    invalid = 0
    for path in files:
        camera_id = path.parent.name if path.parent.name.isdigit() else None
        timestamp, source = parse_filename_timestamp(path.name)
        if timestamp is None:
            exif_result = parse_exif_timestamp(path)
            if exif_result:
                timestamp, source = exif_result

        valid = True
        width = height = None
        try:
            with Image.open(path) as img:
                width, height = img.size
                img.verify()
        except Exception:
            valid = False
            invalid += 1

        records.append({
            "camera_id": camera_id,
            "file_path": str(path.resolve()),
            "relative_path": str(path.relative_to(ROOT)),
            "file_name": path.name,
            "extension": path.suffix.lower(),
            "file_size_bytes": path.stat().st_size,
            "timestamp": timestamp,
            "timestamp_source": source,
            "image_width": width,
            "image_height": height,
            "is_valid_image": valid,
        })

    index = pd.DataFrame(records)
    index["timestamp"] = pd.to_datetime(index["timestamp"], errors="coerce")
    index = index.sort_values(["camera_id", "timestamp", "file_path"], na_position="last").reset_index(drop=True)
    out = DATA_DIR / "file_index.parquet"
    index.to_parquet(out, index=False)
    index.to_csv(DATA_DIR / "file_index_audit.csv", index=False)

    timestamp_count = int(index["timestamp"].notna().sum())
    valid_count = int(index["is_valid_image"].sum())
    camera_count = int(index["camera_id"].nunique())
    print("FILE INDEX CREATED")
    print(f"Images indexed         : {len(index):,}")
    print(f"Numeric camera folders : {camera_count}")
    print(f"Valid images           : {valid_count:,}")
    print(f"Timestamps extracted   : {timestamp_count:,} ({timestamp_count / max(len(index), 1):.1%})")
    print(f"Images with no time    : {len(index) - timestamp_count:,}")
    print(f"Invalid/corrupt images : {invalid:,}")
    if timestamp_count:
        print(f"Date range             : {index['timestamp'].min()} to {index['timestamp'].max()}")
    print(f"Saved                  : {out}")

    missing = index.loc[index["timestamp"].isna(), ["camera_id", "file_name"]].head(12)
    if not missing.empty:
        print("\nExample filenames without a parsed timestamp:")
        for row in missing.itertuples(index=False):
            print(f"  camera {row.camera_id}: {row.file_name}")
    if timestamp_count / max(len(index), 1) < 0.80:
        print("\nACTION NEEDED: Fewer than 80% of timestamps were parsed.")
        print("Do not use file modification times as a substitute. The timestamp may be embedded in the image overlay or use an unhandled filename pattern.")
        print("Inspect the examples above. If needed, share 5-10 exact filenames so the parser can be adapted before running the time-based analysis.")
    else:
        print("\nTimestamp coverage looks usable for temporal analysis.")


if __name__ == "__main__":
    main()
