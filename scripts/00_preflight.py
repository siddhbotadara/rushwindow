from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import resolve_image_dir, resolve_metadata_csv, IMAGE_EXTENSIONS, REQUIRED_METADATA_COLUMNS


def main() -> None:
    image_dir = resolve_image_dir()
    metadata_csv = resolve_metadata_csv()
    print("RUSHWINDOW INPUT CHECK")
    print("=" * 58)
    print(f"Image folder : {image_dir}")
    print(f"Metadata CSV: {metadata_csv}")

    if not image_dir.exists():
        print("\nERROR: CCTV image folder not found.")
        print("Expected: rushwindow/raw/cctv_images/<camera_id>/<image files>")
        raise SystemExit(1)
    if not metadata_csv.exists():
        print("\nERROR: CCTV metadata CSV not found.")
        print("Expected: rushwindow/raw/cctv_info.csv")
        raise SystemExit(1)

    camera_dirs = sorted([p for p in image_dir.iterdir() if p.is_dir() and p.name.isdigit()])
    if not camera_dirs:
        print("\nERROR: No numeric camera folders found.")
        raise SystemExit(1)

    counts = {}
    for folder in camera_dirs:
        counts[folder.name] = sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    df = pd.read_csv(metadata_csv)
    missing = REQUIRED_METADATA_COLUMNS - set(df.columns)
    print(f"\nCamera folders found: {len(camera_dirs)}")
    print(f"Image files found   : {sum(counts.values()):,}")
    print(f"Metadata rows       : {len(df):,}")
    print(f"CSV columns         : {', '.join(df.columns.astype(str))}")
    if missing:
        print(f"\nERROR: Required columns missing from CSV: {sorted(missing)}")
        raise SystemExit(1)

    folder_ids = {p.name for p in camera_dirs}
    csv_ids = set(df["camera_id"].astype(str).str.strip())
    only_folders = sorted(folder_ids - csv_ids)
    only_csv = sorted(csv_ids - folder_ids)
    print(f"Folders without CSV row: {len(only_folders)}")
    print(f"CSV IDs without folder : {len(only_csv)}")
    if "image_count" in df.columns:
        audit = pd.DataFrame({"camera_id": list(counts.keys()), "actual_folder_images": list(counts.values())})
        expected = df[["camera_id", "image_count"]].copy()
        expected["camera_id"] = expected["camera_id"].astype(str).str.strip()
        audit = audit.merge(expected, left_on="camera_id", right_on="camera_id", how="left")
        audit["difference_actual_minus_csv"] = audit["actual_folder_images"] - pd.to_numeric(audit["image_count"], errors="coerce")
        audit.to_csv(ROOT / "data" / "image_count_audit.csv", index=False) if (ROOT / "data").exists() else None
        matched = int((audit["difference_actual_minus_csv"] == 0).sum())
        print(f"Folder count exactly matches CSV image_count: {matched}/{len(audit)} cameras")
    print("\nImage counts per camera (min / median / max): "
          f"{min(counts.values())} / {int(pd.Series(list(counts.values())).median())} / {max(counts.values())}")

    example_names = []
    for folder in camera_dirs[:5]:
        files = sorted([p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
        example_names.extend([f"{folder.name}/{name}" for name in files[:2]])
    print("\nExample image paths:")
    for name in example_names[:10]:
        print(f"  {name}")
    print("\nPreflight complete. This step does not run object detection.")


if __name__ == "__main__":
    main()
