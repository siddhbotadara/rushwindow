from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, REQUIRED_METADATA_COLUMNS, resolve_metadata_csv


def main() -> None:
    source = resolve_metadata_csv()
    if not source.exists():
        raise SystemExit(f"Metadata CSV not found. Put it at {ROOT / 'raw' / 'cctv_info.csv'}")
    df = pd.read_csv(source)
    missing = REQUIRED_METADATA_COLUMNS - set(df.columns)
    if missing:
        raise SystemExit(f"Missing required columns in {source.name}: {sorted(missing)}")

    df = df.copy()
    df["camera_id"] = pd.to_numeric(df["camera_id"], errors="coerce").astype("Int64")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["image_count"] = pd.to_numeric(df["image_count"], errors="coerce").astype("Int64")

    missing_english_before = int(df["location_en"].isna().sum() + df["location_detail_en"].isna().sum())

    for column in ["location", "location_detail", "location_en", "location_detail_en"]:
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    df = df.dropna(subset=["camera_id", "latitude", "longitude"])
    df["camera_id"] = df["camera_id"].astype("int64")
    df = df.drop_duplicates(subset=["camera_id"], keep="first")
    df["location_en"] = df["location_en"].fillna(df["location"].astype("string"))
    df["location_detail_en"] = df["location_detail_en"].fillna(df["location_detail"].astype("string"))
    df["camera_label"] = df["location_en"].fillna("Camera ") + " (" + df["camera_id"].astype(str) + ")"

    if "ip_address" in df.columns:
        df = df.drop(columns=["ip_address"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "camera_metadata_clean.parquet"
    csv_out = DATA_DIR / "camera_metadata_clean.csv"
    df.to_parquet(out, index=False)
    df.to_csv(csv_out, index=False)

    print("CAMERA METADATA CLEANED")
    print(f"Input rows       : {len(pd.read_csv(source)):,}")
    print(f"Clean camera rows: {len(df):,}")
    print(f"Missing English location fields filled: {missing_english_before}")
    print("Removed field    : ip_address (not needed; excluded from output)")
    print(f"Saved            : {out}")


if __name__ == "__main__":
    main()
