from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR


DARK_BRIGHTNESS = 70        
BLUR_LAPLACIAN_VAR = 40.0   
DUPLICATE_HASH_DIST = 2    
THUMB = 320                


def lower_priority():
    try:
        if os.name == "nt":
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except Exception:
        pass


def laplacian_variance(gray: np.ndarray) -> float:
   
    g = gray.astype(np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def analyse(path: str):
    with Image.open(path) as img:
        img.draft("L", (THUMB, THUMB))
        gray_img = img.convert("L")
        w, h = gray_img.size
        if w > THUMB:
            gray_img = gray_img.resize((THUMB, max(1, int(h * THUMB / w))))
        gray = np.asarray(gray_img)
        small = np.asarray(gray_img.resize((16, 16)), dtype=np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blur = laplacian_variance(gray) if min(gray.shape) > 3 else 0.0
    bits = (small > small.mean()).flatten()          
    return brightness, contrast, blur, bits


def main():
    lower_priority()
    index_path = DATA_DIR / "file_index.parquet"
    if not index_path.exists():
        raise SystemExit("Missing data/file_index.parquet. Run 01_build_file_index.py first.")
    index = pd.read_parquet(index_path)
    index = index[index["is_valid_image"].fillna(False) & index["camera_id"].notna()].copy()
    index["timestamp"] = pd.to_datetime(index["timestamp"], errors="coerce")
    index = index.sort_values(["camera_id", "timestamp", "file_path"]).reset_index(drop=True)

    rows, prev_bits, prev_cam = [], None, None
    for rec in tqdm(index.itertuples(index=False), total=len(index), desc="Image quality", unit="img"):
        try:
            brightness, contrast, blur, bits = analyse(rec.file_path)
            error = None
        except Exception as exc:
            brightness = contrast = blur = np.nan
            bits, error = None, str(exc)[:120]
        if bits is not None and prev_bits is not None and prev_cam == rec.camera_id:
            dist = int(np.count_nonzero(bits != prev_bits))
        else:
            dist = None
        rows.append({
            "file_path": rec.file_path, "camera_id": int(rec.camera_id),
            "brightness": brightness, "contrast": contrast, "blur_score": blur,
            "hash_dist_prev": dist, "quality_error": error,
        })
        if bits is not None:
            prev_bits, prev_cam = bits, rec.camera_id

    q = pd.DataFrame(rows)
    q["is_dark"] = q["brightness"] < DARK_BRIGHTNESS
    q["is_blurry"] = q["blur_score"] < BLUR_LAPLACIAN_VAR
    q["is_duplicate_of_prev"] = q["hash_dist_prev"].le(DUPLICATE_HASH_DIST).fillna(False)

 
    frozen = q.groupby("camera_id")["is_duplicate_of_prev"].mean().rename("camera_duplicate_share")
    q = q.merge(frozen, on="camera_id", how="left")
    q["camera_possibly_frozen"] = q["camera_duplicate_share"] > 0.50

   
    q["blur_pct_in_camera"] = q.groupby("camera_id")["blur_score"].rank(pct=True)
    q["quality_flag"] = np.select(
        [q["quality_error"].notna(), q["is_dark"], q["is_blurry"]],
        ["error", "dark_or_night", "blurry"], default="ok")
  
    q["low_confidence_frame"] = q["quality_flag"] != "ok"

    q.to_parquet(DATA_DIR / "image_quality.parquet", index=False)
    q.to_csv(DATA_DIR / "image_quality_audit.csv", index=False)

    print("\nIMAGE QUALITY COMPLETE")
    print(f"Images analysed        : {len(q):,}")
    print(q["quality_flag"].value_counts().to_string())
    print(f"Duplicate-of-previous  : {int(q['is_duplicate_of_prev'].sum()):,}")
    print(f"Possibly frozen cams   : {int(q.groupby('camera_id')['camera_possibly_frozen'].first().sum())}")
    print(f"Brightness percentiles : {q['brightness'].quantile([.05, .25, .5, .75, .95]).round(0).tolist()}")
    print(f"Blur percentiles       : {q['blur_score'].quantile([.05, .25, .5, .75, .95]).round(0).tolist()}")
    print("Check a few 'dark_or_night' and 'blurry' images by eye; adjust thresholds at the top if needed.")


if __name__ == "__main__":
    main()
