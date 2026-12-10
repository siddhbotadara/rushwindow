# I dont use this file for now
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR, REPORTS_DIR

SAMPLE = DATA_DIR / "validation_sample.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    if a.make:
        img = pd.read_parquet(DATA_DIR / "image_level_enriched.parquet")
        img = img[img["vehicles_total"] > 0]
        day, night = img[~img["is_dark_or_night"]], img[img["is_dark_or_night"]]
        pick = pd.concat([day.sample(min(len(day), a.n * 2 // 3), random_state=1),
                          night.sample(min(len(night), a.n - a.n * 2 // 3), random_state=1)]).reset_index(drop=True)
        out = REPORTS_DIR / "validation_images"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, r in pick.iterrows():
            name = f"val_{i:02d}{Path(r['file_path']).suffix}"
            shutil.copy(r["file_path"], out / name)
            rows.append({"id": i, "image": name, "camera_id": r["camera_id"], "is_dark_or_night": r["is_dark_or_night"],
                         "yolo_cars": r["car_count"], "yolo_motorcycles": r["motorcycle_count"], "yolo_heavy": r["heavy_count"],
                         "manual_cars": np.nan, "manual_motorcycles": np.nan, "manual_heavy": np.nan})
        pd.DataFrame(rows).to_csv(SAMPLE, index=False)
        print(f"Wrote {SAMPLE}. Fill the manual_* columns using the images in {out}, then run --score.")
    elif a.score:
        d = pd.read_csv(SAMPLE).dropna(subset=["manual_cars", "manual_motorcycles", "manual_heavy"])
        if d.empty:
            raise SystemExit("Fill the manual_* columns first.")
        d["yolo_total"] = d[["yolo_cars", "yolo_motorcycles", "yolo_heavy"]].sum(axis=1)
        d["manual_total"] = d[["manual_cars", "manual_motorcycles", "manual_heavy"]].sum(axis=1)
        rows = []
        for label, sub in [("All frames", d), ("Daylight", d[~d["is_dark_or_night"]]), ("Dark / night", d[d["is_dark_or_night"]])]:
            if sub.empty:
                continue
            for cls in ["total", "cars", "motorcycles", "heavy"]:
                y, m = sub[f"yolo_{cls}"], sub[f"manual_{cls}"]
                rows.append({"subset": label, "class": cls, "frames": len(sub), "yolo_sum": int(y.sum()), "manual_sum": int(m.sum()),
                             "bias_%": round((y.sum() - m.sum()) / max(m.sum(), 1) * 100, 1), "MAE_per_frame": round((y - m).abs().mean(), 2),
                             "correlation": round(float(np.corrcoef(y, m)[0, 1]), 2) if len(sub) > 2 and y.std() > 0 and m.std() > 0 else np.nan})
        res = pd.DataFrame(rows)
        res.to_csv(DATA_DIR / "validation_results.csv", index=False)
        print(res.to_string(index=False))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
