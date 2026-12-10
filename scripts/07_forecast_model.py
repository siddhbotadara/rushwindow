from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR

MODELS_DIR = ROOT / "models"
PLANNER_FEATURES = ["cam_code", "tod", "is_offday", "precip", "pm25", "lat", "lon"]
FORECAST_FEATURES = PLANNER_FEATURES + ["lag_1h", "lag_90m", "recent_mean", "prev_day_same_bin"]


def make_model(n_features, cat_idx):
    mask = [i in cat_idx for i in range(n_features)]
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, min_samples_leaf=20,
                                         categorical_features=mask, random_state=0)


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p) if np.var(y) > 0 else np.nan}


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    b = pd.read_parquet(DATA_DIR / "camera_bin.parquet")
    b = b.dropna(subset=["traffic_score", "lat", "lon"]).copy()
    cams = sorted(b["camera_id"].unique())
    cam_codes = {int(c): i for i, c in enumerate(cams)}
    b["cam_code"] = b["camera_id"].map(cam_codes)
    b["bin_idx"] = b["hour"] * 2 + b["bin_start"].dt.minute // 30
    b["is_offday"] = b["is_offday"].astype(int)
    b["precip"] = b["precip"].fillna(0.0)
    pm_median = float(b["pm25"].median()) if b["pm25"].notna().any() else 25.0
    b["pm25"] = b["pm25"].fillna(pm_median)

    
    dates = sorted(b["date"].unique())
    lo, hi = int(b["bin_idx"].min()), int(b["bin_idx"].max())
    grid = pd.MultiIndex.from_product([cams, dates, range(lo, hi + 1)], names=["camera_id", "date", "bin_idx"])
    full = b.set_index(["camera_id", "date", "bin_idx"])[["traffic_score"]].reindex(grid).reset_index()
    grp = full.groupby(["camera_id", "date"])["traffic_score"]
    full["lag_1h"] = grp.shift(2)      
    full["lag_90m"] = grp.shift(3)
    full["recent_mean"] = pd.concat([grp.shift(2), grp.shift(3), grp.shift(4)], axis=1).mean(axis=1)
    pivot = full.pivot_table(index=["camera_id", "bin_idx"], columns="date", values="traffic_score")
    prev = (pivot.shift(1, axis=1).reset_index()
            .melt(id_vars=["camera_id", "bin_idx"], var_name="date", value_name="prev_day_same_bin"))
    b = b.merge(full[["camera_id", "date", "bin_idx", "lag_1h", "lag_90m", "recent_mean"]],
                on=["camera_id", "date", "bin_idx"], how="left").merge(prev, on=["camera_id", "date", "bin_idx"], how="left")

    
    oof = []
    for day in dates:
        tr, te = b[b["date"] != day], b[b["date"] == day].copy()
        if len(te) == 0 or len(tr) == 0:
            continue
        for name, feats in [("pred_planner", PLANNER_FEATURES), ("pred_forecast", FORECAST_FEATURES)]:
            m = make_model(len(feats), {0}).fit(tr[feats], tr["traffic_score"])
            te[name] = np.clip(m.predict(te[feats]), 0, 100)
        profile = tr.groupby(["camera_id", "bin_idx"])["traffic_score"].mean().rename("base_profile").reset_index()
        te = te.merge(profile, on=["camera_id", "bin_idx"], how="left")
        te["base_profile"] = te["base_profile"].fillna(tr["traffic_score"].mean())
        te["base_persistence"] = te["lag_1h"].fillna(te["base_profile"])
        te["base_global_mean"] = tr["traffic_score"].mean()
        oof.append(te)
    oof = pd.concat(oof, ignore_index=True)
    keep = ["camera_id", "camera_label", "date", "hour", "bin_idx", "bin_start", "tod", "is_offday", "precip",
            "traffic_score", "pred_planner", "pred_forecast", "base_profile", "base_persistence", "base_global_mean"]
    oof[keep].to_parquet(DATA_DIR / "forecast_eval.parquet", index=False)

    rows = []
    thr = float(b["traffic_score"].quantile(0.75))
    for label, col in [("Baseline: global mean", "base_global_mean"), ("Baseline: same camera & time (typical profile)", "base_profile"),
                       ("Baseline: persistence (bin 1 h earlier)", "base_persistence"),
                       ("Model: planner (no lags)", "pred_planner"), ("Model: 30-min-ahead forecast", "pred_forecast")]:
        r = metrics(oof["traffic_score"], oof[col])
        try:
            r["AUC_high_exposure"] = roc_auc_score(oof["traffic_score"] >= thr, oof[col])
        except ValueError:
            r["AUC_high_exposure"] = np.nan
        r["model"] = label
        rows.append(r)
    mt = pd.DataFrame(rows)[["model", "MAE", "RMSE", "R2", "AUC_high_exposure"]]
    mt.to_csv(DATA_DIR / "model_metrics.csv", index=False)
    by_day = pd.DataFrame([{
        "date": day, "bins": len(d),
        "MAE_planner": mean_absolute_error(d["traffic_score"], d["pred_planner"]),
        "MAE_forecast": mean_absolute_error(d["traffic_score"], d["pred_forecast"]),
        "MAE_typical_profile": mean_absolute_error(d["traffic_score"], d["base_profile"])}
        for day, d in oof.groupby("date")])
    by_day.to_csv(DATA_DIR / "model_metrics_by_day.csv", index=False)

    
    last = dates[-1]
    tr, te = b[b["date"] != last], b[b["date"] == last]
    m = make_model(len(FORECAST_FEATURES), {0}).fit(tr[FORECAST_FEATURES], tr["traffic_score"])
    pi = permutation_importance(m, te[FORECAST_FEATURES], te["traffic_score"], n_repeats=5, random_state=0,
                                scoring="neg_mean_absolute_error")
    pd.DataFrame({"feature": FORECAST_FEATURES, "importance_mae_increase": pi.importances_mean}).sort_values(
        "importance_mae_increase", ascending=False).to_csv(DATA_DIR / "feature_importance.csv", index=False)

    
    final = make_model(len(PLANNER_FEATURES), {0}).fit(b[PLANNER_FEATURES], b["traffic_score"])
    sun_info = {"sunrise_h": 6.1, "sunset_h": 18.6}
    sun_path = DATA_DIR / "sun_times_daily.parquet"
    if sun_path.exists():
        s = pd.read_parquet(sun_path)
        sun_info = {"sunrise_h": float((pd.to_datetime(s["sunrise"]).dt.hour + pd.to_datetime(s["sunrise"]).dt.minute / 60).median()),
                    "sunset_h": float((pd.to_datetime(s["sunset"]).dt.hour + pd.to_datetime(s["sunset"]).dt.minute / 60).median())}
    joblib.dump({"model": final, "features": PLANNER_FEATURES, "cam_codes": cam_codes, "pm25_median": pm_median,
                 "tod_min": float(b["tod"].min()), "tod_max": float(b["tod"].max()), **sun_info}, MODELS_DIR / "planner.joblib")

    print("MODEL EVALUATION (leave-one-day-out, traffic score 0-100)")
    print(mt.round(3).to_string(index=False))
    print(f"\nSaved: {DATA_DIR / 'model_metrics.csv'}, {MODELS_DIR / 'planner.joblib'}")
    print("Next: streamlit run app.py")


if __name__ == "__main__":
    main()
