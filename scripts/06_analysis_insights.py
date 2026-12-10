from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_DIR
from rei import LABELS, TRAFFIC_WEIGHTS

RAIN_MM = 0.2
ANOMALY_Z = 3.5
rng = np.random.default_rng(0)


def hh(h):
    return f"{int(h):02d}:00"


def main():
    b = pd.read_parquet(DATA_DIR / "camera_bin.parquet")
    img = pd.read_parquet(DATA_DIR / "image_level_enriched.parquet")
    b["camera_label"] = b["camera_label"].fillna(b["camera_id"].astype(str))
    insights = []


    hourly = b.groupby(["day_type", "hour"], as_index=False).agg(
        crowding_pct=("c_crowding", lambda s: s.mean() * 100), traffic_score=("traffic_score", "mean"),
        rei=("rei", "mean"), mean_vehicles=("mean_vehicles", "mean"),
        motos=("motos", "sum"), heavy=("heavy", "sum"), total=("total_vehicles", "sum"),
        low_conf_share=("low_conf_share", "mean"))
    hourly["moto_share_pct"] = np.where(hourly["total"] > 0, hourly["motos"] / hourly["total"] * 100, np.nan)
    hourly["heavy_share_pct"] = np.where(hourly["total"] > 0, hourly["heavy"] / hourly["total"] * 100, np.nan)
    hourly.drop(columns=["motos", "heavy", "total"]).to_csv(DATA_DIR / "hourly_profile.csv", index=False)

    wk = hourly[hourly["day_type"] == "Weekday"]
    off = hourly[hourly["day_type"] != "Weekday"]
    if len(wk):
        pk = wk.loc[wk["crowding_pct"].idxmax()]
        qt = wk.loc[wk["crowding_pct"].idxmin()]
        insights.append(("Rush hour", f"Weekday crowding peaks around {hh(pk['hour'])}",
                         f"Citywide, cameras sit at their {pk['crowding_pct']:.0f}th percentile of load on average at {hh(pk['hour'])}, versus "
                         f"{qt['crowding_pct']:.0f}th at {hh(qt['hour'])} (the quietest observed weekday hour)."))
    if len(off) and len(wk):
        insights.append(("Weekend", "Weekend and weekday shapes differ",
                         f"Peak weekend hour is {hh(off.loc[off['crowding_pct'].idxmax(), 'hour'])} "
                         f"versus {hh(wk.loc[wk['crowding_pct'].idxmax(), 'hour'])} on weekdays."))

    
    cam_hour = b.groupby(["camera_id", "hour"])["c_crowding"].mean().unstack("hour")
    cam = b.groupby("camera_id").agg(
        camera_label=("camera_label", "first"), lat=("lat", "first"), lon=("lon", "first"),
        highway=("nearest_highway_type", "first"), lanes=("nearest_lanes_numeric", "first"),
        mean_rei=("rei", "mean"), mean_traffic=("traffic_score", "mean"),
        heavy=("heavy", "sum"), motos=("motos", "sum"), total=("total_vehicles", "sum"),
        dark_share=("dark_share", "mean"), low_conf=("low_conf_share", "mean"), c_road=("c_road", "first"))
    cam["heavy_share_pct"] = np.where(cam["total"] > 0, cam["heavy"] / cam["total"] * 100, np.nan)
    cam["moto_share_pct"] = np.where(cam["total"] > 0, cam["motos"] / cam["total"] * 100, np.nan)
    cam["peak_hour"] = cam_hour.idxmax(axis=1)
    cam["quiet_hour"] = cam_hour.idxmin(axis=1)
    cam["amplitude"] = (cam_hour.max(axis=1) - cam_hour.min(axis=1)) * 100
    hrs = cam_hour.columns
    morning, evening = [h for h in hrs if h < 10], [h for h in hrs if h >= 16]
    cam["am_minus_pm"] = (cam_hour[morning].mean(axis=1) - cam_hour[evening].mean(axis=1)) * 100 if morning and evening else 0.0
    veh = b.groupby(["camera_id", "is_offday"])["mean_vehicles"].mean().unstack("is_offday")
    if True in veh.columns and False in veh.columns:
        cam["weekend_change_pct"] = ((veh[True] / veh[False].replace(0, np.nan)) - 1) * 100
    else:
        cam["weekend_change_pct"] = np.nan
    cam = cam.reset_index()

   
    feat_cols = ["heavy_share_pct", "moto_share_pct", "weekend_change_pct", "peak_hour", "amplitude", "am_minus_pm", "c_road"]
    feat_names = {"heavy_share_pct": "heavy-vehicle share", "moto_share_pct": "motorcycle share",
                  "weekend_change_pct": "weekend change", "peak_hour": "later peak hour",
                  "amplitude": "strong daily swing", "am_minus_pm": "morning-heavy", "c_road": "arterial road"}
    X = cam[feat_cols].copy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    Z = StandardScaler().fit_transform(X)
    best_k, best_s, best_model = 3, -1, None
    for k in range(3, min(7, len(cam))):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        s = silhouette_score(Z, km.labels_)
        if s > best_s:
            best_k, best_s, best_model = k, s, km
    cam["cluster"] = best_model.labels_
    pcs = PCA(n_components=2, random_state=0).fit_transform(Z)
    cam["pc1"], cam["pc2"] = pcs[:, 0], pcs[:, 1]
    centroids = pd.DataFrame(best_model.cluster_centers_, columns=feat_cols)
    names = {}
    for c, row in centroids.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index)[:2]
        parts = [("high " if v > 0 else "low ") + feat_names[k] for k, v in top.items()]
        names[c] = f"Profile {c + 1}: " + ", ".join(parts)
    cam["cluster_name"] = cam["cluster"].map(names)
    cam.to_csv(DATA_DIR / "camera_summary.csv", index=False)
    cam[["camera_id", "camera_label", "cluster", "cluster_name", "pc1", "pc2"]].to_csv(DATA_DIR / "camera_clusters.csv", index=False)
    csum = cam.groupby("cluster_name").agg(cameras=("camera_id", "count"), mean_rei=("mean_rei", "mean"),
                                           heavy_pct=("heavy_share_pct", "mean"), moto_pct=("moto_share_pct", "mean"),
                                           weekend_change_pct=("weekend_change_pct", "mean"),
                                           peak_hour=("peak_hour", "median")).reset_index()
    csum.to_csv(DATA_DIR / "cluster_summary.csv", index=False)
    insights.append(("Clusters", f"{best_k} camera profiles found (silhouette {best_s:.2f})",
                     "; ".join(f"{r.cluster_name} ({r.cameras} cams)" for r in csum.itertuples())))

 
    wc = cam["weekend_change_pct"].dropna()
    if len(wc):
        up = cam.loc[cam["weekend_change_pct"].idxmax()]
        insights.append(("Weekend", f"Median camera sees {wc.median():+.0f}% vehicles per frame on weekend days",
                         f"{int((wc > 0).sum())} of {len(wc)} cameras are busier on the weekend. Largest increase: "
                         f"{up['camera_label']} ({up['weekend_change_pct']:+.0f}%)."))

    
    b["rainy"] = b["precip"].fillna(0) >= RAIN_MM
    rain = {"status": "no rain observed", "rainy_bins": int(b["rainy"].sum()), "total_bins": int(len(b))}
    g = b.groupby(["camera_id", "hour", "rainy"])["traffic_score"].mean().unstack("rainy")
    if True in g.columns and False in g.columns:
        pairs = g.dropna(subset=[True, False])
        diff = (pairs[True] - pairs[False])
        if len(diff) >= 10:
            boot = [rng.choice(diff.values, len(diff)).mean() for _ in range(1000)]
            try:
                p = float(stats.wilcoxon(diff.values).pvalue)
            except ValueError:
                p = float("nan")
            rain = {"status": "ok", "pairs": int(len(diff)), "mean_diff_points": float(diff.mean()),
                    "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5)),
                    "wilcoxon_p": p, "rainy_bins": int(b["rainy"].sum()), "total_bins": int(len(b)),
                    "rainy_dates": sorted(b.loc[b["rainy"], "date"].unique().tolist())}
            diff.groupby(level="hour").mean().rename("rain_minus_dry_traffic_points").reset_index().to_csv(
                DATA_DIR / "rain_effect_by_hour.csv", index=False)
            sig = "statistically detectable" if p < 0.05 else "not statistically clear"
            insights.append(("Rain", f"Rain shifts the traffic score by {diff.mean():+.1f} points ({sig})",
                             f"Paired comparison of {len(diff)} camera-hour cells with both rainy and dry bins; "
                             f"95% bootstrap CI [{rain['ci95_low']:+.1f}, {rain['ci95_high']:+.1f}], Wilcoxon p={p:.3f}. "
                             "Descriptive only: rain is confounded with the specific days it fell on."))
    (DATA_DIR / "rain_effect.json").write_text(json.dumps(rain, indent=2), encoding="utf-8")

    
    city = b.groupby(["date", "hour"], as_index=False).agg(traffic=("traffic_score", "mean"), pm25=("pm25", "mean")).dropna()
    air = {"status": "unavailable"}
    if len(city) > 30:
        city["traffic_res"] = city["traffic"] - city.groupby("hour")["traffic"].transform("mean")
        city["pm25_res"] = city["pm25"] - city.groupby("hour")["pm25"].transform("mean")
        rho, p = stats.spearmanr(city["pm25_res"], city["traffic_res"])
        air = {"status": "ok", "spearman_rho": float(rho), "p": float(p), "n": int(len(city)),
               "pm25_min": float(city["pm25"].min()), "pm25_max": float(city["pm25"].max())}
        insights.append(("Air quality", f"PM2.5 vs traffic: rho={rho:+.2f} after removing time-of-day (n={len(city)})",
                         f"PM2.5 ranged {air['pm25_min']:.0f}-{air['pm25_max']:.0f} ug/m3 during the window. A weak link is expected "
                         "from one week of data; PM2.5 is used in the REI as rider inhalation exposure, not as a traffic predictor."))
    (DATA_DIR / "air_effect.json").write_text(json.dumps(air, indent=2), encoding="utf-8")

   
    b["tod_idx"] = b["hour"] * 2 + b["bin_start"].dt.minute // 30
    grp = b.groupby(["camera_id", "tod_idx"])["traffic_score"]
    b["typical"] = grp.transform("median")
    mad = grp.transform(lambda s: (s - s.median()).abs().median())
    cnt = grp.transform("count")
    b["robust_z"] = 0.6745 * (b["traffic_score"] - b["typical"]) / mad.replace(0, np.nan)
    an = b[(b["robust_z"].abs() > ANOMALY_Z) & (cnt >= 5)].copy()
    an["direction"] = np.where(an["robust_z"] > 0, "Busier than usual", "Quieter than usual")
    an = an.sort_values("robust_z", key=lambda s: -s.abs())
    an[["camera_id", "camera_label", "bin_start", "date", "hour", "traffic_score", "typical", "robust_z", "direction",
        "precip", "n_frames"]].to_csv(DATA_DIR / "anomalies.csv", index=False)
    if len(an):
        t = an.iloc[0]
        insights.append(("Anomalies", f"{len(an)} unusual camera-bins flagged (|robust z| > {ANOMALY_Z})",
                         f"Strongest: {t['camera_label']} on {t['date']} at {t['bin_start']:%H:%M} ({t['direction'].lower()}, z={t['robust_z']:+.1f})."))

  
    rw = b.groupby(["camera_id", "camera_label", "day_type", "hour"], as_index=False)["rei"].mean()
    best = rw.loc[rw.groupby(["camera_id", "day_type"])["rei"].idxmin()].rename(columns={"hour": "best_hour", "rei": "best_rei"})
    worst = rw.loc[rw.groupby(["camera_id", "day_type"])["rei"].idxmax()].rename(columns={"hour": "worst_hour", "rei": "worst_rei"})
    windows = best.merge(worst[["camera_id", "day_type", "worst_hour", "worst_rei"]], on=["camera_id", "day_type"])
    windows["improvement_points"] = windows["worst_rei"] - windows["best_rei"]
    windows.to_csv(DATA_DIR / "ride_windows.csv", index=False)
    city_rei = b.groupby(["day_type", "hour"])["rei"].mean().reset_index()
    for dt_name, sub in city_rei.groupby("day_type"):
        lo, hi = sub.loc[sub["rei"].idxmin()], sub.loc[sub["rei"].idxmax()]
        insights.append(("Ride timing", f"{dt_name}: lowest citywide exposure at {hh(lo['hour'])}, highest at {hh(hi['hour'])}",
                         f"Mean REI {lo['rei']:.0f} vs {hi['rei']:.0f}. Evening and night hours score higher mainly through the low-visibility component."))
    top = cam.sort_values("mean_rei", ascending=False).head(5)
    insights.append(("Hotspots", "Highest average Rider Exposure Index",
                     "; ".join(f"{r.camera_label} ({r.mean_rei:.0f})" for r in top.itertuples())))
    mo = cam.sort_values("moto_share_pct", ascending=False).iloc[0]
    insights.append(("Motorcycles", f"Overall motorcycle share is {cam['motos'].sum() / max(cam['total'].sum(), 1) * 100:.1f}% of detected vehicles",
                     f"Highest at {mo['camera_label']} ({mo['moto_share_pct']:.1f}%). Detectors under-count small motorcycles in blurry or "
                     "distant views, so treat this as a lower bound."))

   
    road = cam.assign(highway=cam["highway"].fillna("unmapped")).groupby("highway").agg(
        cameras=("camera_id", "count"), mean_rei=("mean_rei", "mean"), heavy_pct=("heavy_share_pct", "mean"),
        moto_pct=("moto_share_pct", "mean")).reset_index()
    road.to_csv(DATA_DIR / "road_summary.csv", index=False)

    
    qh = img.groupby("hour").agg(frames=("file_path", "count"), low_conf_pct=("low_confidence_frame", lambda s: s.mean() * 100),
                                 dark_pct=("is_dark_or_night", lambda s: s.mean() * 100),
                                 mean_vehicles=("vehicles_total", "mean")).reset_index()
    qh.to_csv(DATA_DIR / "quality_by_hour.csv", index=False)
    worst_q = qh.loc[qh["low_conf_pct"].idxmax()]
    insights.append(("Data quality", f"{img['low_confidence_frame'].mean() * 100:.0f}% of frames flagged low-confidence (dark or blurry)",
                     f"Worst hour is {hh(worst_q['hour'])} ({worst_q['low_conf_pct']:.0f}%). Counts there are likely under-estimates; "
                     "the dashboard shows this share next to every pattern."))

    pd.DataFrame(insights, columns=["topic", "headline", "detail"]).to_csv(DATA_DIR / "insights.csv", index=False)
    print("ANALYSIS COMPLETE")
    for t, h_, d in insights:
        print(f"- [{t}] {h_}")
    print("Next: python scripts/07_forecast_model.py")


if __name__ == "__main__":
    main()
