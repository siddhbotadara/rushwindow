from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium

from rei import (DEFAULT_WEIGHTS, LABELS, compute_rei, rain_component, air_component,
                 rei_from_traffic_score, PM25_FULL, RAIN_FULL_MM)

ROOT = Path(__file__).resolve().parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"

st.set_page_config(page_title="RushWindow | Bangkok rider exposure", page_icon="🏍️", layout="wide")


@st.cache_data(show_spinner=False)
def pq(name):
    p = DATA / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def csv(name):
    p = DATA / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def js(name):
    p = DATA / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource(show_spinner=False)
def planner():
    p = MODELS / "planner.joblib"
    return joblib.load(p) if p.exists() else None


bins = pq("camera_bin.parquet")
if bins is None:
    st.error("Analysis outputs not found. Run scripts 05, 06 and 07 (see README), then restart the dashboard.")
    st.stop()
bins = bins.copy()
bins["camera_label"] = bins["camera_label"].fillna(bins["camera_id"].astype(str))
cam_summary, clusters = csv("camera_summary.csv"), csv("camera_clusters.csv")
hourly, insights = csv("hourly_profile.csv"), csv("insights.csv")
audit, scales = js("pipeline_audit.json") or {}, js("rei_scales.json") or {}
rain, air = js("rain_effect.json") or {}, js("air_effect.json") or {}
ext_status = csv("external_sources_status.csv")
low_cut, high_cut = scales.get("rei_q33", 35.0), scales.get("rei_q66", 50.0)
hour_lo, hour_hi = int(bins["hour"].min()), int(bins["hour"].max())
cam_names = bins.drop_duplicates("camera_id").set_index("camera_id")["camera_label"].to_dict()


def hh(h):
    return f"{int(h):02d}:00"


def level(v):
    return "Lower than usual" if v < low_cut else ("Higher than usual" if v >= high_cut else "Typical")


PAGES = ["🏠 Overview", "🧹 Data quality & cleaning", "🗺️ Exposure map", "⏱️ Time patterns", "🌧️ Weather & air",
         "🛣️ Road context", "🧩 Camera profiles", "🔮 Forecast & model", "🚨 Anomalies", "🧭 Plan my ride", "💡 Insights & methods"]
with st.sidebar:
    st.title("RushWindow")
    st.caption("Rider exposure from Bangkok CCTV")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.subheader("Global filters")
    dates = sorted(bins["date"].unique())
    sel_dates = st.multiselect("Dates", dates, default=dates)
    day_type = st.radio("Day type", ["All", "Weekday", "Weekend / holiday"], horizontal=True)
    hr = st.slider("Hours", hour_lo, hour_hi, (hour_lo, hour_hi))
    st.caption("Filters apply to the map, patterns, weather and road pages.")
    st.divider()
    st.caption("Historical snapshots (25-31 Aug 2026), not live traffic. REI is exposure, not crash risk.")

f = bins[bins["date"].isin(sel_dates) & bins["hour"].between(hr[0], hr[1])]
if day_type != "All":
    f = f[f["day_type"] == day_type]
if f.empty:
    st.warning("No data for the current filters.")
    st.stop()

st.title("RushWindow")
st.caption("Bangkok CCTV · Rider Exposure Index (REI) · when and where is riding most demanding?")


if page == PAGES[0]:
    c = st.columns(5)
    c[0].metric("Camera-bins (30 min)", f"{len(f):,}")
    c[1].metric("Cameras", f"{f['camera_id'].nunique()}")
    c[2].metric("Vehicles detected", f"{int(f['total_vehicles'].sum()):,}")
    c[3].metric("Motorcycle share", f"{f['motos'].sum() / max(f['total_vehicles'].sum(), 1) * 100:.1f}%")
    c[4].metric("Mean REI (0-100)", f"{f['rei'].mean():.1f}")
    st.markdown("### The idea")
    st.write("Delivery and commuter riders feel traffic differently from drivers: heavy vehicles, crowding, rain, darkness and "
             "dirty air all raise the demands of a ride. RushWindow turns raw CCTV snapshots into a **Rider Exposure Index** per "
             "camera and 30-minute window, then shows when and where it is lower or higher, and lets a rider plan around it.")
    st.markdown("### Pipeline")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontsize=11];
      A [label="BMA CCTV\\n61k images, 100 cams"]; B [label="Index + timestamps\\n(01)"]; C [label="Quality flags\\nnight / blur / frozen (02b)"];
      D [label="YOLOv8m vehicle\\ndetection (03)"]; E [label="Open-Meteo weather\\nair quality, sunrise (04, 04b)"];
      F [label="OpenStreetMap roads\\n+ Thai holidays (04)"]; G [label="Feature build\\nREI components (05)"];
      H [label="Analysis: clusters, tests,\\nanomalies (06)"]; I [label="Forecast models\\nleave-one-day-out (07)"]; J [label="Streamlit dashboard\\n+ Plan my ride"];
      A->B->D->G; A->C->G; E->G; F->G; G->H->J; G->I->J; }""")
    left, right = st.columns(2)
    with left:
        st.markdown("### Data sources used")
        if ext_status is not None:
            st.dataframe(ext_status[["source", "status", "records"]], hide_index=True, use_container_width=True)
        st.caption("Plus the BMA CCTV image scrape (required task) and YOLOv8 detections derived from it.")
    with right:
        st.markdown("### Citywide REI by hour")
        if hourly is not None:
            fig = px.line(hourly, x="hour", y="rei", color="day_type", markers=True,
                          labels={"hour": "Hour", "rei": "Mean REI", "day_type": ""})
            fig.update_xaxes(dtick=1)
            st.plotly_chart(fig, use_container_width=True)
    if insights is not None:
        st.markdown("### Headline findings")
        for r in insights.head(5).itertuples():
            st.info(f"**{r.headline}**  \n{r.detail}")

elif page == PAGES[1]:
    st.subheader("From raw images to clean data")
    st.write("Every cleaning decision below is applied in the pipeline and reflected in the numbers.")
    if audit:
        c = st.columns(4)
        c[0].metric("Images indexed", f"{audit.get('indexed_images', 0):,}")
        c[1].metric("Detection records used", f"{audit.get('detection_records_used', 0):,}")
        c[2].metric("Low-confidence frames", f"{audit.get('low_confidence_frames_pct', 0)}%")
        c[3].metric("Cameras excluded (frozen)", f"{audit.get('cameras_excluded', 0)}")
    st.markdown("""
| Step | What it does | Why |
|---|---|---|
| Timestamp parsing | Reads the date/time from the filename (never from file-modified time) | Copying files changes modified time and would invent false patterns |
| Corrupt-file check | Verifies every image opens | Broken files would crash or distort detection |
| Brightness flag | Marks night / low-light frames | Detectors miss vehicles in the dark, so counts there are lower bounds |
| Blur flag | Laplacian sharpness, plus camera-relative sharpness | Soft images (rain, fog, low-res cameras) under-count vehicles |
| Duplicate / frozen detection | Perceptual hash between consecutive frames | A frozen camera repeats one scene and would fake a stable pattern |
| Per-camera normalisation | Crowding is a percentile within each camera's own week | Cameras differ in angle and field of view, so raw counts are not comparable |
| Frame-level to 30-min bins | Aggregates frames and joins weather, air, sun and road data | Gives one consistent camera x time table |
""")
    qh = csv("quality_by_hour.csv")
    c1, c2 = st.columns(2)
    if qh is not None:
        with c1:
            fig = px.bar(qh, x="hour", y=["low_conf_pct", "dark_pct"], barmode="group",
                         labels={"value": "% of frames", "hour": "Hour", "variable": ""}, title="Share of dark / low-confidence frames by hour")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.line(qh, x="hour", y="mean_vehicles", markers=True, title="Mean vehicles detected per frame, by hour",
                          labels={"mean_vehicles": "Vehicles per frame", "hour": "Hour"})
            st.plotly_chart(fig, use_container_width=True)
    img = pq("image_level_enriched.parquet")
    if img is not None:
        c1, c2 = st.columns(2)
        with c1:
            vc = img["quality_flag"].value_counts().reset_index()
            vc.columns = ["flag", "frames"]
            st.plotly_chart(px.pie(vc, names="flag", values="frames", title="Frame quality flags", hole=0.45), use_container_width=True)
        with c2:
            sample = img.sample(min(len(img), 6000), random_state=0)
            st.plotly_chart(px.histogram(sample, x="brightness", nbins=40, title="Brightness distribution (0 = black, 255 = white)"),
                            use_container_width=True)
    ex = csv("cameras_excluded.csv")
    if ex is not None and len(ex):
        st.markdown("**Cameras excluded as possibly frozen**")
        st.dataframe(ex, hide_index=True, use_container_width=True)
    st.markdown("### Detector audit samples")
    samples = sorted((REPORTS / "annotated_sample").glob("*.jpg"))[:12]
    if samples:
        cols = st.columns(4)
        for i, p in enumerate(samples):
            cols[i % 4].image(str(p), caption=p.stem[:30], use_container_width=True)
    mv = csv("validation_results.csv")
    if mv is not None:
        st.markdown("### Hand-count validation")
        st.dataframe(mv, hide_index=True, use_container_width=True)

elif page == PAGES[2]:
    st.subheader("Where is riding most demanding?")
    with st.expander("Adjust what matters to you (REI weights)", expanded=False):
        cols = st.columns(len(DEFAULT_WEIGHTS))
        weights = {k: cols[i].slider(LABELS[k].split(" (")[0], 0.0, 1.0, float(v), 0.05, key=f"w_{k}")
                   for i, (k, v) in enumerate(DEFAULT_WEIGHTS.items())}
        st.caption("Weights are re-normalised to sum to 1. Defaults: crowding 0.30, heavy 0.15, motorcycle mix 0.15, visibility 0.15, rain 0.10, air 0.10, road 0.05.")
    g = f.copy()
    g["rei_custom"] = compute_rei(g, weights)
    camagg = g.groupby("camera_id").agg(label=("camera_label", "first"), lat=("lat", "first"), lon=("lon", "first"),
                                        rei=("rei_custom", "mean"), heavy=("heavy", "sum"), motos=("motos", "sum"),
                                        total=("total_vehicles", "sum"), road=("nearest_highway_type", "first")).reset_index()
    camagg["moto_pct"] = camagg["motos"] / camagg["total"].replace(0, np.nan) * 100
    camagg["heavy_pct"] = camagg["heavy"] / camagg["total"].replace(0, np.nan) * 100
    q1, q2, q3 = camagg["rei"].quantile([0.25, 0.5, 0.75])
    colour = lambda v: "green" if v < q1 else ("orange" if v < q3 else "red")
    m = folium.Map(location=[camagg["lat"].mean(), camagg["lon"].mean()], zoom_start=11, tiles="OpenStreetMap")
    for r in camagg.dropna(subset=["lat", "lon"]).itertuples():
        folium.CircleMarker([r.lat, r.lon], radius=7, color=colour(r.rei), fill=True, fill_opacity=0.8,
                            tooltip=f"{r.label}: REI {r.rei:.0f}",
                            popup=folium.Popup(f"<b>{r.label}</b><br>REI {r.rei:.1f}<br>Motorcycles {r.moto_pct:.1f}%<br>"
                                               f"Heavy vehicles {r.heavy_pct:.1f}%<br>Road: {r.road}", max_width=260)).add_to(m)
    st_folium(m, use_container_width=True, height=480, returned_objects=[])
    st.caption(f"Green = lowest quarter of cameras, red = highest quarter (cut-offs {q1:.0f} / {q3:.0f}). Filters in the sidebar apply.")
    left, right = st.columns(2)
    show = camagg[["label", "rei", "moto_pct", "heavy_pct", "road"]].rename(columns={"label": "Camera", "rei": "REI", "moto_pct": "Motorcycle %",
                                                                                   "heavy_pct": "Heavy %", "road": "OSM road"})
    left.markdown("**Highest exposure**")
    left.dataframe(show.sort_values("REI", ascending=False).head(10).round(1), hide_index=True, use_container_width=True)
    right.markdown("**Lowest exposure**")
    right.dataframe(show.sort_values("REI").head(10).round(1), hide_index=True, use_container_width=True)
    comp = g[list(DEFAULT_WEIGHTS)].mean().rename(index=lambda k: LABELS[k].split(" (")[0]).reset_index()
    comp.columns = ["Component", "Average score (0-1)"]
    st.plotly_chart(px.bar(comp, x="Component", y="Average score (0-1)", title="What drives the index in this view"), use_container_width=True)
    st.download_button("Download camera table (CSV)", show.to_csv(index=False).encode("utf-8-sig"), "rushwindow_cameras.csv", "text/csv")


elif page == PAGES[3]:
    st.subheader("When does exposure change?")
    c1, c2 = st.columns(2)
    hp = f.groupby(["day_type", "hour"], as_index=False).agg(rei=("rei", "mean"), crowding=("c_crowding", "mean"), motos=("motos", "sum"),
                                                           total=("total_vehicles", "sum"), heavy=("heavy", "sum"))
    hp["moto_share"] = hp["motos"] / hp["total"].replace(0, np.nan) * 100
    hp["heavy_share"] = hp["heavy"] / hp["total"].replace(0, np.nan) * 100
    hp["crowding_pct"] = hp["crowding"] * 100
    c1.plotly_chart(px.line(hp, x="hour", y="rei", color="day_type", markers=True, title="Mean REI by hour"), use_container_width=True)
    c2.plotly_chart(px.line(hp, x="hour", y="crowding_pct", color="day_type", markers=True,
                            title="Crowding (percentile of each camera's own load)"), use_container_width=True)
    c1.plotly_chart(px.line(hp, x="hour", y="moto_share", color="day_type", markers=True, title="Motorcycle share of vehicles (%)"), use_container_width=True)
    c2.plotly_chart(px.line(hp, x="hour", y="heavy_share", color="day_type", markers=True, title="Bus + truck share of vehicles (%)"), use_container_width=True)
    st.markdown("**Camera × hour heatmap of REI**")
    sel = st.multiselect("Cameras (empty = top 30 by mean REI)", sorted(cam_names.values()))
    hm = f.copy()
    if sel:
        hm = hm[hm["camera_label"].isin(sel)]
    else:
        top = hm.groupby("camera_label")["rei"].mean().nlargest(30).index
        hm = hm[hm["camera_label"].isin(top)]
    pivot = hm.pivot_table(index="camera_label", columns="hour", values="rei", aggfunc="mean")
    st.plotly_chart(px.imshow(pivot, aspect="auto", color_continuous_scale="YlOrRd", labels=dict(color="REI", x="Hour", y="")), use_container_width=True)
    daily = f.groupby(["date", "weekday"], as_index=False).agg(rei=("rei", "mean"), vehicles=("mean_vehicles", "mean"))
    st.plotly_chart(px.bar(daily, x="date", y="rei", hover_data=["weekday", "vehicles"], title="Mean REI per day"), use_container_width=True)
    ride = csv("ride_windows.csv")
    if ride is not None:
        st.markdown("**Best vs worst hour per camera**")
        r = ride[ride["day_type"] == (day_type if day_type != "All" else "Weekday")].copy()
        r["best"] = r["best_hour"].map(hh)
        r["worst"] = r["worst_hour"].map(hh)
        st.dataframe(r.sort_values("improvement_points", ascending=False)[["camera_label", "best", "best_rei", "worst", "worst_rei", "improvement_points"]]
                     .round(1).head(25), hide_index=True, use_container_width=True)


elif page == PAGES[4]:
    st.subheader("Does rain or air quality change the picture?")
    b2 = f.copy()
    b2["Rain"] = np.where(b2["precip"].fillna(0) >= 0.2, "Rain (≥0.2 mm/h)", "Dry / light")
    c1, c2 = st.columns(2)
    hw = b2.groupby(["hour", "Rain"], as_index=False)["traffic_score"].mean()
    c1.plotly_chart(px.line(hw, x="hour", y="traffic_score", color="Rain", markers=True, title="Traffic score by hour: rain vs dry",
                            labels={"traffic_score": "Traffic score (0-100)"}), use_container_width=True)
    wx = f.groupby(["date", "hour"], as_index=False).agg(precip=("precip", "mean"), pm25=("pm25", "mean"), temp=("temperature", "mean"))
    wx["t"] = pd.to_datetime(wx["date"]) + pd.to_timedelta(wx["hour"], unit="h")
    fig = go.Figure()
    fig.add_bar(x=wx["t"], y=wx["precip"], name="Rain mm/h", marker_color="#4c78a8")
    fig.add_scatter(x=wx["t"], y=wx["pm25"], name="PM2.5", yaxis="y2", line=dict(color="#e45756"))
    fig.update_layout(title="Rain and PM2.5 over the week", yaxis=dict(title="mm/h"), yaxis2=dict(title="PM2.5 µg/m³", overlaying="y", side="right"))
    c2.plotly_chart(fig, use_container_width=True)
    if rain.get("status") == "ok":
        st.success(f"**Rain test:** traffic score moves {rain['mean_diff_points']:+.1f} points in rainy vs dry bins of the same camera and hour "
                   f"(95% CI {rain['ci95_low']:+.1f} to {rain['ci95_high']:+.1f}; Wilcoxon p = {rain['wilcoxon_p']:.3f}; {rain['pairs']} paired camera-hour cells). "
                   f"Rain fell on: {', '.join(rain.get('rainy_dates', []))}.")
        rh = csv("rain_effect_by_hour.csv")
        if rh is not None:
            st.plotly_chart(px.bar(rh, x="hour", y="rain_minus_dry_traffic_points", title="Rain minus dry traffic score, by hour"), use_container_width=True)
    else:
        st.info("No rainy camera-hours with a dry comparison were observed in the selected data.")
    if air.get("status") == "ok":
        st.success(f"**Air quality:** after removing time-of-day, PM2.5 vs traffic score has Spearman ρ = {air['spearman_rho']:+.2f} (n = {air['n']}). "
                   "PM2.5 is part of the REI as rider inhalation exposure.")
    sc = f.groupby(["date", "hour"], as_index=False).agg(pm25=("pm25", "mean"), rei=("rei", "mean"))
    st.plotly_chart(px.scatter(sc, x="pm25", y="rei", color="hour", title="REI vs PM2.5 (each point = date × hour)",
                               labels={"pm25": "PM2.5 µg/m³"}), use_container_width=True)
    st.caption("Weather and air data are city-grid values, not street-level. Comparisons are descriptive: one week cannot separate rain from the day it fell on.")

elif page == PAGES[5]:
    st.subheader("Does the type of road matter?")
    cs = f.groupby("camera_id").agg(label=("camera_label", "first"), road=("nearest_highway_type", "first"), lanes=("nearest_lanes_numeric", "first"),
                                    rei=("rei", "mean"), heavy=("heavy", "sum"), motos=("motos", "sum"), total=("total_vehicles", "sum")).reset_index()
    cs["road"] = cs["road"].fillna("unmapped")
    cs["moto_pct"] = cs["motos"] / cs["total"].replace(0, np.nan) * 100
    cs["heavy_pct"] = cs["heavy"] / cs["total"].replace(0, np.nan) * 100
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.box(cs, x="road", y="rei", points="all", hover_name="label", title="REI by OpenStreetMap road class"), use_container_width=True)
    c2.plotly_chart(px.box(cs, x="road", y="moto_pct", points="all", hover_name="label", title="Motorcycle share by road class (%)"), use_container_width=True)
    c1.plotly_chart(px.box(cs, x="road", y="heavy_pct", points="all", hover_name="label", title="Heavy-vehicle share by road class (%)"), use_container_width=True)
    ln = cs.dropna(subset=["lanes"])
    if len(ln):
        c2.plotly_chart(px.scatter(ln, x="lanes", y="rei", hover_name="label", color="road", title="REI vs mapped lane count"), use_container_width=True)
    else:
        c2.info("Lane counts are rarely tagged in OpenStreetMap near these cameras.")
    st.dataframe(cs[["label", "road", "lanes", "rei", "moto_pct", "heavy_pct"]].round(1).sort_values("rei", ascending=False),
                 hide_index=True, use_container_width=True)
    st.caption("Road class comes from the nearest OSM way within 150 m of each camera; the match is approximate and tags are incomplete (unmapped ≠ small road).")

elif page == PAGES[6]:
    st.subheader("Camera profiles (KMeans clustering)")
    if clusters is None or cam_summary is None:
        st.info("Run script 06 first.")
    else:
        cl = cam_summary.merge(clusters[["camera_id", "cluster_name"]].rename(columns={"cluster_name": "cname"}), on="camera_id")
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(px.scatter(cl, x="pc1", y="pc2", color="cname", hover_name="camera_label", title="Cameras in 2-D (PCA of behaviour features)"),
                        use_container_width=True)
        cs = csv("cluster_summary.csv")
        if cs is not None:
            c2.dataframe(cs.round(1), hide_index=True, use_container_width=True)
        m = folium.Map(location=[cl["lat"].mean(), cl["lon"].mean()], zoom_start=11)
        palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628"]
        order = {n: i for i, n in enumerate(sorted(cl["cname"].unique()))}
        for r in cl.dropna(subset=["lat", "lon"]).itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=6, color=palette[order[r.cname] % 6], fill=True, fill_opacity=0.8,
                                tooltip=f"{r.camera_label}: {r.cname}").add_to(m)
        st_folium(m, use_container_width=True, height=420, returned_objects=[])
        ch = f.merge(clusters[["camera_id", "cluster_name"]], on="camera_id")
        prof = ch.groupby(["cluster_name", "hour"], as_index=False)["c_crowding"].mean()
        prof["crowding_pct"] = prof["c_crowding"] * 100
        st.plotly_chart(px.line(prof, x="hour", y="crowding_pct", color="cluster_name", markers=True, title="Daily crowding shape per profile"),
                        use_container_width=True)
        st.caption("Features: heavy and motorcycle share, weekend change, peak hour, daily swing, morning-vs-evening balance and road class. "
                   "Cluster names are generated from the strongest centroid features.")
        st.dataframe(cl[["camera_label", "cname", "mean_rei", "peak_hour", "weekend_change_pct", "moto_share_pct", "heavy_share_pct"]].round(1),
                     hide_index=True, use_container_width=True)

elif page == PAGES[7]:
    st.subheader("Can we predict the traffic part of the index?")
    mt, ev, fi = csv("model_metrics.csv"), pq("forecast_eval.parquet"), csv("feature_importance.csv")
    if mt is None or ev is None:
        st.info("Run script 07 first.")
    else:
        st.write("Target: traffic score (crowding + heavy-vehicle share + motorcycle mix). Each day is predicted by a model trained on the "
                 "**other** days (leave-one-day-out). Lower MAE is better; a good model must beat the simple baselines.")
        st.dataframe(mt.round(3), hide_index=True, use_container_width=True)
        base = mt.loc[mt["model"].str.contains("typical profile"), "MAE"].iloc[0]
        best = mt[mt["model"].str.startswith("Model")].sort_values("MAE").iloc[0]
        st.success(f"Best model ({best['model']}) has MAE {best['MAE']:.2f} vs {base:.2f} for the typical-profile baseline "
                   f"({(1 - best['MAE'] / base) * 100:+.1f}% error reduction).")
        by_day = csv("model_metrics_by_day.csv")
        c1, c2 = st.columns(2)
        s = ev.sample(min(len(ev), 5000), random_state=0)
        fig = px.scatter(s, x="traffic_score", y="pred_forecast", opacity=0.35, title="Actual vs predicted (held-out days)",
                         labels={"traffic_score": "Actual", "pred_forecast": "Predicted"})
        fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash"))
        c1.plotly_chart(fig, use_container_width=True)
        eh = ev.assign(model=(ev["traffic_score"] - ev["pred_forecast"]).abs(), profile=(ev["traffic_score"] - ev["base_profile"]).abs()) \
               .groupby("hour", as_index=False)[["model", "profile"]].mean()
        c2.plotly_chart(px.line(eh.melt("hour", var_name="method", value_name="MAE"), x="hour", y="MAE", color="method", markers=True,
                                title="Error by hour: model vs typical-profile baseline"), use_container_width=True)
        if by_day is not None:
            st.plotly_chart(px.bar(by_day.melt("date", value_vars=["MAE_planner", "MAE_forecast", "MAE_typical_profile"]), x="date", y="value",
                                   color="variable", barmode="group", title="MAE by held-out day"), use_container_width=True)
        if fi is not None:
            st.plotly_chart(px.bar(fi, x="importance_mae_increase", y="feature", orientation="h", title="Permutation importance (MAE increase when shuffled)"),
                            use_container_width=True)
        st.markdown("**Inspect one camera**")
        cc1, cc2 = st.columns(2)
        cam_sel = cc1.selectbox("Camera", sorted(ev["camera_label"].dropna().unique()), key="fc_cam")
        day_sel = cc2.selectbox("Held-out day", sorted(ev["date"].unique()), key="fc_day")
        one = ev[(ev["camera_label"] == cam_sel) & (ev["date"] == day_sel)].sort_values("tod")
        fig = go.Figure()
        for col, nm in [("traffic_score", "Actual"), ("pred_forecast", "Model forecast"), ("base_profile", "Typical profile")]:
            fig.add_scatter(x=one["tod"], y=one[col], name=nm, mode="lines+markers")
        fig.update_layout(xaxis_title="Hour of day", yaxis_title="Traffic score")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Honest note: one week of data (7 days, one weekend) limits what any model can learn. Rain and PM2.5 effects are learned from few events.")

elif page == PAGES[8]:
    st.subheader("Unusual moments")
    an = csv("anomalies.csv")
    if an is None or an.empty:
        st.info("No anomalies flagged.")
    else:
        an["bin_start"] = pd.to_datetime(an["bin_start"])
        c1, c2 = st.columns(2)
        dirs = c1.multiselect("Direction", ["Busier than usual", "Quieter than usual"], default=["Busier than usual", "Quieter than usual"])
        a = an[an["direction"].isin(dirs)]
        c2.metric("Flagged camera-bins", f"{len(a):,}")
        by = a.groupby(["date", "direction"], as_index=False).size()
        st.plotly_chart(px.bar(by, x="date", y="size", color="direction", title="Anomalies per day"), use_container_width=True)
        st.dataframe(a.head(200)[["camera_label", "bin_start", "traffic_score", "typical", "robust_z", "direction", "precip"]].round(1),
                     hide_index=True, use_container_width=True)
        cam_pick = st.selectbox("Timeline for camera", sorted(a["camera_label"].unique()))
        series = bins[bins["camera_label"] == cam_pick].sort_values("bin_start")
        flagged = a[a["camera_label"] == cam_pick]
        fig = go.Figure()
        fig.add_scatter(x=series["bin_start"], y=series["traffic_score"], mode="lines", name="Traffic score")
        fig.add_scatter(x=flagged["bin_start"], y=flagged["traffic_score"], mode="markers", name="Flagged", marker=dict(size=10, color="red"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Method: robust z-score (median/MAD) against the same camera and time of day on other days; flagged when |z| > 3.5. "
                   "Spikes can be real events, signal changes, camera moves or detector errors.")

elif page == PAGES[9]:
    st.subheader("Plan my ride")
    bundle = planner()
    if bundle is None:
        st.info("Run script 07 first to train the planner model.")
    else:
        st.write("Pick the cameras along your route, a day type and a weather scenario. The planner model predicts the traffic part; "
                 "visibility, rain, air and road class are added as scenario inputs.")
        cams = sorted(cam_names.values())
        c1, c2, c3 = st.columns(3)
        route = c1.multiselect("Cameras on your route (1 to 5)", cams, default=cams[:1], max_selections=5)
        dtype = c2.radio("Day type", ["Weekday", "Weekend / holiday"], horizontal=True, key="plan_day")
        scen = c3.selectbox("Weather", {"Dry": 0.0, "Light rain (1 mm/h)": 1.0, "Moderate rain (3 mm/h)": 3.0, "Heavy rain (8 mm/h)": 8.0}.keys())
        precip = {"Dry": 0.0, "Light rain (1 mm/h)": 1.0, "Moderate rain (3 mm/h)": 3.0, "Heavy rain (8 mm/h)": 8.0}[scen]
        pm25 = st.slider("PM2.5 (µg/m³)", 5, 150, int(round(bundle["pm25_median"])))
        lo_h, hi_h = int(np.ceil(bundle["tod_min"])), int(np.floor(bundle["tod_max"]))
        dur = st.slider("Ride length (hours)", 1, 3, 1)
        if not route:
            st.info("Choose at least one camera.")
        else:
            label_to_id = {v: k for k, v in cam_names.items()}
            frames = []
            for lab in route:
                cid = label_to_id[lab]
                if cid not in bundle["cam_codes"]:
                    continue
                row = bins[bins["camera_id"] == cid].iloc[0]
                tods = np.arange(bundle["tod_min"], bundle["tod_max"] + 0.01, 0.5)
                X = pd.DataFrame({"cam_code": bundle["cam_codes"][cid], "tod": tods, "is_offday": int(dtype != "Weekday"),
                                  "precip": precip, "pm25": pm25, "lat": row["lat"], "lon": row["lon"]})[bundle["features"]]
                ts = np.clip(bundle["model"].predict(X), 0, 100)
                vis = ((tods < bundle["sunrise_h"]) | (tods >= bundle["sunset_h"])).astype(float)
                rei_pred = rei_from_traffic_score(ts, vis, rain_component(np.full(len(tods), precip)), air_component(np.full(len(tods), pm25)),
                                                  np.full(len(tods), row["c_road"]))
                frames.append(pd.DataFrame({"camera": lab, "tod": tods, "hour": np.floor(tods).astype(int), "traffic": ts, "rei": rei_pred}))
            if not frames:
                st.warning("Selected cameras are not in the trained model.")
            else:
                pred = pd.concat(frames)
                hourly_route = pred.groupby("hour", as_index=False)[["rei", "traffic"]].mean()
                obs = bins[bins["camera_label"].isin(route) & (bins["day_type"] == dtype)].groupby("hour", as_index=False)["rei"].mean()
                fig = go.Figure()
                fig.add_scatter(x=hourly_route["hour"], y=hourly_route["rei"], mode="lines+markers", name=f"Predicted ({scen})", line=dict(width=4))
                fig.add_scatter(x=obs["hour"], y=obs["rei"], mode="lines+markers", name="Observed average (all weather)", line=dict(dash="dot"))
                fig.add_hline(y=low_cut, line_dash="dash", line_color="green", annotation_text="lower than usual")
                fig.add_hline(y=high_cut, line_dash="dash", line_color="red", annotation_text="higher than usual")
                fig.update_layout(xaxis_title="Departure hour", yaxis_title="Rider Exposure Index", title="Exposure across the day on your route")
                st.plotly_chart(fig, use_container_width=True)
                vals, hours = hourly_route["rei"].to_numpy(), hourly_route["hour"].to_numpy()
                if len(vals) >= dur:
                    roll = np.array([vals[i:i + dur].mean() for i in range(len(vals) - dur + 1)])
                    b_i, w_i = int(roll.argmin()), int(roll.argmax())
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Best start time", hh(hours[b_i]), f"REI {roll[b_i]:.0f} · {level(roll[b_i])}")
                    m2.metric("Worst start time", hh(hours[w_i]), f"REI {roll[w_i]:.0f} · {level(roll[w_i])}", delta_color="inverse")
                    m3.metric("Possible improvement", f"{roll[w_i] - roll[b_i]:.0f} points")
                    st.success(f"Starting at **{hh(hours[b_i])}** instead of **{hh(hours[w_i])}** lowers average exposure by "
                               f"{(roll[w_i] - roll[b_i]) / roll[w_i] * 100:.0f}% for a {dur}-hour ride in this scenario.")
                st.markdown("**Nearby alternatives**")
                ref = bins[bins["camera_label"] == route[0]].iloc[0]
                camdf = bins.groupby("camera_id").agg(label=("camera_label", "first"), lat=("lat", "first"), lon=("lon", "first"), rei=("rei", "mean")).reset_index()
                camdf["km"] = 111 * np.sqrt((camdf["lat"] - ref["lat"]) ** 2 + (np.cos(np.radians(ref["lat"])) * (camdf["lon"] - ref["lon"])) ** 2)
                st.dataframe(camdf[camdf["label"] != route[0]].nsmallest(5, "km")[["label", "km", "rei"]].rename(
                    columns={"label": "Camera", "km": "Distance (km)", "rei": "Mean REI"}).round(1), hide_index=True, use_container_width=True)
                st.caption("Exposure index, not crash risk or travel time. Predictions come from one week of data; use them to compare windows, not as guarantees.")

else:
    st.subheader("What we found")
    if insights is not None:
        for r in insights.itertuples():
            st.markdown(f"**{r.topic}: {r.headline}**  \n{r.detail}")
    st.divider()
    st.subheader("Rider Exposure Index (REI)")
    st.markdown("""
REI (0-100) = weighted sum of seven components, each scaled 0-1:

| Component | Weight | How it is measured |
|---|---|---|
| Crowding | 0.30 | Camera-relative percentile of vehicle count and box area (0.7 / 0.3) |
| Heavy vehicles | 0.15 | Bus + truck share of detections, scaled by the 95th percentile |
| Motorcycle mix | 0.15 | Motorcycle share of detections, scaled by the 95th percentile |
| Low visibility | 0.15 | 1 if dark or after sunset / before sunrise; 0.5 if unusually blurry for that camera |
| Rain | 0.10 | Precipitation mm/h, 5 mm/h = 1 |
| Air pollution | 0.10 | PM2.5 µg/m³, 75 = 1 |
| Road class | 0.05 | OSM highway type (arterials score higher) |

Weights are design choices, adjustable on the Exposure map page. The traffic score (first three rows) is the modelling target.
""")
    st.subheader("Data sources")
    st.markdown("""
- **BMA Traffic CCTV** images (100 cameras, 25-31 Aug 2026), scraped by the course team
- **Open-Meteo Historical Weather API**: hourly rain and temperature, joined by hour
- **Open-Meteo Air Quality API**: hourly PM2.5 / PM10 / US AQI, joined by hour
- **Open-Meteo daily sunrise / sunset**: separates true night from daytime low light
- **OpenStreetMap Overpass API**: nearest road class, lanes, width per camera
- **Thai public-holiday calendar**: flags holidays (none fall inside this window)
""")
    st.subheader("Limitations")
    st.markdown("""
- One week of data: patterns describe this week, not seasons. Only one weekend is observed.
- Counts come from a pretrained YOLOv8m detector; night, rain and blur reduce recall, so those hours are lower bounds.
- Crowding is relative to each camera's own week; shares and road class carry cross-camera comparison.
- Weather and PM2.5 are city-grid values, not street-level.
- REI is exposure, not accident risk or travel time: no accident or speed data exist in this dataset.
- Rain effects are confounded with the specific days it rained.
""")
    st.subheader("")
    st.write("")
    qa = js("pipeline_audit.json")
    if qa:
        with st.expander("Pipeline audit (raw)"):
            st.json(qa)