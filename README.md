# RushWindow — Bangkok CCTV Historical Traffic Pattern Analysis

RushWindow turns the supplied Bangkok CCTV image folders into structured vehicle-count data, compares each camera with its own historical pattern, and visualizes recurring high-relative-load time windows.

> **Scope discipline:** the CCTV files are still images. The project measures visible vehicle counts and image-based relative-load indicators. It does not measure speed, travel time, delivery earnings, road capacity, or accident risk. It is not a live traffic application.

## Assignment mapping

The 2190513 Data Science project brief requires four components: (1) Data Engineering including cleaning/preparation, (2) Data Science, (3) a visualization module, and (4) analytical insights. It separately requires at least three additional data sources through simple web scraping/APIs; web scraping does not count as the Data Engineering component.

| Brief component | RushWindow implementation |
|---|---|
| 1. Data Engineering | `00_preflight.py`, `01_build_file_index.py`, `02_prepare_metadata.py`, Parquet outputs, validation and data-quality report |
| 2. Data Science | Pretrained YOLO vehicle detection, camera-relative load percentile, camera-day-hour aggregation, repeatability across observed dates, motorcycle composition, descriptive context comparisons |
| 3. Visualization | `app.py` Streamlit dashboard, time charts, camera-hour table, camera map, downloads |
| 4. Insights | `data/findings.csv`, repeatability labels, lower-relative-load candidates, context comparisons, dashboard interpretation |
| Separate web-data requirement | Open-Meteo historical weather, OpenStreetMap Overpass roads, Nager.Date Thailand public holidays |

## Folder structure

```text
rushwindow/
├── app.py
├── config.py
├── README.md
├── requirements.txt
├── .gitignore
├── raw/
│   ├── cctv_info.csv              # put the supplied CSV here
│   └── cctv_images/               # put the 100 numeric camera folders here
├── data/                          # generated locally; ignored by Git
├── reports/
│   └── annotated_sample/          # small YOLO visual audit sample
├── scripts/
│   ├── 00_preflight.py
│   ├── 01_build_file_index.py
│   ├── 02_prepare_metadata.py
│   ├── 03_detect_vehicles.py
│   ├── 04_collect_external_data.py
│   └── 05_analyze_patterns.py
└── notebooks/
```

## 1. Put the supplied files in the right places

Inside the project root, create/use these exact paths:

- `raw/cctv_images/2/`, `raw/cctv_images/3/`, ... (your 100 numeric camera folders)
- `raw/cctv_info.csv` (rename the supplied metadata CSV to this)

The scripts also recognize a root-level `cctv_images` folder and a few common CSV filenames, but the layout above is recommended.

**Do not commit the raw images, generated Parquet files, or the original metadata CSV to a public GitHub repository.** The metadata CSV contains CCTV IP-address fields that are not needed for this analysis. The cleaning script removes `ip_address` from the derived dataset.

## 2. Install the environment (Windows PowerShell)

Open PowerShell in the `rushwindow` folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Python 3.10 or 3.11 is recommended. Ultralytics downloads the small `yolov8n.pt` model file automatically the first time detection runs. Internet is required for the first model download and the three API collection tasks.

## 3. Run the project in this exact order

Run from the project root, with `.venv` activated.

### Step 0 — check the input files (no detection)

```powershell
python scripts/00_preflight.py
```

Expected: 100 numeric camera folders and about 60,000 images (the assignment describes approximately 604–631 images per camera). Confirm metadata rows and image folder IDs are consistent.

### Step 1 — build the image index and parse timestamps

```powershell
python scripts/01_build_file_index.py
```

Creates:
- `data/file_index.parquet`
- `data/file_index_audit.csv`

**Important:** the time-based analysis depends on timestamps parsed from filenames or EXIF. The script intentionally does not use file modification time because copying/downloading can alter it. Check the printed timestamp coverage. Aim for at least 80%. If coverage is low, stop and inspect the example filenames it prints before running detection; the dataset may use a different timestamp naming pattern or may need a separate overlay-reading step.

### Step 2 — clean the camera metadata

```powershell
python scripts/02_prepare_metadata.py
```

Creates:
- `data/camera_metadata_clean.parquet`
- `data/camera_metadata_clean.csv`

The script validates the actual supplied columns, fixes missing English labels with the available Thai label as a fallback, removes duplicate/invalid camera records, and drops `ip_address`.

### Step 3 — collect the three required external sources

```powershell
python scripts/04_collect_external_data.py
```

Creates:
- `data/weather_hourly.parquet` — Open-Meteo Historical Weather API (one Bangkok-area grid coordinate, hourly)
- `data/osm_roads.parquet` — OpenStreetMap road ways from an Overpass bounding-box query
- `data/camera_road_context.parquet` — nearest mapped road-centre attributes per camera (approximate match)
- `data/thai_public_holidays.parquet` — Nager.Date Thailand public-holiday calendar
- `data/external_sources_status.csv` — success/failure record for each source

**Do not claim the three-source requirement is complete unless the status file shows `success` for all three.** If an API is temporarily unavailable, rerun this script. The OpenStreetMap lane and width tags are frequently missing; missing values stay unknown rather than being invented.

### Step 4 — detect vehicles (automatic, not manual annotation)

First run a small, balanced smoke test across cameras:

```powershell
python scripts/03_detect_vehicles.py --sample-every 3 --max-images 300
```

The first run downloads `yolov8n.pt`. It detects the COCO classes `car`, `motorcycle`, `bus`, and `truck`; motorcycles are saved separately. It saves up to 20 annotated example images in `reports/annotated_sample/` for a visual quality check.

Open several annotated images and check that cars/motorcycles are being detected reasonably. Then process the full sampled dataset with the same sampling interval:

```powershell
python scripts/03_detect_vehicles.py --sample-every 3
```

The second run resumes from `data/detections.parquet` and skips already processed image paths. Use `--sample-every 1` to process every valid timestamped image (slower). The script prints a throughput-based estimate after the smoke test. Increase to `--sample-every 4` or `5` if your computer is too slow, but delete `data/detections.parquet` first so the final dataset does not mix sampling intervals, then state the final sampling choice in the presentation. Use `--device cpu` to force CPU, or `--device 0` if a CUDA GPU is configured.

Creates:
- `data/detections.parquet`
- `reports/annotated_sample/*.jpg`

**You do not draw bounding boxes yourself and do not train a detector from scratch.** YOLO runs pretrained inference. Your manual task is to inspect a small sample and report detection limitations.

### Step 5 — calculate temporal patterns and findings

```powershell
python scripts/05_analyze_patterns.py
```

Creates:
- `data/camera_day_hour.parquet`
- `data/camera_hour_summary.parquet`
- `data/image_level_enriched.parquet`
- `data/context_comparison.csv`
- `data/findings.csv`
- `data/data_quality_report.json`

The core reliability method is camera-specific: each image is ranked against that camera's own detections and bounding-box area ratio. A camera-day-hour is considered high relative load when its mean load percentile is in the upper quartile. A camera-hour is labelled **Repeatably high relative load** only if at least 70% of observed dates meet that condition and at least three dates were observed. Dates without a sample are not counted as normal.

This is a **relative image-load proxy**, not a measured traffic jam, speed, or travel-time estimate. Because camera angles differ, raw counts across cameras should not be interpreted as direct capacity comparisons.

### Step 6 — launch the dashboard

```powershell
streamlit run app.py
```

Streamlit opens a local browser page. The dashboard includes overview metrics, hourly charts, a camera-hour findings table, a map, external-source collection status, and interpretation limits.

## 4. What to inspect before writing conclusions

1. `data/file_index_audit.csv`: timestamp parsing, number of images, cameras, and missing times.
2. `reports/annotated_sample/`: visually inspect detection quality in day/night and different camera angles if available.
3. `data/external_sources_status.csv`: confirm the three web sources succeeded.
4. `data/camera_hour_summary.parquet` / `data/findings.csv`: only discuss windows with sufficient observed dates.
5. `data/data_quality_report.json`: quote the actual number of images, cameras, timestamps, and detections processed.

If there are no repeatably high-load windows, report that result honestly. Do not force a traffic conclusion from sparse observations.

## 5. What this project does not claim

- It is not live/current traffic and does not generate routes.
- It does not calculate motorcycle accident probability or identify accident-prone roads.
- It does not estimate actual rider deliveries per hour or earnings.
- It does not prove that a road is narrow or overloaded. OSM lanes/width are only mapped context; missing/approximate matches remain unknown.
- It does not infer vehicle speed from a single still image.

## 6. Submission checklist from the course brief

- [ ] Source code included in the submission package.
- [ ] PDF presentation slides included.
- [ ] 15-minute presentation video uploaded to YouTube as Unlisted or Public.
- [ ] Video explains the dataset and external sources, all four components with a workflow diagram, actual analysis results, and a dashboard demo.
- [ ] Google Drive folder is shared with **Anyone with the link — Viewer** access.
- [ ] YouTube and Drive links tested in a private/incognito browser window.
- [ ] Project shared in Discord `#project-showroom` with a short description.
- [ ] Submitted through MyCourseVille by the stated deadline.

## External data sources and documentation

1. **Open-Meteo Historical Weather API** — hourly historical weather for the Bangkok date range; [API documentation](https://open-meteo.com/en/docs/historical-weather-api).
2. **OpenStreetMap Overpass API** — mapped road ways and available `highway`, `lanes`, `width`, `maxspeed`, and `surface` tags; [Overpass API Language Guide](https://wiki.openstreetmap.org/wiki/Overpass_API/Language_Guide) and [Overpass API usage information](https://wiki.openstreetmap.org/wiki/Overpass_API).
3. **Nager.Date Public Holidays API** — Thailand public holidays for the years in the image data; [API examples/documentation](https://github.com/nager/Nager.Date/blob/main/doc/examples/rest-api.md).

The sources provide contextual variables only. Weather is a Bangkok-area grid estimate, the OSM nearest-road match is approximate, and holiday data marks national calendar dates rather than measured traffic events. For OpenStreetMap, include the attribution “© OpenStreetMap contributors” in your slides/dashboard documentation.