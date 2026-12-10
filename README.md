# RushWindow

**Understanding when a ride is more demanding across Bangkok, using historical traffic-camera data.**

RushWindow is a data science project that turns Bangkok CCTV snapshots into a camera-level view of road conditions for delivery and commuter riders. It combines vehicle detections with weather, air-quality, lighting and road-context data to calculate a **Rider Exposure Index (REI)** for each camera and 30-minute time window.

The goal is not simply to count vehicles. A road can feel very different to someone riding a motorcycle than it does to someone driving a car. RushWindow looks at factors such as crowding, heavy-vehicle presence, motorcycle mix, low visibility, rain and air pollution, then brings those factors together in one score that can be explored by location and time.

> **Project scope:** RushWindow analyses a fixed historical dataset. It is not a live traffic service, turn-by-turn navigation system or travel-time predictor.


## Project brief and requirements

RushWindow was developed around an applied data science objective: transform raw Bangkok traffic-camera images into structured data, analyze meaningful spatial and temporal patterns, and communicate the findings through an analytical dashboard. The project addresses the practical work involved in turning unstructured image data into a dataset that can be explored and modeled.

### Dataset context

The source brief describes a Bangkok CCTV dataset collected from **100 camera locations**, with approximately **604–631 images per camera**. The images were captured in uncontrolled conditions and vary in camera angle, road layout, traffic density, background, lighting and image quality. Night-time scenes, glare, shadows, blur and reflections from wet roads can all affect what is visible in an image.

These characteristics are important to the analysis: the pipeline includes metadata preparation and image-quality checks, and camera-relative measures are used where direct comparisons between different camera views would otherwise be misleading.

### Required end-to-end components

The project brief calls for an end-to-end data science workflow with four core components. RushWindow addresses them as follows:

| Required component | How RushWindow addresses it |
|---|---|
| **1. Data engineering** | Builds an image index, cleans camera metadata, checks image quality, structures vehicle detections, joins contextual data and prepares the camera-level analytical dataset. Data cleansing and preparation are included. |
| **2. Data science** | Uses exploratory analysis, temporal and spatial comparisons, camera profiling, clustering, forecasting evaluation and anomaly analysis to identify patterns in the prepared data. |
| **3. Visualization** | Presents the prepared data and analytical results in an interactive Streamlit dashboard with charts, maps, comparisons and scenario exploration. |
| **4. Analysis outcomes** | Communicates findings about where and when observed traffic and environmental exposure are higher or lower, together with the methods and limitations behind those findings. |

The brief distinguishes data engineering from web scraping: collecting the required source data is a separate activity and does **not** count as the data-engineering component. The engineering work is the subsequent cleaning, structuring, integration and preparation of that data for analysis.

### Supplementary data collection

The project brief also requires additional data beyond the CCTV images. For straightforward scraping or API-based collection, it specifies at least **three additional data sources**. When collection from an interactive website requires browser automation tools such as Playwright, Selenium or Crawlee, one additional source is sufficient. This collection requirement is assessed separately from data engineering.

RushWindow incorporates supplementary context from three external source groups:

- **Open-Meteo APIs:** historical weather, air quality (including PM2.5), and sunrise/sunset information.
- **OpenStreetMap through Overpass:** road classes and available road attributes.
- **Thailand public-holiday data:** public holidays and other off-days used to label the calendar context.

The dashboard and generated status files should be used to verify which external collections completed successfully for a particular run. These sources provide context for interpreting the CCTV observations; they do not turn the project into a live traffic feed.

### Assessment and project deliverables

The course brief divides the project assessment into **15% implementation** and **5% submission package**. Implementation is assessed on completeness and project quality, including effort, execution, technical quality and the usefulness of the results.

The submission package described in the brief includes a presentation video of approximately **15 minutes**, source code and presentation slides in PDF format. The video is expected to explain the data and supplementary sources, show how the required components connect, present the analysis results and demonstrate interesting dashboard findings. Any use of generative AI should be disclosed by explaining where it was used and why.


## What it does

The Streamlit dashboard is organised around the questions a rider or analyst might ask:

| Section | What you can explore |
|---|---|
| **Overview** | A summary of the cameras, detected vehicles, motorcycle share and average REI in the selected data. |
| **Data quality and cleaning** | Timestamp coverage, image-quality flags, low-confidence frames, potentially frozen cameras and detector audit samples. |
| **Exposure map** | Camera-level REI on a map, with adjustable weights and comparisons between higher- and lower-exposure cameras. |
| **Time patterns** | How REI, crowding, motorcycle share and heavy-vehicle share change by hour, day type and camera. Includes camera-by-hour heatmaps and observed ride windows. |
| **Weather and air** | Descriptive comparisons involving rainfall, temperature and PM2.5, including the available rain-effect analysis. |
| **Road context** | How REI and vehicle composition vary across mapped OpenStreetMap road classes and available lane-count data. |
| **Camera profiles** | Camera groups produced with KMeans clustering, visualised using PCA and compared by their daily patterns. |
| **Forecast and model** | Held-out-day model evaluation against a typical-profile baseline, including error metrics and feature importance. |
| **Anomalies** | Camera-time windows that are unusually busier or quieter than the same camera's normal pattern at that time of day. |
| **Plan my ride** | A scenario comparison across selected camera checkpoints, day type, rainfall, PM2.5 and ride duration. It identifies lower- and higher-exposure departure windows in the historical model. |
| **Insights and methods** | Headline findings, the REI definition, data sources and limitations. |

### Plan my ride

Plan my ride is intended as a way to compare *when* to pass a set of selected camera locations. Choose between one and five cameras, a weekday or weekend/holiday scenario, a rainfall level, a PM2.5 value and a ride duration. The trained model estimates the traffic component, and the dashboard combines that estimate with the selected environmental scenario to produce an REI curve. It then compares possible start times and shows nearby camera locations as additional context.

This is a camera-based scenario tool, not a road-network router. It does not calculate a GPS route, road-by-road travel time, accident probability or guaranteed safest departure time.

## How the Rider Exposure Index works

The **Rider Exposure Index (REI)** is a weighted score from 0 to 100. It combines seven components, each scaled to a value between 0 and 1.

| Component | Weight | How it is represented |
|---|---:|---|
| Crowding | 30% | A camera-relative measure based on vehicle-count and bounding-box-area percentiles. |
| Heavy vehicles | 15% | The share of buses and trucks among detected vehicles, scaled against the observed distribution. |
| Motorcycle mix | 15% | The share of motorcycles among detected vehicles, also scaled against the observed distribution. |
| Low visibility | 15% | Night or low-light conditions, with an additional camera-relative blur indicator. |
| Rain | 10% | Hourly precipitation, scaled so 5 mm/h reaches the maximum component value. |
| Air pollution | 10% | PM2.5 concentration, scaled so 75 µg/m³ reaches the maximum component value. |
| Road context | 5% | A score derived from the mapped OpenStreetMap road class. |

The default weights are design choices, not universal measures of riding risk. They can be adjusted on the Exposure map page, where the dashboard recalculates the index using the selected weights.

The first three components (crowding, heavy vehicles and motorcycle mix) form the **traffic score**. This is the target used by the forecasting model. The environmental components are applied separately when the dashboard constructs a scenario REI for Plan my ride.

## Data and sources

The current analysis uses a one-week snapshot of Bangkok Metropolitan Administration traffic CCTV images, covering **25–31 August 2026** and approximately **61,000 images from 100 cameras**.

The pipeline enriches those images with contextual data:

- **Bangkok CCTV images:** the source images used for vehicle detection and camera-level analysis.
- **Open-Meteo Historical Weather API:** hourly weather observations, including precipitation and temperature.
- **Open-Meteo Air Quality API:** hourly PM2.5, PM10 and US AQI values.
- **Open-Meteo sunrise and sunset data:** used to distinguish night-time conditions from daytime low visibility.
- **OpenStreetMap via Overpass:** nearby road classes and available road attributes such as lane counts and width.
- **Thailand public-holiday data:** used to label weekday and off-day patterns.

Weather and air-quality values are city-grid estimates joined by time; they are not measurements taken beside each CCTV camera. OpenStreetMap matches are approximate and depend on which road attributes have been mapped.

## Processing pipeline

The project is split into scripts so that image processing, enrichment, feature engineering and modelling can be run independently of the dashboard.

| Stage | Script | Purpose |
|---|---|---|
| Input check | `scripts/00_preflight.py` | Checks that the expected camera folders and metadata are available. |
| Image index | `scripts/01_build_file_index.py` | Builds an image inventory, associates images with camera IDs and extracts timestamps from filenames, with EXIF as a fallback. |
| Metadata cleaning | `scripts/02_prepare_metadata.py` | Validates and cleans camera metadata, fills missing English labels where possible and removes the unused `ip_address` field from the cleaned output. |
| Image quality | `scripts/02b_image_quality.py` | Measures brightness and blur, checks consecutive images for near-duplicates and flags cameras that may be frozen. |
| Vehicle detection | `scripts/03_detect_vehicles.py` | Runs pretrained YOLOv8m inference for cars, motorcycles, buses and trucks. |
| External context | `scripts/04_collect_external_data.py` | Collects historical weather, OpenStreetMap road context and public-holiday information. |
| Air quality and daylight | `scripts/04b_collect_air_quality.py` | Collects air-quality and sunrise/sunset data. |
| Feature engineering | `scripts/05_build_features.py` | Joins detections and context, builds 30-minute camera bins, and calculates traffic scores and REI components. |
| Analysis | Script numbered `06` in `scripts/` | Produces camera profiles, statistical comparisons, insights and anomaly outputs consumed by the dashboard. |
| Forecasting | `scripts/07_forecast_model.py` | Evaluates forecasting models and saves the model bundle used by Plan my ride. |

The dashboard reads the generated files; it does not run the full image-detection and training pipeline every time it starts.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/OWNER/rushwindow.git
cd rushwindow
```

Replace `OWNER` with the GitHub account or organization that hosts the repository.

### 2. Create a Python environment

Python **3.11** is the recommended starting point for this project. Using the same Python and machine-learning library versions for model training and deployment is important because the planner is saved and loaded with Joblib.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add the source dataset

The raw CCTV dataset is not included in this repository. Obtain the dataset separately, then arrange it as follows:

```text
rushwindow/
├── raw/
│   ├── cctv_info.csv
│   └── cctv_images/
│       ├── 2/
│       ├── 3/
│       ├── 4/
│       └── ...
├── data/                 # generated pipeline outputs
├── models/               # trained model output
├── reports/              # audit samples and reports
├── scripts/
├── app.py
├── config.py
├── rei.py
└── requirements.txt
```

Each image folder should be named with its numeric camera ID. The metadata CSV must contain these columns:

```text
camera_id
location
location_detail
location_en
location_detail_en
latitude
longitude
image_count
```

The metadata-cleaning step removes the `ip_address` column from its derived output. Do not commit the original metadata file or the raw CCTV images to a public repository.

### 4. Run the processing pipeline

Run the numbered scripts from the repository root, in order. The first YOLO run may download the pretrained `yolov8m.pt` weights, so an internet connection is needed. Vehicle detection can take a while, depending on the number of images and available hardware.

Start with a small detection run to check that the pipeline works and that the annotated samples look reasonable:

```bash
python scripts/00_preflight.py
python scripts/01_build_file_index.py
python scripts/02_prepare_metadata.py
python scripts/02b_image_quality.py
python scripts/03_detect_vehicles.py --sample-every 3 --max-images 300
```

After checking the sample output, run the full sampled detection pass:

```bash
python scripts/03_detect_vehicles.py --sample-every 3
```

Then collect the external data and build the analysis outputs:

```bash
python scripts/04_collect_external_data.py
python scripts/04b_collect_air_quality.py
python scripts/05_build_features.py
```

Next, run the analysis script numbered `06` in the `scripts/` directory, followed by the forecasting script:

```bash
python scripts/07_forecast_model.py
```

The `--sample-every 3` option processes every third timestamp-sorted image per camera. Use `--sample-every 1` to process every eligible image, or increase the interval to reduce processing time. Keep the sampling interval consistent for a final run; do not combine outputs created with different sampling intervals.

The detector accepts `--device cpu` to force CPU inference or `--device 0` to use a CUDA device when available. Its default is automatic device selection.

### 5. Launch the dashboard

Once the pipeline has generated the dashboard data and model files, run:

```bash
streamlit run app.py
```

The app expects the main aggregated dataset at `data/camera_bin.parquet`. The forecasting stage also creates `models/planner.joblib`, which is needed for the full Plan my ride experience. If the aggregated dataset is missing, the app will stop and ask for the analysis outputs to be generated. If the planner model is missing, the rest of the dashboard can still load, but Plan my ride will not be available.

## Main generated outputs

The dashboard uses a set of generated files rather than recalculating everything at launch. Important outputs include:

| Output | Used for |
|---|---|
| `data/file_index.parquet` | Image inventory and timestamps. |
| `data/detections.parquet` | Vehicle detections from YOLOv8m. |
| `data/image_quality.parquet` | Brightness, blur, duplicate and frozen-camera checks. |
| `data/camera_bin.parquet` | Main 30-minute camera-level dataset used by the dashboard. |
| `data/hourly_profile.csv` | Hourly REI summaries. |
| `data/camera_summary.csv` and `data/camera_clusters.csv` | Camera-level features and cluster assignments. |
| `data/anomalies.csv` | Unusually high or low camera-time windows. |
| `data/model_metrics.csv` and `data/forecast_eval.parquet` | Forecast evaluation results. |
| `models/planner.joblib` | Trained model bundle loaded by Plan my ride. |
| `reports/annotated_sample/` | Example frames for visually checking detections. |

Other CSV, Parquet and JSON files in `data/` provide audit information, model diagnostics, REI scaling values, source status and analysis results.

## Model and analytical methods

- **Vehicle detection:** pretrained YOLOv8m inference on the COCO vehicle classes used by the project: car, motorcycle, bus and truck. The detector is not trained from scratch as part of this pipeline.
- **Image-quality checks:** brightness, contrast, Laplacian-based blur, perceptual similarity between consecutive frames and camera-level repeated-image share.
- **Camera-relative crowding:** vehicle counts and bounding-box area are compared within each camera's own observed data. This reduces the effect of different camera angles and fields of view.
- **Camera profiles:** KMeans clustering over camera-behaviour features, with PCA used to visualise the profiles.
- **Forecast evaluation:** day-based holdout evaluation. Each held-out day is predicted using a model trained on the other observed days, then compared with a typical-profile baseline using error metrics such as MAE.
- **Anomaly detection:** a robust z-score based on the median and median absolute deviation for the same camera and time of day on other days. Windows with an absolute robust z-score above 3.5 are flagged for review.

## Important limitations

RushWindow is designed to support exploration and comparison, not to make safety guarantees. Keep these limitations in mind when interpreting the dashboard:

1. **Short observation period.** The dataset covers seven days and only one weekend. The patterns describe this particular week; they should not be treated as seasonal or year-round behaviour.
2. **Still images, not video trajectories.** A CCTV image can show visible vehicles, but it cannot establish their speed, direction of travel, journey time or how long a rider waited at a location.
3. **Camera-to-camera comparisons need care.** Crowding is normalised against each camera's own observations because camera angles and fields of view differ. Raw vehicle counts are not direct measures of road capacity.
4. **Detection quality varies.** Darkness, blur, rain, occlusion and camera resolution can reduce YOLO recall. Counts in difficult frames may be underestimates; quality flags and audit samples are included to make this visible.
5. **External context is approximate.** Weather and air quality are city-grid estimates, while OpenStreetMap road matches are approximate and some roads have incomplete lane or width tags.
6. **The REI is not a crash-risk score.** It is a project-defined index of observed traffic and environmental exposure. The dataset does not contain accident records or measured rider risk.
7. **Predictions are not guarantees.** The model is trained and evaluated on a very small time window. Plan my ride should be used to compare scenarios within the available data, not as a promise of future conditions.

## Reproducibility notes

- Keep the raw dataset, generated data, reports and trained model separate from the source code where possible.
- Inspect `reports/annotated_sample/` before trusting the detector output.
- Review the image-quality audit and pipeline status files before interpreting results.
- Check `external_sources_status.csv` to see which external data sources were successfully collected.
- Use the same Python, scikit-learn and Joblib environment when creating and loading `models/planner.joblib`. Joblib model files are Python-object serialisations and may not load correctly under an incompatible runtime or dependency version. If the deployment environment changes, retrain and save the planner model in that environment.
- For OpenStreetMap data, provide attribution: **© OpenStreetMap contributors**.

## Tech stack

- **Python** for data processing and modelling
- **Ultralytics YOLOv8m** for vehicle detection
- **Pandas, NumPy, SciPy and PyArrow** for data preparation and analysis
- **scikit-learn and Joblib** for clustering, forecasting and model persistence
- **Streamlit** for the interactive dashboard
- **Plotly and Folium** for charts and maps
- **Open-Meteo, OpenStreetMap Overpass and Thailand public-holiday data** for external context

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
