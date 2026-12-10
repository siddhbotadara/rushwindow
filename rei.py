import numpy as np
import pandas as pd

TRAFFIC_WEIGHTS = {"c_crowding": 0.30, "c_heavy": 0.15, "c_moto": 0.15}
ENV_WEIGHTS = {"c_visibility": 0.15, "c_rain": 0.10, "c_air": 0.10, "c_road": 0.05}
DEFAULT_WEIGHTS = {**TRAFFIC_WEIGHTS, **ENV_WEIGHTS}
TRAFFIC_WEIGHT_SUM = sum(TRAFFIC_WEIGHTS.values())  

LABELS = {
    "c_crowding": "Crowding (vs this camera's own week)",
    "c_heavy": "Heavy vehicles (bus + truck share)",
    "c_moto": "Motorcycle mix (share of vehicles)",
    "c_visibility": "Low visibility (night / low light / blur)",
    "c_rain": "Rain (mm/h)",
    "c_air": "Air pollution (PM2.5)",
    "c_road": "Road class (OSM)",
}

RAIN_FULL_MM = 5.0   
PM25_FULL = 75.0     

ROAD_SCORES = {
    "motorway": 1.0, "trunk": 1.0, "primary": 0.9, "secondary": 0.7, "tertiary": 0.5,
    "unclassified": 0.35, "residential": 0.3, "service": 0.3, "living_street": 0.2,
}


def road_score(highway) -> float:
    if highway is None or pd.isna(highway):
        return 0.5
    return ROAD_SCORES.get(str(highway).replace("_link", ""), 0.4)


def rain_component(precip):
    return np.clip(np.nan_to_num(np.asarray(precip, dtype=float)) / RAIN_FULL_MM, 0, 1)


def air_component(pm25):
    return np.clip(np.nan_to_num(np.asarray(pm25, dtype=float)) / PM25_FULL, 0, 1)


def _weighted(df, weights):
    total = sum(weights.values()) or 1.0
    out = 0.0
    for col, w in weights.items():
        out = out + (w / total) * pd.to_numeric(df[col], errors="coerce").fillna(0)
    return out * 100.0


def compute_rei(df, weights=None):
    """Rider Exposure Index, 0-100, from component columns."""
    return _weighted(df, dict(DEFAULT_WEIGHTS if weights is None else weights))


def compute_traffic_score(df):
    """Traffic-only part (crowding + heavy + motorcycle mix), 0-100. This is the modelling target."""
    return _weighted(df, TRAFFIC_WEIGHTS)


def rei_from_traffic_score(traffic_score, c_visibility, c_rain, c_air, c_road):
    """Combine a (modelled) traffic score with scenario environment components using default weights."""
    env = (ENV_WEIGHTS["c_visibility"] * np.asarray(c_visibility, float)
           + ENV_WEIGHTS["c_rain"] * np.asarray(c_rain, float)
           + ENV_WEIGHTS["c_air"] * np.asarray(c_air, float)
           + ENV_WEIGHTS["c_road"] * np.asarray(c_road, float))
    return TRAFFIC_WEIGHT_SUM * np.asarray(traffic_score, float) + 100.0 * env
