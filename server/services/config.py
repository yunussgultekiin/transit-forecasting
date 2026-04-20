from __future__ import annotations
from logging_config import BACKEND_LOGGER_NAME

EXPLANATION_LOGGER_ID = BACKEND_LOGGER_NAME
DEFAULT_EXPLANATION_TOP_N = 10
MAX_UI_FEATURE_COUNT = 3
DELAY_HIGH_THRESHOLD_MINUTES = 8.0
DELAY_MODERATE_THRESHOLD_MINUTES = 4.0
WAITING_DEMAND_HIGH_THRESHOLD_COUNT = 30.0
WAITING_DEMAND_MODERATE_THRESHOLD_COUNT = 15.0
MASTER_DATA_PATH_ENV_VAR = "PT_MASTER_DATA_PATH"

CATEGORICAL_FEATURE_PREFIXES = [
    "line_id_",
    "stop_id_",
    "stop_type_",
    "traffic_level_",
    "time_bucket_",
    "weather_condition_",
    "precipitation_type_",
    "road_surface_",
    "passenger_flow_match_level_",
    "pf_crowding_level_",
]

FEATURE_LABEL_MAP: dict[str, str] = {
    "line_id": "Line",
    "stop_id": "Stop",
    "stop_type": "Stop type",
    "stop_sequence": "Stop sequence",
    "traffic_level": "Traffic level",
    "weather_condition": "Weather condition",
    "departure_delay_min": "Departure delay",
    "minutes_to_next_bus": "Minutes to next bus",
    "headway_pressure": "Headway pressure",
    "avg_occupancy_pct": "Average occupancy",
    "temperature_c": "Temperature",
    "precipitation_mm": "Precipitation",
}

HIDDEN_FEATURE_NAMES = {
    "hour_sin",
    "hour_cos",
    "headway_log",
    "wind_precip_interaction",
    "weather_risk_x_speed",
    "demand_pressure_index",
}

UI_EXCLUDED_FEATURE_NAMES = {
    "line_id",
    "stop_id",
}

TASK_UI_FEATURE_PRIORITY: dict[str, list[str]] = {
    "arrival_delay_model": [
        "traffic_level",
        "weather_condition",
        "departure_delay_min",
        "minutes_to_next_bus",
        "headway_pressure",
    ],
    "crowd_estimation_model": [
        "avg_occupancy_pct",
        "minutes_to_next_bus",
        "traffic_level",
        "weather_condition",
    ],
    "crowding_level_model": [
        "avg_occupancy_pct",
        "minutes_to_next_bus",
        "traffic_level",
        "weather_condition",
    ],
}
