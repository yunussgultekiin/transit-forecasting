from __future__ import annotations

from logging_config import BACKEND_LOGGER_NAME

EXPLANATION_LOGGER_NAME = BACKEND_LOGGER_NAME
EXPLANATION_TOP_N_DEFAULT = 10
EXPLANATION_UI_FEATURE_LIMIT = 3

DELAY_LEVEL_HIGH_THRESHOLD = 8.0
DELAY_LEVEL_MODERATE_THRESHOLD = 4.0

WAITING_DEMAND_HIGH_THRESHOLD = 30.0
WAITING_DEMAND_MODERATE_THRESHOLD = 15.0

CATEGORICAL_PREFIXES = [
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

FEATURE_LABELS: dict[str, str] = {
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

HIDDEN_FEATURE_KEYS = {
    "hour_sin",
    "hour_cos",
    "headway_log",
    "wind_precip_interaction",
    "weather_risk_x_speed",
    "demand_pressure_index",
}

UI_EXCLUDED_FEATURE_KEYS = {
    "line_id",
    "stop_id",
}

TASK_UI_PRIORITY: dict[str, list[str]] = {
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
