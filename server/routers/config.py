from __future__ import annotations
from logging_config import BACKEND_LOGGER_NAME

ROUTER_LOGGER_NAME = BACKEND_LOGGER_NAME
SUPPORTED_LINE_IDS = {"L01", "L02", "L03", "L04", "L05"}
SIVAS_LATITUDE_MIN = 39.40
SIVAS_LATITUDE_MAX = 40.10
SIVAS_LONGITUDE_MIN = 36.85
SIVAS_LONGITUDE_MAX = 37.85
DEFAULT_EXPLANATION_TOP_N = 5
MIN_NEXT_ARRIVAL_ETA_MINUTES = 1
NEXT_ARRIVAL_SLOT_COUNT = 3
HEADWAY_PRESSURE_THRESHOLD_HIGH = 2.5
HEADWAY_PRESSURE_THRESHOLD_MEDIUM = 1.6
HEADWAY_PRESSURE_GAP_MINUTES_HIGH = 7
HEADWAY_PRESSURE_GAP_MINUTES_MEDIUM = 6
HEADWAY_PRESSURE_GAP_MINUTES_LOW = 5
CLOCK_TIME_FORMAT = "%H:%M"
ETA_LABEL_TEMPLATE = "{eta} min"
ETA_LABEL_OFFSET_TEMPLATE = "+{eta} min"
DELAY_STATUS_THRESHOLD_HIGH = 8.0
DELAY_STATUS_THRESHOLD_MODERATE = 4.0

CROWD_STATUS_LABELS: dict[str, str] = {
    "low": "light",
    "medium": "moderate",
    "high": "heavy",
}

OPERATIONAL_NOTE_ELEVATED = (
    "Operational pressure is elevated; monitor service reliability and crowding interventions."
)
OPERATIONAL_NOTE_MODERATE = (
    "Operational pressure is moderate; keep headway and rider guidance under observation."
)
OPERATIONAL_NOTE_STABLE = "Operational pressure is stable for the selected stop and time."
