from __future__ import annotations
from logging_config import BACKEND_LOGGER_NAME

API_LOGGER_NAME = BACKEND_LOGGER_NAME
VALID_LINE_IDS = {"L01", "L02", "L03", "L04", "L05"}
SIVAS_LAT_MIN = 39.40
SIVAS_LAT_MAX = 40.10
SIVAS_LON_MIN = 36.85
SIVAS_LON_MAX = 37.85
EXPLANATION_TOP_N = 5
NEXT_ARRIVAL_MIN_ETA_MINUTES = 1
NEXT_ARRIVAL_SLOT_COUNT = 3
HEADWAY_PRESSURE_HIGH_THRESHOLD = 2.5
HEADWAY_PRESSURE_MEDIUM_THRESHOLD = 1.6
HEADWAY_PRESSURE_HIGH_GAP_MINUTES = 7
HEADWAY_PRESSURE_MEDIUM_GAP_MINUTES = 6
HEADWAY_PRESSURE_LOW_GAP_MINUTES = 5
CLOCK_TIME_FORMAT = "%H:%M"
ETA_LABEL_FORMAT = "{eta} min"
ETA_LABEL_OFFSET_FORMAT = "+{eta} min"
DELAY_STATUS_HIGH_THRESHOLD = 8.0
DELAY_STATUS_MODERATE_THRESHOLD = 4.0

CROWD_STATUS_MAP: dict[str, str] = {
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
