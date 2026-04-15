from datetime import datetime
from pydantic import BaseModel, Field, field_validator
from typing import Literal

VALID_LINE_IDS = {"L01", "L02", "L03", "L04", "L05"}
SIVAS_LAT_MIN, SIVAS_LAT_MAX = 39.50, 39.90
SIVAS_LON_MIN, SIVAS_LON_MAX = 36.85, 37.25


class UserStopInput(BaseModel):
    stop_id: str = Field(pattern=r"^STP-L0[1-5]-\d{2}$")
    line_id: str | None = Field(default=None, pattern=r"^L0[1-5]$")
    event_time: datetime | None = None
    live_overrides: "RealtimeOverrides | None" = None


class RealtimeOverrides(BaseModel):
    departure_delay_min: float | None = None
    minutes_to_next_bus: float | None = Field(default=None, ge=0)
    avg_occupancy_pct: float | None = Field(default=None, ge=0, le=100)
    headway_pressure: float | None = Field(default=None, ge=0)
    traffic_level: Literal["low", "moderate", "high", "congested"] | None = None
    speed_factor: float | None = Field(default=None, ge=0, le=1)

    temperature_c: float | None = Field(default=None, ge=-40, le=50)
    feels_like_c: float | None = Field(default=None, ge=-50, le=55)
    precipitation_mm: float | None = Field(default=None, ge=0)
    wind_speed_kmh: float | None = Field(default=None, ge=0)
    humidity_pct: float | None = Field(default=None, ge=0, le=100)
    weather_condition: str | None = None
    weather_severity: float | None = Field(default=None, ge=0)


class TransitPredictionFeatures(BaseModel):
    """
    Shared 63-feature contract for both arrival-delay and crowd-estimation models.
    """

    # ── Route / Stop identifiers ──
    line_id: str
    stop_id: str
    stop_type: Literal[
        "terminal", "regular", "residential",
        "university", "hospital", "market"
    ]

    # ── Stop geometry ──
    stop_sequence: int = Field(ge=1)
    latitude: float = Field(ge=SIVAS_LAT_MIN, le=SIVAS_LAT_MAX)
    longitude: float = Field(ge=SIVAS_LON_MIN, le=SIVAS_LON_MAX)
    distance_from_prev_km: float = Field(ge=0)
    is_terminal: int = Field(ge=0, le=1)
    is_transfer_hub: int = Field(ge=0, le=1)
    shelter_available: int = Field(ge=0, le=1)
    bench_available: int = Field(ge=0, le=1)
    stop_facility_score: int = Field(ge=0, le=2)

    # ── Temporal ──
    day_of_week: int = Field(ge=0, le=6)
    day_of_month: int = Field(ge=1, le=31)
    week_of_month: int = Field(ge=1, le=5)
    hour_of_day: int = Field(ge=0, le=23)
    hour_sin: float = Field(ge=-1, le=1)
    hour_cos: float = Field(ge=-1, le=1)
    time_bucket: Literal[
        "early_morning", "morning_rush", "midday", "lunch",
        "afternoon", "evening_rush", "evening"
    ]
    is_weekend: int = Field(ge=0, le=1)
    is_rush_hour: int = Field(ge=0, le=1)
    is_morning_peak: int = Field(ge=0, le=1)
    is_evening_peak: int = Field(ge=0, le=1)

    # ── Scheduled trip attributes ──
    planned_duration_min: float = Field(ge=0)
    num_stops: int = Field(ge=1)
    scheduled_travel_time_min: float = Field(ge=0)
    scheduled_speed_kmh: float = Field(ge=0)
    trip_progress: float = Field(ge=0, le=1)
    bus_capacity: int = Field(ge=1)

    # ── Operational / real-time ──
    departure_delay_min: float
    minutes_to_next_bus: float = Field(ge=0)
    avg_occupancy_pct: float = Field(ge=0, le=100)
    headway_pressure: float = Field(ge=0)
    headway_log: float = Field(ge=0)
    traffic_level: Literal["low", "moderate", "high", "congested"]
    speed_factor: float = Field(ge=0, le=1)

    # ── Passenger-flow history ──
    pf_avg_passengers_waiting: float = Field(ge=0)
    pf_avg_passengers_boarding: float = Field(ge=0)
    pf_avg_dwell_time_min: float = Field(ge=0)
    pf_sample_count: float = Field(ge=0)
    pf_std_passengers_waiting: float = Field(ge=0)
    pf_max_passengers_waiting: float = Field(ge=0)
    pf_crowding_level: Literal["empty", "light", "moderate", "busy", "crowded"]
    passenger_flow_match_level: str
    passenger_demand_multiplier: float = Field(ge=0)

    # ── Weather ──
    temperature_c: float = Field(ge=-40, le=50)
    feels_like_c: float = Field(ge=-50, le=55)
    temp_feels_like_gap: float
    precipitation_mm: float = Field(ge=0)
    precipitation_type: Literal["none", "rain", "snow"]
    wind_speed_kmh: float = Field(ge=0)
    wind_direction_deg: float = Field(ge=0, le=360)
    wind_precip_interaction: float = Field(ge=0)
    humidity_pct: float = Field(ge=0, le=100)
    pressure_hpa: float = Field(ge=900, le=1100)
    visibility_km: float = Field(ge=0)
    weather_condition: str
    road_surface: Literal["dry", "wet", "icy", "snow_covered"]
    weather_severity: float = Field(ge=0)
    weather_data_match_level: str
    transit_delay_risk: float = Field(ge=0, le=1)
    weather_risk_x_speed: float = Field(ge=0)
    demand_pressure_index: float = Field(ge=0)

    # ── Validators ──
    @field_validator("line_id")
    @classmethod
    def validate_line_id(cls, v: str) -> str:
        if v not in VALID_LINE_IDS:
            raise ValueError(f"line_id must be one of {VALID_LINE_IDS}, got '{v}'")
        return v

    @field_validator("stop_id")
    @classmethod
    def validate_stop_id(cls, v: str, info) -> str:
        line = info.data.get("line_id")
        if line and line not in v:
            raise ValueError(f"stop_id '{v}' does not belong to line_id '{line}'")
        return v

    @field_validator("is_weekend")
    @classmethod
    def weekend_matches_day(cls, v: int, info) -> int:
        dow = info.data.get("day_of_week")
        if dow is not None:
            expected = 1 if dow >= 5 else 0
            if v != expected:
                raise ValueError(f"is_weekend={v} conflicts with day_of_week={dow}")
        return v

    @field_validator("stop_facility_score")
    @classmethod
    def facility_score_consistent(cls, v: int, info) -> int:
        shelter = info.data.get("shelter_available", 0)
        bench = info.data.get("bench_available", 0)
        if v != shelter + bench:
            raise ValueError(
                f"stop_facility_score={v} != shelter({shelter}) + bench({bench})"
            )
        return v

    @field_validator("temp_feels_like_gap")
    @classmethod
    def gap_consistent(cls, v: float, info) -> float:
        temp = info.data.get("temperature_c")
        feels = info.data.get("feels_like_c")
        if temp is not None and feels is not None:
            expected = round(temp - feels, 5)
            if abs(v - expected) > 0.1:
                raise ValueError(
                    f"temp_feels_like_gap={v} != temperature_c({temp}) - feels_like_c({feels})"
                )
        return v

    @field_validator("pf_max_passengers_waiting")
    @classmethod
    def max_gte_avg(cls, v: float, info) -> float:
        avg = info.data.get("pf_avg_passengers_waiting")
        if avg is not None and v < avg:
            raise ValueError(
                f"pf_max_passengers_waiting={v} < pf_avg_passengers_waiting={avg}"
            )
        return v


ArrivalTimePredictionFeatures = TransitPredictionFeatures
PassengersWaitingPredictionFeatures = TransitPredictionFeatures


class ArrivalTimePredictionModelOutput(BaseModel):
    predicted_delay_min: float


class PassengersWaitingPredictionModelOutput(BaseModel):
    predicted_passengers_waiting: float = Field(ge=0)


class FeatureAttribution(BaseModel):
    feature: str
    impact: float
    value: float | str | None = None


class TaskExplanationSummary(BaseModel):
    model_name: str
    top_features: list[FeatureAttribution]


class PredictionMetadata(BaseModel):
    timestamp: datetime
    request_id: str
    arrival_model_name: str
    crowd_model_name: str
    confidence_score: float = Field(ge=0, le=1)
    advice: str


class PredictionInputSnapshot(BaseModel):
    line_id: str
    stop_id: str
    event_time: datetime
    hour_of_day: int
    traffic_level: str
    weather_condition: str
    temperature_c: float
    precipitation_mm: float
    departure_delay_min: float
    minutes_to_next_bus: float
    avg_occupancy_pct: float


class UnifiedPredictionResponse(BaseModel):
    predicted_delay_min: float
    predicted_passengers_waiting: float = Field(ge=0)
    input_snapshot: PredictionInputSnapshot
    explanations: list[TaskExplanationSummary]
    metadata: PredictionMetadata
