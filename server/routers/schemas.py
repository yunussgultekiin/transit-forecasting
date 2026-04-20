from __future__ import annotations
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .config import (
    SIVAS_LATITUDE_MAX,
    SIVAS_LATITUDE_MIN,
    SIVAS_LONGITUDE_MAX,
    SIVAS_LONGITUDE_MIN,
    SUPPORTED_LINE_IDS,
)

def to_camel(value: str) -> str:
    parts = value.split("_")
    return parts[0] + "".join(part.capitalize() for part in parts[1:])

class APIModel(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
        extra="forbid",
    )

class LiveOverrides(APIModel):
    departure_delay_min: float | None = None
    minutes_to_next_bus: float | None = None
    avg_occupancy_pct: float | None = None
    headway_pressure: float | None = None
    traffic_level: Literal["low", "moderate", "high", "congested"] | None = None
    speed_factor: float | None = None
    temperature_c: float | None = None
    feels_like_c: float | None = None
    precipitation_mm: float | None = None
    wind_speed_kmh: float | None = None
    humidity_pct: float | None = None
    weather_condition: str | None = None
    weather_severity: float | None = None

class UserStopInput(APIModel):
    line_id: str | None = None
    stop_id: str
    event_time: datetime | None = None
    live_overrides: LiveOverrides | None = None

class TransitPredictionFeatures(APIModel):
    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,
        extra="forbid",
        json_schema_extra={
            "example": {
                "eventTime": "2026-04-18T12:30:00Z",
                "lineId": "L01",
                "stopId": "STP-L01-03",
                "stopType": "regular",
                "stopSequence": 3,
                "latitude": 39.65,
                "longitude": 37.05,
                "distanceFromPrevKm": 0.8,
                "isTerminal": 0,
                "isTransferHub": 1,
                "shelterAvailable": 1,
                "benchAvailable": 1,
                "stopFacilityScore": 3,
                "dayOfWeek": 2,
                "dayOfMonth": 18,
                "weekOfMonth": 3,
                "hourOfDay": 12,
                "hourSin": 0.5,
                "hourCos": 0.866,
                "timeBucket": "midday",
                "isWeekend": 0,
                "isRushHour": 0,
                "isMorningPeak": 0,
                "isEveningPeak": 0,
                "plannedDurationMin": 42,
                "numStops": 18,
                "scheduledTravelTimeMin": 38,
                "scheduledSpeedKmh": 32,
                "tripProgress": 0.35,
                "busCapacity": 70,
                "departureDelayMin": 2.5,
                "minutesToNextBus": 6,
                "avgOccupancyPct": 45,
                "headwayPressure": 1.4,
                "headwayLog": 0.69,
                "trafficLevel": "moderate",
                "speedFactor": 0.7,
                "pfAvgPassengersWaiting": 15,
                "pfAvgPassengersBoarding": 12,
                "pfAvgDwellTimeMin": 0.6,
                "pfSampleCount": 120,
                "pfStdPassengersWaiting": 4,
                "pfMaxPassengersWaiting": 30,
                "pfCrowdingLevel": "moderate",
                "passengerFlowMatchLevel": "matched",
                "passengerDemandMultiplier": 1.1,
                "temperatureC": 12,
                "feelsLikeC": 10,
                "tempFeelsLikeGap": -2,
                "precipitationMm": 0,
                "precipitationType": "none",
                "windSpeedKmh": 8,
                "windDirectionDeg": 120,
                "windPrecipInteraction": 0,
                "humidityPct": 55,
                "pressureHpa": 1015,
                "visibilityKm": 10,
                "weatherCondition": "clear",
                "roadSurface": "dry",
                "weatherSeverity": 0.2,
                "weatherDataMatchLevel": "matched",
                "transitDelayRisk": 0.3,
                "weatherRiskXSpeed": 0.1,
                "demandPressureIndex": 1.2,
            }
        },
    )
    event_time: datetime | None = None
    line_id: str
    stop_id: str
    stop_type: Literal[
        "terminal",
        "regular",
        "residential",
        "university",
        "hospital",
        "market",
    ]

    stop_sequence: int = Field(ge=1)
    latitude: float = Field(ge=SIVAS_LATITUDE_MIN, le=SIVAS_LATITUDE_MAX)
    longitude: float = Field(ge=SIVAS_LONGITUDE_MIN, le=SIVAS_LONGITUDE_MAX)
    distance_from_prev_km: float = Field(ge=0)
    is_terminal: int = Field(ge=0, le=1)
    is_transfer_hub: int = Field(ge=0, le=1)
    shelter_available: int = Field(ge=0, le=1)
    bench_available: int = Field(ge=0, le=1)
    stop_facility_score: int = Field(ge=0, le=4)

    day_of_week: int = Field(ge=0, le=6)
    day_of_month: int = Field(ge=1, le=31)
    week_of_month: int = Field(ge=1, le=5)
    hour_of_day: int = Field(ge=0, le=23)
    hour_sin: float = Field(ge=-1, le=1)
    hour_cos: float = Field(ge=-1, le=1)
    time_bucket: Literal[
        "early_morning",
        "morning_rush",
        "midday",
        "lunch",
        "afternoon",
        "evening_rush",
        "evening",
    ]
    is_weekend: int = Field(ge=0, le=1)
    is_rush_hour: int = Field(ge=0, le=1)
    is_morning_peak: int = Field(ge=0, le=1)
    is_evening_peak: int = Field(ge=0, le=1)

    planned_duration_min: float = Field(ge=0)
    num_stops: int = Field(ge=1)
    scheduled_travel_time_min: float = Field(ge=0)
    scheduled_speed_kmh: float = Field(ge=0)
    trip_progress: float = Field(ge=0, le=1)
    bus_capacity: int = Field(ge=1)

    departure_delay_min: float
    minutes_to_next_bus: float = Field(ge=0)
    avg_occupancy_pct: float = Field(ge=0, le=100)
    headway_pressure: float = Field(ge=0)
    headway_log: float = Field(ge=0)
    traffic_level: Literal["low", "moderate", "high", "congested"]
    speed_factor: float = Field(ge=0, le=1)

    pf_avg_passengers_waiting: float = Field(ge=0)
    pf_avg_passengers_boarding: float = Field(ge=0)
    pf_avg_dwell_time_min: float = Field(ge=0)
    pf_sample_count: float = Field(ge=0)
    pf_std_passengers_waiting: float = Field(ge=0)
    pf_max_passengers_waiting: float = Field(ge=0)
    pf_crowding_level: Literal["empty", "light", "moderate", "busy", "crowded"]
    passenger_flow_match_level: str
    passenger_demand_multiplier: float = Field(ge=0)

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

    @field_validator("line_id")
    @classmethod
    def validate_line_id(cls, value: str) -> str:
        if value not in SUPPORTED_LINE_IDS:
            raise ValueError(f"line_id must be one of {SUPPORTED_LINE_IDS}, got '{value}'")
        return value

    @field_validator("stop_id")
    @classmethod
    def validate_stop_id(cls, value: str, info) -> str:
        line_id = info.data.get("line_id")
        if line_id and line_id not in value:
            raise ValueError(f"stop_id '{value}' does not belong to line_id '{line_id}'")
        return value

    @field_validator("is_weekend")
    @classmethod
    def weekend_matches_day(cls, value: int, info) -> int:
        day_of_week = info.data.get("day_of_week")
        if day_of_week is not None:
            expected = 1 if day_of_week >= 5 else 0
            if value != expected:
                raise ValueError(f"is_weekend={value} conflicts with day_of_week={day_of_week}")
        return value

    @field_validator("stop_facility_score")
    @classmethod
    def facility_score_consistent(cls, value: int, info) -> int:
        shelter_available = info.data.get("shelter_available", 0)
        bench_available = info.data.get("bench_available", 0)
        is_transfer_hub = info.data.get("is_transfer_hub", 0)
        is_terminal = info.data.get("is_terminal", 0)
        if value != shelter_available + bench_available + is_transfer_hub + is_terminal:
            raise ValueError(
                "stop_facility_score must equal shelter_available + bench_available + is_transfer_hub + is_terminal"
            )
        return value

    @field_validator("temp_feels_like_gap")
    @classmethod
    def gap_consistent(cls, value: float, info) -> float:
        temperature_c = info.data.get("temperature_c")
        feels_like_c = info.data.get("feels_like_c")
        if temperature_c is not None and feels_like_c is not None:
            expected = round(float(feels_like_c) - float(temperature_c), 5)
            if abs(float(value) - expected) > 0.1:
                raise ValueError(
                    "temp_feels_like_gap must equal feels_like_c - temperature_c"
                )
        return value

    @field_validator("pf_max_passengers_waiting")
    @classmethod
    def max_gte_avg(cls, value: float, info) -> float:
        average_waiting = info.data.get("pf_avg_passengers_waiting")
        if average_waiting is not None and value < average_waiting:
            raise ValueError(
                "pf_max_passengers_waiting cannot be smaller than pf_avg_passengers_waiting"
            )
        return value

class ArrivalTimePredictionModelOutput(APIModel):
    predicted_delay_min: float

class PassengersWaitingPredictionModelOutput(APIModel):
    predicted_passengers_waiting: float = Field(ge=0)
    predicted_crowding_level: Literal["low", "medium", "high"]

class FeatureAttribution(APIModel):
    feature_key: str
    feature_label: str
    impact: float
    direction: Literal["increases", "decreases", "neutral"]
    value: float | str | None = None

class ExplanationDriver(APIModel):
    label: str
    effect: Literal["higher", "lower", "neutral"]
    reason: str
    value: float | str | None = None

class TaskExplanationSummary(APIModel):
    model_name: str
    model_label: str
    title: str
    summary: str
    key_drivers: list[ExplanationDriver]

class PredictionMetadata(APIModel):
    timestamp: datetime
    request_id: str
    arrival_model_name: str
    crowd_model_name: str
    crowding_model_name: str
    advice: str

class PredictionInputSnapshot(APIModel):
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

class PredictionSummary(APIModel):
    delay_status: Literal["stable", "moderate", "high"]
    crowd_status: Literal["light", "moderate", "heavy"]
    operational_note: str

class NextArrivalItem(APIModel):
    clock_label: str
    eta_label: str

class UnifiedPredictionResponse(APIModel):
    predicted_delay_min: float
    predicted_passengers_waiting: float = Field(ge=0)
    predicted_crowding_level: Literal["low", "medium", "high"]
    input_snapshot: PredictionInputSnapshot
    next_arrivals: list[NextArrivalItem]
    explanations: list[TaskExplanationSummary]
    metadata: PredictionMetadata
    summary: PredictionSummary
