from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from math import cos, log, pi, sin
from pathlib import Path
from typing import Any
import pandas as pd
from fastapi import HTTPException
from routers.schemas import PredictionInputSnapshot, TransitPredictionFeatures, UserStopInput

@dataclass(slots=True)
class FeatureBuilderConfig:
    master_data_path: Path

class FeatureBuilder:
    def __init__(self, config: FeatureBuilderConfig) -> None:
        self._config = config
        self._master_df: pd.DataFrame | None = None

    def build_features(self, request: UserStopInput) -> TransitPredictionFeatures:
        frame = self._load_master_data()
        base_row = self._select_base_row(frame=frame, request=request)
        payload = self._assemble_feature_payload(base_row=base_row, request=request)
        return TransitPredictionFeatures(**payload)

    def build_input_snapshot(
        self,
        features: TransitPredictionFeatures,
        event_time: datetime,
    ) -> PredictionInputSnapshot:
        return PredictionInputSnapshot(
            line_id=features.line_id,
            stop_id=features.stop_id,
            event_time=event_time,
            hour_of_day=features.hour_of_day,
            traffic_level=features.traffic_level,
            weather_condition=features.weather_condition,
            temperature_c=features.temperature_c,
            precipitation_mm=features.precipitation_mm,
            departure_delay_min=features.departure_delay_min,
            minutes_to_next_bus=features.minutes_to_next_bus,
            avg_occupancy_pct=features.avg_occupancy_pct,
        )

    def _load_master_data(self) -> pd.DataFrame:
        if self._master_df is not None:
            return self._master_df

        if not self._config.master_data_path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Master dataset not found: {self._config.master_data_path}",
            )

        frame = pd.read_csv(self._config.master_data_path)
        if frame.empty:
            raise HTTPException(status_code=503, detail="Master dataset is empty.")

        for column in ("date", "planned_arrival"):
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column], errors="coerce")

        self._master_df = frame
        return frame

    def _select_base_row(self, frame: pd.DataFrame, request: UserStopInput) -> pd.Series:
        event_time = request.event_time or datetime.now()

        filtered = frame[frame["stop_id"] == request.stop_id].copy()
        if request.line_id:
            filtered = filtered[filtered["line_id"] == request.line_id].copy()

        if filtered.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No historical context found for stop_id={request.stop_id}",
            )

        if {"hour_of_day", "day_of_week"}.issubset(filtered.columns):
            exact = filtered[
                (filtered["hour_of_day"] == event_time.hour)
                & (filtered["day_of_week"] == event_time.weekday())
            ]
            if not exact.empty:
                return self._pick_latest_row(exact)

            same_hour = filtered[filtered["hour_of_day"] == event_time.hour]
            if not same_hour.empty:
                return self._pick_latest_row(same_hour)

        return self._pick_latest_row(filtered)

    def _pick_latest_row(self, frame: pd.DataFrame) -> pd.Series:
        if "planned_arrival" in frame.columns and frame["planned_arrival"].notna().any():
            return frame.sort_values("planned_arrival", kind="stable").iloc[-1].copy()
        if "date" in frame.columns and frame["date"].notna().any():
            return frame.sort_values("date", kind="stable").iloc[-1].copy()
        return frame.iloc[-1].copy()

    def _assemble_feature_payload(
        self,
        base_row: pd.Series,
        request: UserStopInput,
    ) -> dict[str, Any]:
        event_time = request.event_time or datetime.now()
        hour = event_time.hour
        day_of_week = event_time.weekday()
        day_of_month = event_time.day

        payload: dict[str, Any] = {
            "line_id": self._as_str(base_row, "line_id"),
            "stop_id": request.stop_id,
            "stop_type": self._as_str(base_row, "stop_type"),
            "stop_sequence": self._as_int(base_row, "stop_sequence"),
            "latitude": self._as_float(base_row, "latitude"),
            "longitude": self._as_float(base_row, "longitude"),
            "distance_from_prev_km": self._as_float(base_row, "distance_from_prev_km"),
            "is_terminal": self._as_int(base_row, "is_terminal"),
            "is_transfer_hub": self._as_int(base_row, "is_transfer_hub"),
            "shelter_available": self._as_int(base_row, "shelter_available"),
            "bench_available": self._as_int(base_row, "bench_available"),
            "stop_facility_score": (
                self._as_int(base_row, "shelter_available")
                + self._as_int(base_row, "bench_available")
                + self._as_int(base_row, "is_transfer_hub")
                + self._as_int(base_row, "is_terminal")
            ),
            "day_of_week": day_of_week,
            "day_of_month": day_of_month,
            "week_of_month": (day_of_month - 1) // 7 + 1,
            "hour_of_day": hour,
            "hour_sin": round(sin(2 * pi * hour / 24), 5),
            "hour_cos": round(cos(2 * pi * hour / 24), 5),
            "time_bucket": self._time_bucket(hour),
            "is_weekend": 1 if day_of_week >= 5 else 0,
            "is_rush_hour": self._as_int(base_row, "is_rush_hour"),
            "is_morning_peak": 1 if hour in (7, 8, 9) else 0,
            "is_evening_peak": 1 if hour in (17, 18, 19) else 0,
            "planned_duration_min": self._as_float(base_row, "planned_duration_min"),
            "num_stops": self._as_int(base_row, "num_stops"),
            "scheduled_travel_time_min": self._as_float(base_row, "scheduled_travel_time_min"),
            "trip_progress": self._as_float(base_row, "trip_progress"),
            "bus_capacity": self._as_int(base_row, "bus_capacity"),
            "departure_delay_min": self._as_float(base_row, "departure_delay_min"),
            "minutes_to_next_bus": self._as_float(base_row, "minutes_to_next_bus"),
            "avg_occupancy_pct": self._as_float(base_row, "avg_occupancy_pct"),
            "headway_pressure": self._as_float(base_row, "headway_pressure"),
            "traffic_level": self._as_str(base_row, "traffic_level"),
            "speed_factor": self._as_float(base_row, "speed_factor"),
            "pf_avg_passengers_waiting": self._as_float(base_row, "pf_avg_passengers_waiting"),
            "pf_avg_passengers_boarding": self._as_float(base_row, "pf_avg_passengers_boarding"),
            "pf_avg_dwell_time_min": self._as_float(base_row, "pf_avg_dwell_time_min"),
            "pf_sample_count": self._as_float(base_row, "pf_sample_count"),
            "pf_std_passengers_waiting": self._as_float(base_row, "pf_std_passengers_waiting"),
            "pf_max_passengers_waiting": self._as_float(base_row, "pf_max_passengers_waiting"),
            "pf_crowding_level": self._as_str(base_row, "pf_crowding_level"),
            "passenger_flow_match_level": self._as_str(base_row, "passenger_flow_match_level"),
            "passenger_demand_multiplier": self._as_float(base_row, "passenger_demand_multiplier"),
            "temperature_c": self._as_float(base_row, "temperature_c"),
            "feels_like_c": self._as_float(base_row, "feels_like_c"),
            "precipitation_mm": self._as_float(base_row, "precipitation_mm"),
            "precipitation_type": self._as_str(base_row, "precipitation_type"),
            "wind_speed_kmh": self._as_float(base_row, "wind_speed_kmh"),
            "wind_direction_deg": self._as_float(base_row, "wind_direction_deg"),
            "humidity_pct": self._as_float(base_row, "humidity_pct"),
            "pressure_hpa": self._as_float(base_row, "pressure_hpa"),
            "visibility_km": self._as_float(base_row, "visibility_km"),
            "weather_condition": self._as_str(base_row, "weather_condition"),
            "road_surface": self._as_str(base_row, "road_surface"),
            "weather_severity": self._as_float(base_row, "weather_severity"),
            "weather_data_match_level": self._as_str(base_row, "weather_data_match_level"),
            "transit_delay_risk": self._as_float(base_row, "transit_delay_risk"),
        }

        self._apply_live_overrides(payload=payload, request=request)

        scheduled_travel_time_min = float(payload["scheduled_travel_time_min"])
        distance_from_prev_km = float(payload["distance_from_prev_km"])
        minutes_to_next_bus = float(payload["minutes_to_next_bus"])
        wind_speed_kmh = float(payload["wind_speed_kmh"])
        precipitation_mm = float(payload["precipitation_mm"])
        weather_severity = float(payload["weather_severity"])
        speed_factor = float(payload["speed_factor"])
        temperature_c = float(payload["temperature_c"])
        feels_like_c = float(payload["feels_like_c"])
        avg_occupancy_pct = float(payload["avg_occupancy_pct"])
        headway_pressure = float(payload["headway_pressure"])

        payload["scheduled_speed_kmh"] = (
            round(distance_from_prev_km / (scheduled_travel_time_min / 60.0), 5)
            if scheduled_travel_time_min > 0
            else 0.0
        )
        payload["headway_log"] = round(log(minutes_to_next_bus + 1.0), 5)
        payload["temp_feels_like_gap"] = round(feels_like_c - temperature_c, 5)
        payload["wind_precip_interaction"] = round(wind_speed_kmh * precipitation_mm, 5)
        payload["weather_risk_x_speed"] = round(weather_severity * speed_factor, 5)
        payload["demand_pressure_index"] = round((avg_occupancy_pct / 100.0) * headway_pressure, 5)
        return payload

    def _apply_live_overrides(self, payload: dict[str, Any], request: UserStopInput) -> None:
        overrides = request.live_overrides
        if overrides is None:
            return

        override_values = overrides.model_dump(exclude_none=True)
        for key, value in override_values.items():
            payload[key] = value

    @staticmethod
    def _as_float(row: pd.Series, key: str, default: float = 0.0) -> float:
        value = row.get(key, default)
        if pd.isna(value):
            return float(default)
        return float(value)

    @staticmethod
    def _as_int(row: pd.Series, key: str, default: int = 0) -> int:
        value = row.get(key, default)
        if pd.isna(value):
            return int(default)
        return int(value)

    @staticmethod
    def _as_str(row: pd.Series, key: str, default: str = "") -> str:
        value = row.get(key, default)
        if pd.isna(value):
            return default
        return str(value)

    @staticmethod
    def _time_bucket(hour: int) -> str:
        if 5 <= hour <= 6:
            return "early_morning"
        if 7 <= hour <= 8:
            return "morning_rush"
        if 9 <= hour <= 11:
            return "midday"
        if 12 <= hour <= 13:
            return "lunch"
        if 14 <= hour <= 16:
            return "afternoon"
        if 17 <= hour <= 19:
            return "evening_rush"
        return "evening"
