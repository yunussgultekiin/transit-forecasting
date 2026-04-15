from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import cos, log, pi, sin
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

from routers.schemas import PredictionInputSnapshot, TransitPredictionFeatures, UserStopInput


@dataclass(slots=True)
class FeatureBuilderConfig:
    """
    Description
    -----------
    Configuration object for historical dataset loading.

    Parameters
    ----------
    master_data_path : Path
        Absolute path to the historical master dataset used for static and
        historical fallback features.

    Returns
    -------
    None
    """

    master_data_path: Path


class FeatureBuilder:
    """
    Description
    -----------
    Build the full 63-feature vector required by both transit models.
    Static + historical features come from dataset rows; live values can be
    overridden by request payload.

    Parameters
    ----------
    config : FeatureBuilderConfig
        Path configuration for master dataset resolution.

    Returns
    -------
    None
    """

    def __init__(self, config: FeatureBuilderConfig) -> None:
        self._config = config
        self._master_df: pd.DataFrame | None = None

    def build_features(self, request: UserStopInput) -> TransitPredictionFeatures:
        """
        Description
        -----------
        Construct and validate the complete feature payload for inference.

        Parameters
        ----------
        request : UserStopInput
            User request containing stop/line and optional live overrides.

        Returns
        -------
        TransitPredictionFeatures
            Fully validated feature contract for model inference.
        """
        frame = self._load_master_data()
        base_row = self._select_base_row(frame=frame, request=request)
        payload = self._assemble_feature_payload(base_row=base_row, request=request)
        return TransitPredictionFeatures(**payload)

    def build_input_snapshot(
        self,
        features: TransitPredictionFeatures,
        event_time: datetime,
    ) -> PredictionInputSnapshot:
        """
        Description
        -----------
        Create a compact snapshot of operationally important inputs.

        Parameters
        ----------
        features : TransitPredictionFeatures
            Full model-ready features.
        event_time : datetime
            Effective prediction time (request value or current time).

        Returns
        -------
        PredictionInputSnapshot
            Reduced payload suitable for response and logging.
        """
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
        if self._master_df is None:
            if not self._config.master_data_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Master dataset not found: {self._config.master_data_path}",
                )
            frame = pd.read_csv(self._config.master_data_path)
            if "date" in frame.columns:
                frame["date"] = pd.to_datetime(frame["date"])
            self._master_df = frame
        return self._master_df

    def _select_base_row(self, frame: pd.DataFrame, request: UserStopInput) -> pd.Series:
        if "stop_id" not in frame.columns:
            raise HTTPException(status_code=503, detail="Master dataset is missing 'stop_id'.")

        event_time = request.event_time or datetime.now()
        filtered = frame[frame["stop_id"] == request.stop_id]

        if request.line_id:
            filtered = filtered[filtered["line_id"] == request.line_id]

        if filtered.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No historical row found for stop_id={request.stop_id}",
            )

        if {"hour_of_day", "day_of_week"}.issubset(filtered.columns):
            exact = filtered[
                (filtered["hour_of_day"] == event_time.hour)
                & (filtered["day_of_week"] == event_time.weekday())
            ]
            if not exact.empty:
                return exact.iloc[-1].copy()

        return filtered.iloc[-1].copy()

    def _assemble_feature_payload(
        self,
        base_row: pd.Series,
        request: UserStopInput,
    ) -> dict[str, float | int | str]:
        event_time = request.event_time or datetime.now()
        hour = event_time.hour
        day_of_week = event_time.weekday()
        day_of_month = event_time.day

        payload: dict[str, float | int | str] = {
            "line_id": str(base_row["line_id"]),
            "stop_id": request.stop_id,
            "stop_type": str(base_row["stop_type"]),
            "stop_sequence": int(base_row["stop_sequence"]),
            "latitude": float(base_row["latitude"]),
            "longitude": float(base_row["longitude"]),
            "distance_from_prev_km": float(base_row["distance_from_prev_km"]),
            "is_terminal": int(base_row["is_terminal"]),
            "is_transfer_hub": int(base_row["is_transfer_hub"]),
            "shelter_available": int(base_row["shelter_available"]),
            "bench_available": int(base_row["bench_available"]),
            "stop_facility_score": int(base_row["shelter_available"]) + int(base_row["bench_available"]),
            "day_of_week": day_of_week,
            "day_of_month": day_of_month,
            "week_of_month": (day_of_month - 1) // 7 + 1,
            "hour_of_day": hour,
            "hour_sin": round(sin(2 * pi * hour / 24), 5),
            "hour_cos": round(cos(2 * pi * hour / 24), 5),
            "time_bucket": self._time_bucket(hour),
            "is_weekend": 1 if day_of_week >= 5 else 0,
            "is_rush_hour": int(base_row["is_rush_hour"]),
            "is_morning_peak": 1 if hour in (7, 8, 9) else 0,
            "is_evening_peak": 1 if hour in (17, 18, 19) else 0,
            "planned_duration_min": float(base_row["planned_duration_min"]),
            "num_stops": int(base_row["num_stops"]),
            "scheduled_travel_time_min": float(base_row["scheduled_travel_time_min"]),
            "trip_progress": float(base_row["trip_progress"]),
            "bus_capacity": int(base_row["bus_capacity"]),
            "departure_delay_min": float(base_row["departure_delay_min"]),
            "minutes_to_next_bus": float(base_row["minutes_to_next_bus"]),
            "avg_occupancy_pct": float(base_row["avg_occupancy_pct"]),
            "headway_pressure": float(base_row["headway_pressure"]),
            "traffic_level": str(base_row["traffic_level"]),
            "speed_factor": float(base_row["speed_factor"]),
            "pf_avg_passengers_waiting": float(base_row["pf_avg_passengers_waiting"]),
            "pf_avg_passengers_boarding": float(base_row["pf_avg_passengers_boarding"]),
            "pf_avg_dwell_time_min": float(base_row["pf_avg_dwell_time_min"]),
            "pf_sample_count": float(base_row["pf_sample_count"]),
            "pf_std_passengers_waiting": float(base_row["pf_std_passengers_waiting"]),
            "pf_max_passengers_waiting": float(base_row["pf_max_passengers_waiting"]),
            "pf_crowding_level": str(base_row["pf_crowding_level"]),
            "passenger_flow_match_level": str(base_row["passenger_flow_match_level"]),
            "passenger_demand_multiplier": float(base_row["passenger_demand_multiplier"]),
            "temperature_c": float(base_row["temperature_c"]),
            "feels_like_c": float(base_row["feels_like_c"]),
            "precipitation_mm": float(base_row["precipitation_mm"]),
            "precipitation_type": str(base_row["precipitation_type"]),
            "wind_speed_kmh": float(base_row["wind_speed_kmh"]),
            "wind_direction_deg": float(base_row["wind_direction_deg"]),
            "humidity_pct": float(base_row["humidity_pct"]),
            "pressure_hpa": float(base_row["pressure_hpa"]),
            "visibility_km": float(base_row["visibility_km"]),
            "weather_condition": str(base_row["weather_condition"]),
            "road_surface": str(base_row["road_surface"]),
            "weather_severity": float(base_row["weather_severity"]),
            "weather_data_match_level": str(base_row["weather_data_match_level"]),
            "transit_delay_risk": float(base_row["transit_delay_risk"]),
        }

        self._apply_live_overrides(payload=payload, request=request)

        scheduled_travel = float(payload["scheduled_travel_time_min"])
        distance_from_prev = float(payload["distance_from_prev_km"])
        minutes_to_next_bus = float(payload["minutes_to_next_bus"])
        wind_speed = float(payload["wind_speed_kmh"])
        precipitation = float(payload["precipitation_mm"])
        weather_severity = float(payload["weather_severity"])
        speed_factor = float(payload["speed_factor"])
        temperature = float(payload["temperature_c"])
        feels_like = float(payload["feels_like_c"])
        occupancy = float(payload["avg_occupancy_pct"])
        headway_pressure = float(payload["headway_pressure"])

        payload["scheduled_speed_kmh"] = (
            round(distance_from_prev / (scheduled_travel / 60), 5)
            if scheduled_travel > 0
            else 0.0
        )
        payload["headway_log"] = round(log(minutes_to_next_bus + 1), 5)
        payload["temp_feels_like_gap"] = round(temperature - feels_like, 5)
        payload["wind_precip_interaction"] = round(wind_speed * precipitation, 5)
        payload["weather_risk_x_speed"] = round(weather_severity * speed_factor, 5)
        payload["demand_pressure_index"] = round((occupancy / 100.0) * headway_pressure, 5)

        return payload

    def _apply_live_overrides(
        self,
        payload: dict[str, float | int | str],
        request: UserStopInput,
    ) -> None:
        overrides = request.live_overrides
        if overrides is None:
            return

        if overrides.departure_delay_min is not None:
            payload["departure_delay_min"] = float(overrides.departure_delay_min)
        if overrides.minutes_to_next_bus is not None:
            payload["minutes_to_next_bus"] = float(overrides.minutes_to_next_bus)
        if overrides.avg_occupancy_pct is not None:
            payload["avg_occupancy_pct"] = float(overrides.avg_occupancy_pct)
        if overrides.headway_pressure is not None:
            payload["headway_pressure"] = float(overrides.headway_pressure)
        if overrides.traffic_level is not None:
            payload["traffic_level"] = overrides.traffic_level
        if overrides.speed_factor is not None:
            payload["speed_factor"] = float(overrides.speed_factor)

        if overrides.temperature_c is not None:
            payload["temperature_c"] = float(overrides.temperature_c)
        if overrides.feels_like_c is not None:
            payload["feels_like_c"] = float(overrides.feels_like_c)
        if overrides.precipitation_mm is not None:
            payload["precipitation_mm"] = float(overrides.precipitation_mm)
        if overrides.wind_speed_kmh is not None:
            payload["wind_speed_kmh"] = float(overrides.wind_speed_kmh)
        if overrides.humidity_pct is not None:
            payload["humidity_pct"] = float(overrides.humidity_pct)
        if overrides.weather_condition is not None:
            payload["weather_condition"] = overrides.weather_condition
        if overrides.weather_severity is not None:
            payload["weather_severity"] = float(overrides.weather_severity)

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
