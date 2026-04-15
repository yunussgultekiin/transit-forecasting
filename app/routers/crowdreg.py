from pathlib import Path
from datetime import datetime
from math import sin, cos, pi, log

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from routers.schemas import (
    UserStopInput,
    PassengersWaitingPredictionFeatures,
    PassengersWaitingPredictionModelOutput,
)

router = APIRouter(prefix="/crowd", tags=["crowd"])

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "passengers_waiting_model.pkl"
FEATURE_ORDER = list(PassengersWaitingPredictionFeatures.model_fields.keys())

_master: pd.DataFrame | None = None


def _load_master():
    global _master
    if _master is None:
        _master = pd.read_csv(DATA_DIR / "master_merged.csv")
        _master["date"] = pd.to_datetime(_master["date"])
    return _master


def _load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def _get_time_bucket(hour: int) -> str:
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


def _resolve_features(stop_id: str, df: pd.DataFrame) -> dict:
    now = datetime.now()
    hour = now.hour
    dow = now.weekday()

    stop_rows = df[df["stop_id"] == stop_id]
    if stop_rows.empty:
        raise HTTPException(status_code=404, detail=f"Stop {stop_id} not found in data")

    exact = stop_rows[
        (stop_rows["hour_of_day"] == hour) &
        (stop_rows["day_of_week"] == dow)
    ]
    row = exact.iloc[-1] if not exact.empty else stop_rows.iloc[-1]

    shelter = int(row["shelter_available"])
    bench = int(row["bench_available"])
    temp = float(row["temperature_c"])
    feels = float(row["feels_like_c"])
    wind = float(row["wind_speed_kmh"])
    precip = float(row["precipitation_mm"])
    severity = float(row["weather_severity"])
    spd = float(row["speed_factor"])
    occ = float(row["avg_occupancy_pct"])
    hp = float(row["headway_pressure"])
    dist = float(row["distance_from_prev_km"])
    stt = float(row["scheduled_travel_time_min"])
    m2nb = float(row["minutes_to_next_bus"])
    day = row["date"].day if hasattr(row["date"], "day") else int(str(row["date"]).split("-")[2][:2])

    return {
        # Route / Stop identifiers
        "line_id": row["line_id"],
        "stop_id": stop_id,
        "stop_type": row["stop_type"],
        # Stop geometry
        "stop_sequence": int(row["stop_sequence"]),
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "distance_from_prev_km": dist,
        "is_terminal": int(row["is_terminal"]),
        "is_transfer_hub": int(row["is_transfer_hub"]),
        "shelter_available": shelter,
        "bench_available": bench,
        "stop_facility_score": shelter + bench,
        # Temporal
        "day_of_week": dow,
        "day_of_month": day,
        "week_of_month": (day - 1) // 7 + 1,
        "hour_of_day": hour,
        "hour_sin": round(sin(2 * pi * hour / 24), 5),
        "hour_cos": round(cos(2 * pi * hour / 24), 5),
        "time_bucket": _get_time_bucket(hour),
        "is_weekend": 1 if dow >= 5 else 0,
        "is_rush_hour": int(row["is_rush_hour"]),
        "is_morning_peak": 1 if hour in (7, 8, 9) else 0,
        "is_evening_peak": 1 if hour in (17, 18, 19) else 0,
        # Scheduled trip attributes
        "planned_duration_min": float(row["planned_duration_min"]),
        "num_stops": int(row["num_stops"]),
        "scheduled_travel_time_min": stt,
        "scheduled_speed_kmh": round(dist / (stt / 60), 5) if stt > 0 else 0.0,
        "trip_progress": float(row["trip_progress"]),
        "bus_capacity": int(row["bus_capacity"]),
        # Operational / real-time
        "departure_delay_min": float(row["departure_delay_min"]),
        "minutes_to_next_bus": m2nb,
        "avg_occupancy_pct": occ,
        "headway_pressure": hp,
        "headway_log": round(log(m2nb + 1), 5),
        "traffic_level": row["traffic_level"],
        "speed_factor": spd,
        # Passenger-flow history
        "pf_avg_passengers_waiting": float(row["pf_avg_passengers_waiting"]),
        "pf_avg_passengers_boarding": float(row["pf_avg_passengers_boarding"]),
        "pf_avg_dwell_time_min": float(row["pf_avg_dwell_time_min"]),
        "pf_sample_count": float(row["pf_sample_count"]),
        "pf_std_passengers_waiting": float(row["pf_std_passengers_waiting"]),
        "pf_max_passengers_waiting": float(row["pf_max_passengers_waiting"]),
        "pf_crowding_level": row["pf_crowding_level"],
        "passenger_flow_match_level": row["passenger_flow_match_level"],
        "passenger_demand_multiplier": float(row["passenger_demand_multiplier"]),
        # Weather
        "temperature_c": temp,
        "feels_like_c": feels,
        "temp_feels_like_gap": round(temp - feels, 5),
        "precipitation_mm": precip,
        "precipitation_type": row["precipitation_type"],
        "wind_speed_kmh": wind,
        "wind_direction_deg": float(row["wind_direction_deg"]),
        "wind_precip_interaction": round(wind * precip, 5),
        "humidity_pct": float(row["humidity_pct"]),
        "pressure_hpa": float(row["pressure_hpa"]),
        "visibility_km": float(row["visibility_km"]),
        "weather_condition": row["weather_condition"],
        "road_surface": row["road_surface"],
        "weather_severity": severity,
        "weather_data_match_level": row["weather_data_match_level"],
        "transit_delay_risk": float(row["transit_delay_risk"]),
        "weather_risk_x_speed": round(severity * spd, 5),
        "demand_pressure_index": round((occ / 100) * hp, 5),
    }


@router.post("/", response_model=PassengersWaitingPredictionModelOutput)
def model_input(request: UserStopInput):
    master = _load_master()
    model = _load_model()

    raw = _resolve_features(request.stop_id, master)
    features = PassengersWaitingPredictionFeatures(**raw)

    df = pd.DataFrame([features.model_dump()])
    df = df[FEATURE_ORDER]
    prediction = model.predict(df)[0]

    return PassengersWaitingPredictionModelOutput(
        predicted_passengers_waiting=float(np.round(prediction, 2))
    )
