from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from routers.schemas import (
    UserStopInput,
    ArrivalTimePredictionFeatures,
    ArrivalTimePredictionModelOutput,
)

router = APIRouter(prefix="/arrival", tags=["arrival"])

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "arrival_time_model.pkl"
FEATURE_ORDER = list(ArrivalTimePredictionFeatures.model_fields.keys())

_master: pd.DataFrame | None = None


def _load_master():
    global _master
    if _master is None:
        _master = pd.read_csv(DATA_DIR / "master_merged.csv")
    return _master


def _load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def _get_time_bucket(hour: int) -> str:
    if 6 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 21:
        return "evening"
    return "night"


def _resolve_features(stop_id: str, df: pd.DataFrame) -> dict:
    """stop_id ile master_merged'dan en yakın eşleşen satırı bul, feature'ları doldur."""
    now = datetime.now()
    hour = now.hour
    dow = now.weekday()
    time_bucket = _get_time_bucket(hour)

    stop_rows = df[df["stop_id"] == stop_id]
    if stop_rows.empty:
        raise HTTPException(status_code=404, detail=f"Stop {stop_id} not found in data")

    exact = stop_rows[
        (stop_rows["hour_of_day"] == hour) &
        (stop_rows["day_of_week"] == dow)
    ]
    row = exact.iloc[-1] if not exact.empty else stop_rows.iloc[-1]

    return {
        "line_id": row["line_id"],
        "stop_sequence": int(row["stop_sequence"]),
        "stop_type": row["stop_type"],
        "day_of_week": dow,
        "is_weekend": 1 if dow >= 5 else 0,
        "hour_of_day": hour,
        "time_bucket": time_bucket,
        "is_rush_hour": 1 if hour in (7, 8, 9, 17, 18, 19) else 0,
        "departure_delay_min": float(row["departure_delay_min"]),
        "planned_duration_min": float(row["planned_duration_min"]),
        "num_stops": int(row["num_stops"]),
        "weather_condition": row["weather_condition"],
        "temperature_c": float(row["temperature_c"]),
        "precipitation_mm": float(row["precipitation_mm"]),
        "wind_speed_kmh": float(row["wind_speed_kmh"]),
        "humidity_pct": float(row["humidity_pct"]),
        "traffic_level": row["traffic_level"],
        "speed_factor": float(row["speed_factor"]),
        "distance_from_prev_km": float(row["distance_from_prev_km"]),
        "scheduled_travel_time_min": float(row["scheduled_travel_time_min"]),
        "is_terminal": int(row["is_terminal"]),
        "is_transfer_hub": int(row["is_transfer_hub"]),
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "avg_occupancy_pct": float(row["avg_occupancy_pct"]),
        "trip_progress": float(row["trip_progress"]),
        "transit_delay_risk": float(row["transit_delay_risk"]),
        "road_surface": row["road_surface"],
        "weather_severity": float(row["weather_severity"]),
        "feels_like_c": float(row["feels_like_c"]),
    }


@router.post("/", response_model=ArrivalTimePredictionModelOutput)
def model_input(request: UserStopInput):
    master = _load_master()
    model = _load_model()

    raw = _resolve_features(request.stop_id, master)
    features = ArrivalTimePredictionFeatures(**raw)

    df = pd.DataFrame([features.model_dump()])
    df = df[FEATURE_ORDER]
    prediction = model.predict(df)[0]

    return ArrivalTimePredictionModelOutput(
        predicted_delay_min=float(np.round(prediction, 2))
    )
