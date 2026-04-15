from pathlib import Path
from datetime import datetime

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
        "weather_condition": row["weather_condition"],
        "temperature_c": float(row["temperature_c"]),
        "precipitation_mm": float(row["precipitation_mm"]),
        "wind_speed_kmh": float(row["wind_speed_kmh"]),
        "humidity_pct": float(row["humidity_pct"]),
        "feels_like_c": float(row["feels_like_c"]),
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "is_terminal": int(row["is_terminal"]),
        "is_transfer_hub": int(row["is_transfer_hub"]),
        "shelter_available": int(row["shelter_available"]),
        "bench_available": int(row["bench_available"]),
        "minutes_to_next_bus": float(row["minutes_to_next_bus"]),
        "num_stops": int(row["num_stops"]),
        "passenger_demand_multiplier": float(row["passenger_demand_multiplier"]),
        "weather_severity": float(row["weather_severity"]),
        "pf_avg_passengers_waiting": float(row["pf_avg_passengers_waiting"]),
        "pf_avg_passengers_boarding": float(row["pf_avg_passengers_boarding"]),
        "pf_avg_dwell_time_min": float(row["pf_avg_dwell_time_min"]),
        "pf_std_passengers_waiting": float(row["pf_std_passengers_waiting"]),
        "pf_max_passengers_waiting": float(row["pf_max_passengers_waiting"]),
        "headway_pressure": float(row["headway_pressure"]),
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
