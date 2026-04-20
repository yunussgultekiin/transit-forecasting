from __future__ import annotations
from datetime import datetime, timedelta
from uuid import uuid4
from fastapi import APIRouter, HTTPException
from models.inference import (
    get_arrival_predictor,
    get_crowd_predictor,
    get_crowding_predictor,
)
from services.explanation_service import get_explanation_service
from services.prediction_service import get_prediction_service
from services import get_logger
from models.config import (
    ARRIVAL_TASK_ID,
    CROWD_TASK_ID,
    CROWDING_TASK_ID,
)
from .config import (
    ROUTER_LOGGER_NAME,
    CLOCK_TIME_FORMAT,
    CROWD_STATUS_LABELS,
    DELAY_STATUS_THRESHOLD_HIGH,
    DELAY_STATUS_THRESHOLD_MODERATE,
    DEFAULT_EXPLANATION_TOP_N,
    ETA_LABEL_OFFSET_TEMPLATE,
    ETA_LABEL_TEMPLATE,
    HEADWAY_PRESSURE_GAP_MINUTES_HIGH,
    HEADWAY_PRESSURE_GAP_MINUTES_LOW,
    HEADWAY_PRESSURE_GAP_MINUTES_MEDIUM,
    HEADWAY_PRESSURE_THRESHOLD_HIGH,
    HEADWAY_PRESSURE_THRESHOLD_MEDIUM,
    MIN_NEXT_ARRIVAL_ETA_MINUTES,
    NEXT_ARRIVAL_SLOT_COUNT,
    OPERATIONAL_NOTE_ELEVATED,
    OPERATIONAL_NOTE_MODERATE,
    OPERATIONAL_NOTE_STABLE,
)
from .schemas import (
    NextArrivalItem,
    PredictionMetadata,
    PredictionSummary,
    UnifiedPredictionResponse,
    TransitPredictionFeatures,
    PredictionInputSnapshot,
    UserStopInput,
)

router = APIRouter(prefix="/predict", tags=["predict"])
logger = get_logger(ROUTER_LOGGER_NAME)


@router.post("", response_model=UnifiedPredictionResponse)
def predict(
    request: TransitPredictionFeatures | UserStopInput,
):
    if isinstance(request, UserStopInput):
        prediction_service = get_prediction_service()
        features = prediction_service.build_features(request)
        snapshot = prediction_service.build_input_snapshot(features=features, request=request)
    else:
        features = request
        event_time = features.event_time or datetime.utcnow()
        snapshot = _build_input_snapshot(features=features, event_time=event_time)

    try:
        arrival_result = get_arrival_predictor().predict(features.model_dump())
        crowd_result = get_crowd_predictor().predict(features.model_dump())
        crowding_result = get_crowding_predictor().predict(features.model_dump())
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}") from error

    request_id = str(uuid4())
    now = datetime.utcnow()
    predicted_delay_min = float(arrival_result["prediction"]["delay_min"])
    predicted_passengers_waiting = float(crowd_result["prediction"]["passengers_waiting"])
    predicted_crowding_level = str(crowding_result["prediction"]["crowding_level"])

    try:
        explanations = get_explanation_service().summarize(
            features=features,
            predicted_delay_min=predicted_delay_min,
            predicted_passengers_waiting=predicted_passengers_waiting,
            predicted_crowding_level=predicted_crowding_level,
            top_n=DEFAULT_EXPLANATION_TOP_N,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Explanation generation failed: {error}") from error

    metadata = PredictionMetadata(
        timestamp=now,
        request_id=request_id,
        arrival_model_name=ARRIVAL_TASK_ID,
        crowd_model_name=CROWD_TASK_ID,
        crowding_model_name=CROWDING_TASK_ID,
        advice=_build_concise_advice(
            predicted_delay_min=predicted_delay_min,
            predicted_passengers_waiting=predicted_passengers_waiting,
            predicted_crowding_level=predicted_crowding_level,
        ),
    )

    summary = _build_prediction_summary(
        predicted_delay_min=predicted_delay_min,
        predicted_crowding_level=predicted_crowding_level,
    )
    next_arrivals = _build_next_arrivals(
        event_time=snapshot.event_time,
        minutes_to_next_bus=features.minutes_to_next_bus,
        headway_pressure=features.headway_pressure,
    )

    logger.info(
        "Request %s predictions: delay=%.2f crowd=%.2f level=%s",
        request_id,
        predicted_delay_min,
        predicted_passengers_waiting,
        predicted_crowding_level,
    )

    return UnifiedPredictionResponse(
        predicted_delay_min=predicted_delay_min,
        predicted_passengers_waiting=predicted_passengers_waiting,
        predicted_crowding_level=predicted_crowding_level,
        input_snapshot=snapshot,
        next_arrivals=next_arrivals,
        explanations=explanations,
        metadata=metadata,
        summary=summary,
    )


def _build_next_arrivals(
    event_time: datetime,
    minutes_to_next_bus: float,
    headway_pressure: float,
) -> list[NextArrivalItem]:
    first_eta = max(MIN_NEXT_ARRIVAL_ETA_MINUTES, int(round(minutes_to_next_bus)))

    if headway_pressure >= HEADWAY_PRESSURE_THRESHOLD_HIGH:
        gap_minutes = HEADWAY_PRESSURE_GAP_MINUTES_HIGH
    elif headway_pressure >= HEADWAY_PRESSURE_THRESHOLD_MEDIUM:
        gap_minutes = HEADWAY_PRESSURE_GAP_MINUTES_MEDIUM
    else:
        gap_minutes = HEADWAY_PRESSURE_GAP_MINUTES_LOW

    arrivals: list[NextArrivalItem] = []
    for slot in range(NEXT_ARRIVAL_SLOT_COUNT):
        eta_minutes = first_eta + (slot * gap_minutes)
        clock_time = event_time + timedelta(minutes=eta_minutes)
        arrivals.append(
            NextArrivalItem(
                clock_label=clock_time.strftime(CLOCK_TIME_FORMAT),
                eta_label=(
                    ETA_LABEL_TEMPLATE.format(eta=eta_minutes)
                    if slot == 0
                    else ETA_LABEL_OFFSET_TEMPLATE.format(eta=eta_minutes)
                ),
            )
        )

    return arrivals


def _build_input_snapshot(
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


def _build_concise_advice(
    predicted_delay_min: float,
    predicted_passengers_waiting: float,
    predicted_crowding_level: str,
) -> str:
    waiting_count = max(0, int(round(predicted_passengers_waiting)))
    crowding_label = str(predicted_crowding_level).replace("_", " ").lower()

    if predicted_delay_min <= 1:
        delay_sentence = "The bus is expected to stay close to schedule."
    elif predicted_delay_min <= 4:
        delay_sentence = "A small delay is expected on this route."
    else:
        delay_sentence = "A noticeable delay is expected on this route."

    crowd_sentence = f"{_format_people_phrase(waiting_count)} ({crowding_label} crowding)."
    return f"{delay_sentence} {crowd_sentence}"


def _format_people_phrase(waiting_count: int) -> str:
    if waiting_count == 1:
        return "Around 1 person is expected at this stop"
    return f"Around {waiting_count} people are expected at this stop"


def _build_prediction_summary(
    predicted_delay_min: float,
    predicted_crowding_level: str,
) -> PredictionSummary:
    delay_status = (
        "high"
        if predicted_delay_min >= DELAY_STATUS_THRESHOLD_HIGH
        else "moderate"
        if predicted_delay_min >= DELAY_STATUS_THRESHOLD_MODERATE
        else "stable"
    )

    crowd_status = CROWD_STATUS_LABELS.get(predicted_crowding_level, "moderate")

    if delay_status == "high" or crowd_status == "heavy":
        note = OPERATIONAL_NOTE_ELEVATED
    elif delay_status == "moderate" or crowd_status == "moderate":
        note = OPERATIONAL_NOTE_MODERATE
    else:
        note = OPERATIONAL_NOTE_STABLE

    return PredictionSummary(
        delay_status=delay_status,
        crowd_status=crowd_status,
        operational_note=note,
    )