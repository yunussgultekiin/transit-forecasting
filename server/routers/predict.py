from __future__ import annotations
from datetime import datetime, timedelta
from uuid import uuid4
from fastapi import APIRouter, Depends, HTTPException
from services.explanation_service import get_explanation_service
from services.prediction_service import PredictionService, get_prediction_service
from sqlalchemy.orm import Session
from database.database import get_db
from database.models import PredictionLog
from routers.schemas import (
    NextArrivalItem,
    PredictionMetadata,
    PredictionSummary,
    TaskExplanationSummary,
    UnifiedPredictionResponse,
    UserStopInput,
)

router = APIRouter(prefix="/predict", tags=["predict"])

@router.post("", response_model=UnifiedPredictionResponse)
def predict(
    request: UserStopInput,
    db: Session = Depends(get_db),
    prediction_service: PredictionService = Depends(get_prediction_service),
):
    try:
        features = prediction_service.build_features(request)
        prediction = prediction_service.predict(features)
        explanations = get_explanation_service().summarize(features, top_n=5)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}") from error

    request_id = str(uuid4())
    now = datetime.utcnow()
    snapshot = prediction_service.build_input_snapshot(features=features, request=request)

    metadata = PredictionMetadata(
        timestamp=now,
        request_id=request_id,
        arrival_model_name=prediction_service.ARRIVAL_MODEL_NAME,
        crowd_model_name=prediction_service.CROWD_MODEL_NAME,
        confidence_score=prediction.confidence_score,
        confidence_label=_build_confidence_label(prediction.confidence_score),
        advice=_build_explainable_advice(explanations=explanations),
    )

    summary = _build_prediction_summary(
        predicted_delay_min=prediction.predicted_delay_min,
        predicted_passengers_waiting=prediction.predicted_passengers_waiting,
    )
    next_arrivals = _build_next_arrivals(
        event_time=snapshot.event_time,
        minutes_to_next_bus=features.minutes_to_next_bus,
        headway_pressure=features.headway_pressure,
    )

    _log_prediction(
        db=db,
        request_id=request_id,
        request=request,
        prediction=prediction,
        input_snapshot=snapshot.model_dump(mode="json"),
        explanations=[item.model_dump(mode="json") for item in explanations],
        metadata=metadata.model_dump(mode="json"),
    )

    return UnifiedPredictionResponse(
        predicted_delay_min=prediction.predicted_delay_min,
        predicted_passengers_waiting=prediction.predicted_passengers_waiting,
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
    first_eta = max(1, int(round(minutes_to_next_bus)))

    if headway_pressure >= 2.5:
        gap_minutes = 7
    elif headway_pressure >= 1.6:
        gap_minutes = 6
    else:
        gap_minutes = 5

    arrivals: list[NextArrivalItem] = []
    for slot in range(3):
        eta_minutes = first_eta + (slot * gap_minutes)
        clock_time = event_time + timedelta(minutes=eta_minutes)
        arrivals.append(
            NextArrivalItem(
                clock_label=clock_time.strftime("%H:%M"),
                eta_label=f"{eta_minutes} min" if slot == 0 else f"+{eta_minutes} min",
            )
        )

    return arrivals


def _build_explainable_advice(explanations: list[TaskExplanationSummary]) -> str:
    arrival_summary = next(
        (item for item in explanations if item.model_name == "arrival_delay_model"),
        None,
    )
    crowd_summary = next(
        (item for item in explanations if item.model_name == "crowd_estimation_model"),
        None,
    )

    sentences: list[str] = []

    if arrival_summary and arrival_summary.top_features:
        arrival_sentence = _build_model_sentence(
            prefix="Delay estimate is mainly driven by",
            features=arrival_summary.top_features[:2],
        )
        sentences.append(arrival_sentence)

    if crowd_summary and crowd_summary.top_features:
        crowd_sentence = _build_model_sentence(
            prefix="Crowding estimate is mainly driven by",
            features=crowd_summary.top_features[:2],
        )
        sentences.append(crowd_sentence)

    action = _build_action_sentence(arrival_summary=arrival_summary, crowd_summary=crowd_summary)
    if action:
        sentences.append(action)

    return " ".join(sentences).strip()


def _build_model_sentence(prefix: str, features) -> str:
    formatted_parts: list[str] = []

    for feature in features:
        direction = "raising" if feature.impact > 0 else "reducing"
        if feature.value is None:
            formatted_parts.append(f"{feature.feature_label} ({direction} the prediction)")
        else:
            formatted_parts.append(
                f"{feature.feature_label} = {feature.value} ({direction} the prediction)"
            )

    if not formatted_parts:
        return ""

    if len(formatted_parts) == 1:
        body = formatted_parts[0]
    else:
        body = " and ".join(formatted_parts)

    return f"{prefix} {body}."


def _build_action_sentence(
    arrival_summary: TaskExplanationSummary | None,
    crowd_summary: TaskExplanationSummary | None,
) -> str:
    all_features = []
    if arrival_summary:
        all_features.extend(arrival_summary.top_features[:3])
    if crowd_summary:
        all_features.extend(crowd_summary.top_features[:3])

    feature_names = {item.feature_label.lower() for item in all_features}

    if any("traffic" in name for name in feature_names):
        return "Operational action: monitor traffic-sensitive segments and consider dispatch buffering."
    if any("occupancy" in name for name in feature_names) or any("crowding" in name for name in feature_names):
        return "Operational action: monitor stop crowding and consider capacity reinforcement."
    if any("weather" in name for name in feature_names) or any("precipitation" in name for name in feature_names):
        return "Operational action: monitor weather-driven disruptions and adjust rider messaging."
    if any("next bus gap" in name for name in feature_names) or any("headway" in name for name in feature_names):
        return "Operational action: monitor headway regularity and prevent bunching."
    return "Operational action: continue monitoring this stop and time window."


def _build_confidence_label(score: float) -> str:
    if score >= 0.8:
        return "high"
    if score >= 0.6:
        return "medium"
    return "low"


def _build_prediction_summary(
    predicted_delay_min: float,
    predicted_passengers_waiting: float,
) -> PredictionSummary:
    delay_status = (
        "high"
        if predicted_delay_min >= 8
        else "moderate"
        if predicted_delay_min >= 4
        else "stable"
    )

    crowd_status = (
        "heavy"
        if predicted_passengers_waiting >= 35
        else "moderate"
        if predicted_passengers_waiting >= 18
        else "light"
    )

    if delay_status == "high" or crowd_status == "heavy":
        note = "Operational pressure is elevated; monitor service reliability and crowding interventions."
    elif delay_status == "moderate" or crowd_status == "moderate":
        note = "Operational pressure is moderate; keep headway and rider guidance under observation."
    else:
        note = "Operational pressure is stable for the selected stop and time."

    return PredictionSummary(
        delay_status=delay_status,
        crowd_status=crowd_status,
        operational_note=note,
    )


def _log_prediction(
    db: Session,
    request_id: str,
    request: UserStopInput,
    prediction,
    input_snapshot: dict,
    explanations: list[dict],
    metadata: dict,
) -> None:
    event_time = request.event_time or datetime.utcnow()
    record = PredictionLog(
        request_id=request_id,
        timestamp=datetime.utcnow(),
        line_id=request.line_id or input_snapshot.get("line_id", "unknown"),
        stop_id=request.stop_id,
        event_time=event_time,
        predicted_delay_min=prediction.predicted_delay_min,
        predicted_passengers_waiting=prediction.predicted_passengers_waiting,
        live_overrides=(
            request.live_overrides.model_dump(exclude_none=True)
            if request.live_overrides is not None
            else None
        ),
        input_snapshot=input_snapshot,
        explanations=explanations,
        response_metadata=metadata,
    )

    try:
        db.add(record)
        db.commit()
    except Exception:
        db.rollback()
