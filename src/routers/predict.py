from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database.database import get_db
from database.models import PredictionLog
from routers.schemas import PredictionMetadata, UnifiedPredictionResponse, UserStopInput
from services.explanation_service import get_explanation_service
from services.prediction_service import PredictionService, get_prediction_service

router = APIRouter(prefix="/predict", tags=["predict"])


@router.post("", response_model=UnifiedPredictionResponse)
def predict(
    request: UserStopInput,
    db: Session = Depends(get_db),
    prediction_service: PredictionService = Depends(get_prediction_service),
):
    """
    Description
    -----------
    Unified transit prediction endpoint that returns delay + crowd estimates
    with lightweight SHAP explanations.

    Parameters
    ----------
    request : UserStopInput
        Stop/line selection and optional live overrides.
    db : Session
        SQLAlchemy session used only for logging predictions.
    prediction_service : PredictionService
        Shared inference service for feature construction and model inference.

    Returns
    -------
    UnifiedPredictionResponse
        Predictions, input snapshot, explanations, and metadata.
    """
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
    metadata = PredictionMetadata(
        timestamp=now,
        request_id=request_id,
        arrival_model_name=prediction_service.ARRIVAL_MODEL_NAME,
        crowd_model_name=prediction_service.CROWD_MODEL_NAME,
        confidence_score=prediction.confidence_score,
        advice=_build_advice(
            predicted_delay_min=prediction.predicted_delay_min,
            predicted_passengers_waiting=prediction.predicted_passengers_waiting,
        ),
    )
    snapshot = prediction_service.build_input_snapshot(features=features, request=request)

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
        explanations=explanations,
        metadata=metadata,
    )


def _build_advice(predicted_delay_min: float, predicted_passengers_waiting: float) -> str:
    if predicted_delay_min >= 15 or predicted_passengers_waiting >= 45:
        return "High congestion risk. Consider dispatch reinforcement and rider alerts."
    if predicted_delay_min >= 8 or predicted_passengers_waiting >= 30:
        return "Moderate pressure expected. Monitor headway and occupancy closely."
    return "Operational outlook is stable for this stop and time window."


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
