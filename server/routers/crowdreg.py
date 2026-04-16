from fastapi import APIRouter, Depends, HTTPException
from routers.schemas import PassengersWaitingPredictionModelOutput, UserStopInput
from services.prediction_service import PredictionService, get_prediction_service

router = APIRouter(prefix="/crowd", tags=["crowd"])

@router.post("/", response_model=PassengersWaitingPredictionModelOutput)
def predict_crowd(
    request: UserStopInput,
    prediction_service: PredictionService = Depends(get_prediction_service),
) -> PassengersWaitingPredictionModelOutput:
    try:
        features = prediction_service.build_features(request)
        prediction = prediction_service.predict(features)
        return PassengersWaitingPredictionModelOutput(
            predicted_passengers_waiting=prediction.predicted_passengers_waiting
        )
    except HTTPException:
        raise
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
