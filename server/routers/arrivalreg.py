from fastapi import APIRouter, Depends, HTTPException
from routers.schemas import ArrivalTimePredictionModelOutput, UserStopInput
from services.prediction_service import PredictionService, get_prediction_service

router = APIRouter(prefix="/arrival", tags=["arrival"])

@router.post("/", response_model=ArrivalTimePredictionModelOutput)
def predict_arrival(
    request: UserStopInput,
    prediction_service: PredictionService = Depends(get_prediction_service),
) -> ArrivalTimePredictionModelOutput:
    try:
        features = prediction_service.build_features(request)
        prediction = prediction_service.predict(features)
        return ArrivalTimePredictionModelOutput(predicted_delay_min=prediction.predicted_delay_min)
    except HTTPException:
        raise
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
