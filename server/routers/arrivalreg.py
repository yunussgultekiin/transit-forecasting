from fastapi import APIRouter, HTTPException
from models.inference import get_arrival_predictor
from routers.schemas import ArrivalTimePredictionModelOutput, TransitPredictionFeatures
from services import get_logger
from routers.config import API_LOGGER_NAME

router = APIRouter(prefix="/arrival", tags=["arrival"])
logger = get_logger(API_LOGGER_NAME)

@router.post("/", response_model=ArrivalTimePredictionModelOutput)
def predict_arrival(
    features: TransitPredictionFeatures,
) -> ArrivalTimePredictionModelOutput:
    try:
        predictor = get_arrival_predictor()
        result = predictor.predict(features.model_dump())
        predicted_delay_min = float(result["prediction"]["delay_min"])
        logger.info("Arrival prediction: delay=%.2f", predicted_delay_min)
        return ArrivalTimePredictionModelOutput(predicted_delay_min=predicted_delay_min)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
