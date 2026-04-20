from fastapi import APIRouter, HTTPException
from models.inference import get_crowd_predictor, get_crowding_predictor
from routers.schemas import PassengersWaitingPredictionModelOutput, TransitPredictionFeatures
from services import get_logger
from routers.config import API_LOGGER_NAME

router = APIRouter(prefix="/crowd", tags=["crowd"])
logger = get_logger(API_LOGGER_NAME)

@router.post("/", response_model=PassengersWaitingPredictionModelOutput)
def predict_crowd(
    features: TransitPredictionFeatures,
) -> PassengersWaitingPredictionModelOutput:
    try:
        predictor = get_crowd_predictor()
        result = predictor.predict(features.model_dump())
        predicted_passengers_waiting = float(result["prediction"]["passengers_waiting"])
        crowding_result = get_crowding_predictor().predict(features.model_dump())
        predicted_crowding_level = str(crowding_result["prediction"]["crowding_level"])
        logger.info(
            "Crowd prediction: passengers=%.2f level=%s",
            predicted_passengers_waiting,
            predicted_crowding_level,
        )
        return PassengersWaitingPredictionModelOutput(
            predicted_passengers_waiting=predicted_passengers_waiting,
            predicted_crowding_level=predicted_crowding_level,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
