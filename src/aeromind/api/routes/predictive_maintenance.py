from fastapi import APIRouter, HTTPException, status
from aeromind.schemas.prediction import RULPredictionRequest, RULPredictionResponse
from aeromind.services.rul_service import rul_service

router = APIRouter()


@router.get("/status")
async def prediction_status():
    return rul_service.status()


@router.post("/rul", response_model=RULPredictionResponse)
async def predict_remaining_useful_life(payload: RULPredictionRequest):
    try:
        return rul_service.predict(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
