from fastapi import APIRouter, HTTPException, status
from aeromind.schemas.combined import MaintenanceInsightRequest, MaintenanceInsightResponse
from aeromind.services.maintenance_service import maintenance_insight_service

router = APIRouter()


@router.post("/insights", response_model=MaintenanceInsightResponse)
async def combined_maintenance_insights(payload: MaintenanceInsightRequest):
    """Return a demo FD001 RUL estimate and a separate MaintNet RAG summary."""
    try:
        return maintenance_insight_service.run(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
