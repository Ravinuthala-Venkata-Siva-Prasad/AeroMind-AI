from fastapi import APIRouter, HTTPException, status
from aeromind.schemas.rag import RAGQueryRequest, RAGQueryResponse
from aeromind.services.rag_service import rag_service

router = APIRouter()


@router.get("/status")
async def rag_status():
    return rag_service.status()


@router.post("/query", response_model=RAGQueryResponse)
async def query_maintenance_records(payload: RAGQueryRequest):
    try:
        return rag_service.query(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
