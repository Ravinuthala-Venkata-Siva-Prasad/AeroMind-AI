from fastapi import APIRouter
from aeromind.api.routes.health import router as health_router
from aeromind.api.routes.info import router as info_router
from aeromind.api.routes.predictive_maintenance import router as prediction_router
from aeromind.api.routes.rag import router as rag_router
from aeromind.api.routes.maintenance import router as maintenance_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["Health"])
api_router.include_router(info_router, tags=["Information"])
api_router.include_router(prediction_router, prefix="/predict", tags=["Predictive Maintenance"])
api_router.include_router(rag_router, prefix="/rag", tags=["Hybrid RAG"])
api_router.include_router(maintenance_router, prefix="/maintenance", tags=["Combined Insights"])
