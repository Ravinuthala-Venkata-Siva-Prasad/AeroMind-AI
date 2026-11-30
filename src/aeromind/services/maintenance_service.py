from aeromind.schemas.combined import MaintenanceInsightRequest
from aeromind.schemas.prediction import RULPredictionRequest
from aeromind.schemas.rag import RAGQueryRequest
from aeromind.services.rul_service import rul_service
from aeromind.services.rag_service import rag_service


class MaintenanceInsightService:
    """Coordinates the separate RUL and historical-record services."""
    def run(self, payload: MaintenanceInsightRequest) -> dict:
        rul = rul_service.predict(RULPredictionRequest(engine_id=payload.engine_id))
        rag = rag_service.query(RAGQueryRequest(question=payload.question, top_k=payload.top_k))
        return {"rul": rul, "maintenance_records": rag}


maintenance_insight_service = MaintenanceInsightService()
