from pydantic import BaseModel, Field, ConfigDict
from aeromind.schemas.rag import RAGSource


class MaintenanceInsightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine_id: int = Field(default=1, ge=1, le=100)
    question: str = Field(..., min_length=5, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class RULInsight(BaseModel):
    engine_id: int
    predicted_rul_cycles: float
    model_name: str
    sequence_length: int
    data_source: str
    warning: str


class RAGInsight(BaseModel):
    question: str
    answer: str
    sources: list[RAGSource]
    citation_integrity_pass: bool
    disclaimer: str


class MaintenanceInsightResponse(BaseModel):
    rul: RULInsight
    maintenance_records: RAGInsight
