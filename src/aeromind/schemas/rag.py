from pydantic import BaseModel, Field, ConfigDict


class RAGQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., min_length=5, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class RAGSource(BaseModel):
    record_id: str
    score: float | None = None
    problem_text: str = ""
    action_text: str = ""


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[RAGSource]
    citation_integrity_pass: bool
    disclaimer: str
