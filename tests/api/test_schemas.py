import pytest
from pydantic import ValidationError
from aeromind.schemas.prediction import RULPredictionRequest
from aeromind.schemas.rag import RAGQueryRequest
from aeromind.schemas.combined import MaintenanceInsightRequest


def test_rul_engine_id_bounds():
    assert RULPredictionRequest(engine_id=1).engine_id == 1
    with pytest.raises(ValidationError):
        RULPredictionRequest(engine_id=101)


def test_rag_request_validation():
    assert RAGQueryRequest(question="Find engine oil leaks", top_k=5).top_k == 5
    with pytest.raises(ValidationError):
        RAGQueryRequest(question="bad", top_k=5)


def test_combined_request():
    request = MaintenanceInsightRequest(engine_id=2, question="Summarize oil leak records")
    assert request.engine_id == 2
    assert request.top_k == 5
