from pydantic import BaseModel, Field, ConfigDict


class RULPredictionRequest(BaseModel):
    """Demo inference for one engine in the NASA C-MAPSS FD001 test split.

    This endpoint uses the final 30 observed cycles for the selected engine.
    It is not a live aircraft sensor interface.
    """
    model_config = ConfigDict(extra="forbid")
    engine_id: int = Field(default=1, ge=1, le=100)


class RULPredictionResponse(BaseModel):
    engine_id: int
    predicted_rul_cycles: float
    model_name: str
    sequence_length: int
    data_source: str
    warning: str
