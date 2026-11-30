from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AeroMind AI"
    APP_ENV: str = "development"
    DEBUG: bool = False
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

    GROQ_API_KEY: str | None = None
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    CORS_ORIGINS: list[str] = ["http://127.0.0.1:8000", "http://localhost:8000"]

    # Optional environment overrides. If omitted, paths resolve from PROJECT_ROOT.
    LSTM_MODEL_PATH: Path | None = None
    DL_SCALER_PATH: Path | None = None
    DL_FEATURES_PATH: Path | None = None
    TEST_DATA_PATH: Path | None = None
    FAISS_INDEX_PATH: Path | None = None
    RAG_METADATA_PATH: Path | None = None
    HYBRID_RAG_CONFIG_PATH: Path | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def artifact(self, override: Path | None, *parts: str) -> Path:
        return (override or self.PROJECT_ROOT.joinpath(*parts)).resolve()

    @property
    def lstm_model_file(self) -> Path:
        return self.artifact(self.LSTM_MODEL_PATH, "models", "trained", "aeromind_fd001_lstm.pth")

    @property
    def dl_scaler_file(self) -> Path:
        return self.artifact(self.DL_SCALER_PATH, "models", "trained", "aeromind_fd001_dl_scaler.joblib")

    @property
    def dl_features_file(self) -> Path:
        return self.artifact(self.DL_FEATURES_PATH, "models", "trained", "aeromind_fd001_dl_features.joblib")

    @property
    def test_data_file(self) -> Path:
        return self.artifact(self.TEST_DATA_PATH, "data", "raw", "CMAPSSData", "test_FD001.txt")

    @property
    def faiss_index_file(self) -> Path:
        return self.artifact(self.FAISS_INDEX_PATH, "models", "rag", "faiss_index", "maintnet_faiss.index")

    @property
    def rag_metadata_file(self) -> Path:
        return self.artifact(self.RAG_METADATA_PATH, "models", "rag", "faiss_index", "maintnet_metadata.csv")

    @property
    def hybrid_config_file(self) -> Path:
        return self.artifact(self.HYBRID_RAG_CONFIG_PATH, "models", "hybrid_rag", "hybrid_rag_config.json")


settings = Settings()
