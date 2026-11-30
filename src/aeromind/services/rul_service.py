from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from aeromind.core.config import settings
from aeromind.schemas.prediction import RULPredictionRequest


WARNING = (
    "Research demonstration using the NASA C-MAPSS FD001 test dataset. "
    "This estimate is not a live aircraft measurement, approved maintenance "
    "data, an airworthiness decision, or authorization to operate an aircraft."
)


class LSTMRegressor(nn.Module):
    """Architecture copied from Notebook 02; keep in sync with its checkpoint."""
    def __init__(self, n_features: int, hidden_size: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.20 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]).squeeze(1)


class RULService:
    def __init__(self):
        self._model = None
        self._scaler = None
        self._features: list[str] | None = None
        self._test_df: pd.DataFrame | None = None
        self._sequence_length = 30
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _artifact_paths(self) -> dict[str, Path]:
        return {
            "lstm_model": settings.lstm_model_file,
            "scaler": settings.dl_scaler_file,
            "features": settings.dl_features_file,
            "fd001_test_data": settings.test_data_file,
        }

    def status(self) -> dict:
        paths = self._artifact_paths()
        return {
            "module": "FD001 LSTM Remaining Useful Life prediction",
            "ready": all(path.exists() for path in paths.values()),
            "models_loaded": self._model is not None,
            "device": str(self._device),
            "sequence_length": self._sequence_length,
            "artifacts": {name: str(path) for name, path in paths.items()},
            "data_scope": "NASA C-MAPSS FD001 test split (100 engines)",
            "note": "Demo inference only; not a live aircraft sensor feed.",
        }

    def _load(self) -> None:
        if self._model is not None:
            return
        paths = self._artifact_paths()
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise RuntimeError("Missing RUL artifacts: " + ", ".join(missing))

        checkpoint = torch.load(paths["lstm_model"], map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise RuntimeError("LSTM checkpoint does not contain model_state_dict.")

        self._features = list(joblib.load(paths["features"]))
        if not self._features:
            raise RuntimeError("Saved LSTM feature list is empty.")
        self._sequence_length = int(checkpoint.get("sequence_length", 30))
        expected_features = int(checkpoint.get("n_features", len(self._features)))
        if expected_features != len(self._features):
            raise RuntimeError("Feature artifact length does not match checkpoint n_features.")

        self._scaler = joblib.load(paths["scaler"])
        if not hasattr(self._scaler, "transform"):
            raise RuntimeError("Saved scaler does not expose transform().")

        self._model = LSTMRegressor(n_features=len(self._features))
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._model.to(self._device)
        self._model.eval()

        columns = (
            ["engine_id", "cycle"]
            + [f"setting_{i}" for i in range(1, 4)]
            + [f"sensor_{i}" for i in range(1, 22)]
        )
        self._test_df = pd.read_csv(
            paths["fd001_test_data"], sep=r"\s+", header=None, names=columns
        )
        missing_features = [c for c in self._features if c not in self._test_df.columns]
        if missing_features:
            raise RuntimeError(f"FD001 data is missing model features: {missing_features}")

    def predict(self, payload: RULPredictionRequest) -> dict:
        self._load()
        assert self._test_df is not None and self._features is not None
        group = self._test_df[self._test_df["engine_id"] == payload.engine_id].sort_values("cycle")
        if group.empty:
            raise ValueError(f"Engine ID {payload.engine_id} was not found in FD001 test data.")

        values = group[self._features].astype(np.float64).to_numpy()
        scaled = self._scaler.transform(pd.DataFrame(values, columns=self._features)).astype(np.float32)
        if len(scaled) >= self._sequence_length:
            sequence = scaled[-self._sequence_length:]
        else:
            padding = np.repeat(scaled[[0]], self._sequence_length - len(scaled), axis=0)
            sequence = np.vstack([padding, scaled])

        tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            prediction = float(self._model(tensor).detach().cpu().item())
        prediction = max(0.0, prediction)

        return {
            "engine_id": int(payload.engine_id),
            "predicted_rul_cycles": round(prediction, 3),
            "model_name": "LSTM",
            "sequence_length": self._sequence_length,
            "data_source": "NASA C-MAPSS FD001 test_FD001.txt",
            "warning": WARNING,
        }


rul_service = RULService()
