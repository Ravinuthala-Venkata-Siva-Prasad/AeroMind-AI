
import json
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CMAPSSData"
)

TEST_FILE = DATA_PATH / "test_FD001.txt"
RUL_FILE = DATA_PATH / "RUL_FD001.txt"

OUTPUT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "rul_evaluation_fd001.csv"

API_URL = "http://127.0.0.1:8000/api/predict/rul"

SEQUENCE_LENGTH = 30


# =====================================================
# 2. FEATURE CONFIGURATION
# =====================================================

FEATURE_COLUMNS = [
    "setting_1",
    "setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21"
]

ALL_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


# =====================================================
# 3. LOAD TEST DATA
# =====================================================

def load_test_data():

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    if not RUL_FILE.exists():
        raise FileNotFoundError(
            f"RUL labels not found: {RUL_FILE}"
        )

    test_df = pd.read_csv(
        TEST_FILE,
        sep=r"\s+",
        header=None,
        names=ALL_COLUMNS
    )

    actual_rul = pd.read_csv(
        RUL_FILE,
        sep=r"\s+",
        header=None
    ).iloc[:, 0].to_numpy()

    engine_ids = sorted(
        test_df["engine_id"].unique()
    )

    if len(engine_ids) != len(actual_rul):
        raise ValueError(
            "Number of test engines does not match "
            "number of RUL labels."
        )

    print("Test dataset loaded successfully.")
    print("Total engines:", len(engine_ids))
    print("Total test rows:", len(test_df))

    return test_df, actual_rul, engine_ids


# =====================================================
# 4. SEND ONE ENGINE TO FASTAPI
# =====================================================

def predict_engine(engine_id, engine_data):

    engine_data = engine_data.sort_values("cycle")

    last_cycles = engine_data.tail(
        SEQUENCE_LENGTH
    )

    if len(last_cycles) != SEQUENCE_LENGTH:
        raise ValueError(
            f"Engine {engine_id} has fewer than "
            f"{SEQUENCE_LENGTH} cycles."
        )

    sequence = last_cycles[
        FEATURE_COLUMNS
    ].to_dict(orient="records")

    payload = {
        "engine_id": int(engine_id),
        "sequence": sequence
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=60
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

            return float(
                result["predicted_rul_cycles"]
            )

    except urllib.error.HTTPError as exc:

        error_body = exc.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"API failed for engine {engine_id}: "
            f"HTTP {exc.code}: {error_body}"
        ) from exc


# =====================================================
# 5. NASA ASYMMETRIC SCORE
# =====================================================

def nasa_score(y_true, y_pred):

    errors = y_pred - y_true

    scores = np.where(
        errors < 0,
        np.expm1(-errors / 13.0),
        np.expm1(errors / 10.0)
    )

    return float(np.sum(scores))


# =====================================================
# 6. EVALUATE ALL ENGINES
# =====================================================

def evaluate_model():

    test_df, actual_rul, engine_ids = load_test_data()

    predictions = []

    print("\nStarting API evaluation...")
    print("This will send one request per engine.\n")

    for index, engine_id in enumerate(engine_ids):

        engine_data = test_df[
            test_df["engine_id"] == engine_id
        ]

        prediction = predict_engine(
            engine_id,
            engine_data
        )

        predictions.append(prediction)

        print(
            f"Engine {engine_id:03d} | "
            f"Actual RUL: {actual_rul[index]:7.2f} | "
            f"Predicted RUL: {prediction:9.2f}"
        )

    y_true = np.asarray(
        actual_rul,
        dtype=np.float64
    )

    y_pred = np.asarray(
        predictions,
        dtype=np.float64
    )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            "Predictions contain invalid values."
        )

    # -------------------------------------------------
    # Evaluation metrics
    # -------------------------------------------------

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    score = nasa_score(
        y_true,
        y_pred
    )

    # -------------------------------------------------
    # Save engine-level results
    # -------------------------------------------------

    results_df = pd.DataFrame({
        "engine_id": engine_ids,
        "actual_rul": y_true,
        "predicted_rul": y_pred,
        "absolute_error": np.abs(y_true - y_pred),
        "signed_error": y_pred - y_true
    })

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # -------------------------------------------------
    # Print final report
    # -------------------------------------------------

    print("\n" + "=" * 55)
    print("AEROMIND AI - LSTM EVALUATION REPORT")
    print("=" * 55)

    print("Dataset: NASA C-MAPSS FD001")
    print("Model: LSTM")
    print("Total engines:", len(y_true))

    print("\nEvaluation Metrics")
    print("-" * 35)

    print(f"MAE:       {mae:.4f} cycles")
    print(f"RMSE:      {rmse:.4f} cycles")
    print(f"R2 Score:  {r2:.4f}")
    print(f"NASA Score: {score:.4f}")

    print("\nResults saved to:")
    print(OUTPUT_FILE)

    print("=" * 55)


# =====================================================
# 7. MAIN
# =====================================================

if __name__ == "__main__":

    evaluate_model()
