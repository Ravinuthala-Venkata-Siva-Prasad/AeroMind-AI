
import json
import urllib.request

import pandas as pd


# NASA FD001 dataset path
DATA_PATH = (
    "data/raw/CMAPSSData/test_FD001.txt"
)

# Exact 17 features from Notebook 02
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


# Read NASA dataset
df = pd.read_csv(
    DATA_PATH,
    sep=r"\s+",
    header=None,
    names=ALL_COLUMNS
)

# Select engine 1
engine_data = df[
    df["engine_id"] == 1
].sort_values("cycle")

# Select its last 30 cycles
last_30_cycles = engine_data.tail(30)

if len(last_30_cycles) != 30:
    raise ValueError(
        "Engine 1 does not have 30 available cycles."
    )

# Prepare request
sequence = last_30_cycles[
    FEATURE_COLUMNS
].to_dict(orient="records")

payload = {
    "engine_id": 1,
    "sequence": sequence
}

# Send request to FastAPI
url = "http://127.0.0.1:8000/api/predict/rul"

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json"
    },
    method="POST"
)

try:

    with urllib.request.urlopen(request) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

        print("\nAEROMIND AI RUL PREDICTION")
        print("-------------------------")

        print(
            "Engine ID:",
            result["engine_id"]
        )

        print(
            "Predicted RUL:",
            result["predicted_rul_cycles"],
            "cycles"
        )

        print(
            "Model:",
            result["model_name"]
        )

        print(
            "Warning:",
            result["warning"]
        )

except Exception as exc:

    print("API request failed:", exc)
