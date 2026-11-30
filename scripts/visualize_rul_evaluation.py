
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "rul_evaluation_fd001.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load evaluation results
df = pd.read_csv(INPUT_FILE)

actual = df["actual_rul"]
predicted = df["predicted_rul"]
errors = predicted - actual


# =====================================
# 1. Prediction Error Distribution
# =====================================

plt.figure(figsize=(8, 6))

plt.hist(
    errors,
    bins=20,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero error"
)

plt.xlabel("Prediction Error (cycles)")
plt.ylabel("Number of Engines")
plt.title("LSTM Prediction Error Distribution")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    OUTPUT_DIR / "prediction_error_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================
# 2. Actual RUL vs Absolute Error
# =====================================

plt.figure(figsize=(8, 6))

plt.scatter(
    actual,
    df["absolute_error"],
    alpha=0.7
)

plt.xlabel("Actual RUL (cycles)")
plt.ylabel("Absolute Prediction Error (cycles)")
plt.title("Actual RUL vs Absolute Prediction Error")
plt.grid(alpha=0.3)

plt.savefig(
    OUTPUT_DIR / "actual_rul_vs_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("Missing evaluation plots generated successfully.")

for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)
