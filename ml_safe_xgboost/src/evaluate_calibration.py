
import os
import sys
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = str(Path(__file__).resolve().parent.parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import label_binarize

try:
    from data_split import (
        DATA_PATH,
        LABEL_NAMES as CLASS_NAMES,
        RANDOM_STATE,
        load_and_split_data,
    )
    from clinical_safety import (
        apply_temperature_scaling,
        compute_ece,
        load_safety_config,
    )
except ImportError:
    from src.data_split import (
        DATA_PATH,
        LABEL_NAMES as CLASS_NAMES,
        RANDOM_STATE,
        load_and_split_data,
    )
    from src.clinical_safety import (
        apply_temperature_scaling,
        compute_ece,
        load_safety_config,
    )

warnings.filterwarnings("ignore")

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

MODEL_PATH = "models/optimized_xgboost_pipeline.joblib"
SAFETY_CONFIG_PATH = "models/clinical_safety_config.json"
OUTPUT_DIR = "reports/calibration"

CLASS_IDS = [0, 1, 2]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

print("\nLoading dataset and recreating 70/10/20 grouped test split...")
splits = load_and_split_data(DATA_PATH, random_state=RANDOM_STATE)

print("Loading trained model...")
model = joblib.load(MODEL_PATH)

print("Total records:", len(splits["X"]))

X_test = splits["X_test"]
y_test = splits["y_test"]

print("Test records:", len(X_test))


# ==========================================
# 4. GENERATE PROBABILITIES
# ==========================================

print("\nGenerating probability predictions...")

raw_probabilities = model.predict_proba(X_test)

# Align probability columns with class IDs 0, 1, 2
model_classes = list(model.classes_)

probabilities = np.zeros((len(X_test), 3))

for class_id in CLASS_IDS:
    if class_id not in model_classes:
        raise ValueError(
            f"Model is missing class {class_id}"
        )

    source_column = model_classes.index(class_id)
    probabilities[:, class_id] = raw_probabilities[:, source_column]

raw_ece = compute_ece(y_test.to_numpy(), probabilities)
if os.path.exists(SAFETY_CONFIG_PATH):
    safety_config = load_safety_config(SAFETY_CONFIG_PATH)
    probabilities = apply_temperature_scaling(
        probabilities,
        safety_config["temperature"],
    )
cal_ece = compute_ece(y_test.to_numpy(), probabilities)
print(
    f"Top-Label ECE | Raw: {raw_ece['top_label_ece']:.4f} | "
    f"Calibrated: {cal_ece['top_label_ece']:.4f}"
)


# ==========================================
# 5. CALCULATE MULTICLASS BRIER SCORES
# ==========================================

print("\nCalculating Brier scores...")

y_binary = label_binarize(
    y_test,
    classes=CLASS_IDS
)

class_brier_scores = {}

for i, class_name in enumerate(CLASS_NAMES):

    score = brier_score_loss(
        y_binary[:, i],
        probabilities[:, i]
    )

    class_brier_scores[class_name] = float(score)

    print(f"{class_name} Brier Score: {score:.6f}")

macro_brier = np.mean(
    list(class_brier_scores.values())
)

print(f"Macro Brier Score: {macro_brier:.6f}")


# ==========================================
# 6. CALIBRATION CURVES
# ==========================================

print("\nGenerating calibration curves...")

plt.figure(figsize=(9, 7))

calibration_results = {}

for i, class_name in enumerate(CLASS_NAMES):

    fraction_positive, mean_predicted = calibration_curve(
        y_binary[:, i],
        probabilities[:, i],
        n_bins=10,
        strategy="uniform"
    )

    calibration_results[class_name] = {
        "fraction_positive": fraction_positive.tolist(),
        "mean_predicted_probability": mean_predicted.tolist()
    }

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        linewidth=2,
        label=class_name
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="black",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.title("Multiclass Probability Calibration")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "01_calibration_curves.png"),
    dpi=300
)

plt.close()


# ==========================================
# 7. CLASS-WISE BRIER SCORE GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.bar(
    list(class_brier_scores.keys()),
    list(class_brier_scores.values())
)

plt.ylabel("Brier Score (Lower is Better)")
plt.title("Class-wise Brier Scores")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "02_brier_scores.png"),
    dpi=300
)

plt.close()


# ==========================================
# 8. SAVE RESULTS
# ==========================================

results = {
    "test_records": int(len(X_test)),
    "class_brier_scores": class_brier_scores,
    "macro_brier_score": float(macro_brier),
    "calibration_curves": calibration_results,
    "note": (
        "Evaluation uses the grouped test split. "
        "Calibration on this dataset does not establish "
        "clinical reliability or real-world calibration."
    )
}

with open(
    os.path.join(OUTPUT_DIR, "calibration_summary.json"),
    "w"
) as file:
    json.dump(results, file, indent=4)

pd.DataFrame([
    {
        "Class": class_name,
        "Brier_Score": score
    }
    for class_name, score in class_brier_scores.items()
]).to_csv(
    os.path.join(OUTPUT_DIR, "calibration_metrics.csv"),
    index=False
)


# ==========================================
# 9. COMPLETION
# ==========================================

print("\n========================================")
print("CALIBRATION EVALUATION COMPLETED")
print("========================================")

print("\nFinal Brier Scores:")

for class_name, score in class_brier_scores.items():
    print(f"{class_name}: {score:.6f}")

print(f"\nMacro Brier Score: {macro_brier:.6f}")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)

print("\nAll calibration results saved successfully!")
