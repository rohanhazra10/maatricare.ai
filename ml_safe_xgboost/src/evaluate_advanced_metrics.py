
import os
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = str(Path(__file__).resolve().parent.parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize

try:
    from data_split import (
        DATA_PATH,
        LABEL_NAMES as CLASS_NAMES,
        RANDOM_STATE,
        load_and_split_data,
    )
    from clinical_safety import apply_clinical_safety_batch, load_safety_config
except ImportError:
    from src.data_split import (
        DATA_PATH,
        LABEL_NAMES as CLASS_NAMES,
        RANDOM_STATE,
        load_and_split_data,
    )
    from src.clinical_safety import apply_clinical_safety_batch, load_safety_config


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/optimized_xgboost_pipeline.joblib"
SAFETY_CONFIG_PATH = "models/clinical_safety_config.json"
OUTPUT_DIR = "reports/advanced_metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

print("\nLoading dataset and recreating 70/10/20 grouped test split...")

splits = load_and_split_data(DATA_PATH, random_state=RANDOM_STATE)

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

X_test = splits["X_test"]
y_test = splits["y_test"]

print("Test records:", len(X_test))


# ==========================================
# 4. PREDICTIONS AND PROBABILITIES
# ==========================================

print("\nGenerating predictions...")

raw_probabilities = model.predict_proba(X_test)

# Align probability columns with class IDs 0, 1, 2.

model_classes = list(model.classes_)

if set(model_classes) != {0, 1, 2}:
    raise ValueError(
        f"Unexpected model classes: {model_classes}"
    )

class_positions = [
    model_classes.index(i)
    for i in range(3)
]

y_proba = raw_probabilities[:, class_positions]

if os.path.exists(SAFETY_CONFIG_PATH):
    safety_config = load_safety_config(SAFETY_CONFIG_PATH)
    safe_out = apply_clinical_safety_batch(X_test, y_proba, safety_config)
    y_pred = safe_out["predictions"]
    y_proba = safe_out["calibrated_probabilities"]
else:
    y_pred = model.predict(X_test)

y_test_binary = label_binarize(
    y_test,
    classes=[0, 1, 2]
)


# ==========================================
# 5. CALCULATE SPECIFICITY
# ==========================================

print("\nCalculating specificity...")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2]
)

specificity_results = {}

for i, class_name in enumerate(CLASS_NAMES):

    TP = cm[i, i]

    FN = cm[i, :].sum() - TP

    FP = cm[:, i].sum() - TP

    TN = cm.sum() - (TP + FN + FP)

    specificity = (
        TN / (TN + FP)
        if (TN + FP) > 0
        else 0.0
    )

    specificity_results[class_name] = float(specificity)

    print(
        f"{class_name} Specificity: "
        f"{specificity:.4f}"
    )

macro_specificity = np.mean(
    list(specificity_results.values())
)


# ==========================================
# 6. ROC-AUC
# ==========================================

print("\nCalculating ROC-AUC...")

roc_results = {}

plt.figure(figsize=(9, 7))

for i, class_name in enumerate(CLASS_NAMES):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    roc_auc = roc_auc_score(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    roc_results[class_name] = float(roc_auc)

    plt.plot(
        fpr,
        tpr,
        label=f"{class_name} (AUC = {roc_auc:.4f})"
    )

    print(f"{class_name} ROC-AUC: {roc_auc:.4f}")


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("One-vs-Rest ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/01_roc_auc_curves.png",
    dpi=300
)

plt.close()

macro_roc_auc = roc_auc_score(
    y_test_binary,
    y_proba,
    average="macro"
)


# ==========================================
# 7. PRECISION-RECALL CURVES
# ==========================================

print("\nCalculating PR-AUC and Average Precision...")

pr_results = {}
ap_results = {}

plt.figure(figsize=(9, 7))

for i, class_name in enumerate(CLASS_NAMES):

    precision, recall, _ = precision_recall_curve(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    # Trapezoidal area under the PR curve.

    pr_auc = auc(recall, precision)

    # Average Precision is another commonly
    # reported precision-recall summary.

    average_precision = average_precision_score(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    pr_results[class_name] = float(pr_auc)

    ap_results[class_name] = float(average_precision)

    plt.plot(
        recall,
        precision,
        label=(
            f"{class_name} "
            f"(PR-AUC = {pr_auc:.4f})"
        )
    )

    print(f"{class_name} PR-AUC: {pr_auc:.4f}")

    print(
        f"{class_name} Average Precision: "
        f"{average_precision:.4f}"
    )


plt.title("One-vs-Rest Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/02_precision_recall_curves.png",
    dpi=300
)

plt.close()

macro_pr_auc = np.mean(
    list(pr_results.values())
)

macro_average_precision = np.mean(
    list(ap_results.values())
)


# ==========================================
# 8. CREATE RESULTS TABLE
# ==========================================

results = []

for class_name in CLASS_NAMES:

    results.append({
        "Class": class_name,
        "Specificity": specificity_results[class_name],
        "ROC_AUC": roc_results[class_name],
        "PR_AUC": pr_results[class_name],
        "Average_Precision": ap_results[class_name]
    })


results.append({
    "Class": "Macro Average",
    "Specificity": macro_specificity,
    "ROC_AUC": macro_roc_auc,
    "PR_AUC": macro_pr_auc,
    "Average_Precision": macro_average_precision
})

results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{OUTPUT_DIR}/advanced_metrics.csv",
    index=False
)


# ==========================================
# 9. SPECIFICITY CHART
# ==========================================

plt.figure(figsize=(9, 6))

bars = plt.bar(
    CLASS_NAMES,
    [specificity_results[c] for c in CLASS_NAMES]
)

plt.ylim(0, 1.05)

plt.title("Class-wise Specificity")
plt.xlabel("Risk Class")
plt.ylabel("Specificity")

for bar in bars:

    value = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/03_specificity.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. COMBINED METRICS CHART
# ==========================================

plot_df = results_df[
    results_df["Class"] != "Macro Average"
].set_index("Class")

plot_df[
    ["Specificity", "ROC_AUC", "PR_AUC"]
].plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1.05)
)

plt.title("Specificity, ROC-AUC and PR-AUC")
plt.xlabel("Risk Class")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/04_combined_metrics.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. SAVE JSON SUMMARY
# ==========================================

summary = {
    "test_records": int(len(X_test)),
    "specificity": specificity_results,
    "macro_specificity": float(macro_specificity),
    "roc_auc": roc_results,
    "macro_roc_auc": float(macro_roc_auc),
    "pr_auc": pr_results,
    "macro_pr_auc": float(macro_pr_auc),
    "average_precision": ap_results,
    "macro_average_precision": float(macro_average_precision)
}

with open(
    f"{OUTPUT_DIR}/advanced_metrics_summary.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n========================================")
print("ADVANCED MODEL EVALUATION COMPLETED")
print("========================================")

print("\nFinal Results:")

print(results_df.to_string(index=False))

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)

print("\nAll evaluation results saved successfully!")
