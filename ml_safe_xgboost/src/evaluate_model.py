import os
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = str(Path(__file__).resolve().parent.parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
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
# 1. PROJECT CONFIGURATION
# ==========================================

MODEL_PATH = "models/optimized_xgboost_pipeline.joblib"
SAFETY_CONFIG_PATH = "models/clinical_safety_config.json"

OUTPUT_DIR = "reports/evaluation_png"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

print("\nLoading dataset and recreating 70/10/20 grouped test split...")

splits = load_and_split_data(DATA_PATH, random_state=RANDOM_STATE)

print("Loading trained XGBoost model...")

model = joblib.load(MODEL_PATH)

X_test = splits["X_test"]
y_test = splits["y_test"]

print("Test records:", len(X_test))


# ==========================================
# 4. MODEL PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

raw_proba = model.predict_proba(X_test)
if os.path.exists(SAFETY_CONFIG_PATH):
    safety_config = load_safety_config(SAFETY_CONFIG_PATH)
    safe_out = apply_clinical_safety_batch(X_test, raw_proba, safety_config)
    y_pred = safe_out["predictions"]
    y_proba = safe_out["calibrated_probabilities"]
else:
    y_pred = model.predict(X_test)
    y_proba = raw_proba


# ==========================================
# 5. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro"
)

recall = recall_score(
    y_test, y_pred, average="macro"
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted"
)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:       {accuracy:.4f}")
print(f"Macro Precision:{precision:.4f}")
print(f"Macro Recall:   {recall:.4f}")
print(f"Macro F1:       {macro_f1:.4f}")
print(f"Weighted F1:    {weighted_f1:.4f}")


# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2]
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/01_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. NORMALIZED CONFUSION MATRIX
# ==========================================

cm_normalized = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    normalize="true"
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2%",
    cmap="Greens",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("Normalized Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/02_normalized_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. CLASSIFICATION REPORT HEATMAP
# ==========================================

report_df = pd.DataFrame(report).T

class_report = report_df.loc[
    CLASS_NAMES,
    ["precision", "recall", "f1-score"]
]

plt.figure(figsize=(9, 5))

sns.heatmap(
    class_report,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

plt.title("Classification Report")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/03_classification_report.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. PRECISION, RECALL AND F1 CHART
# ==========================================

metrics_df = class_report.copy()

metrics_df.plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1.05)
)

plt.title("Class-wise Performance Metrics")
plt.xlabel("Risk Class")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/04_classwise_metrics.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. ROC CURVES
# ==========================================

y_test_binary = label_binarize(
    y_test,
    classes=[0, 1, 2]
)

plt.figure(figsize=(9, 7))

for i, class_name in enumerate(CLASS_NAMES):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{class_name} (AUC = {roc_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("Multiclass ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/05_roc_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. PRECISION-RECALL CURVES
# ==========================================

plt.figure(figsize=(9, 7))

for i, class_name in enumerate(CLASS_NAMES):

    p, r, _ = precision_recall_curve(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    ap = average_precision_score(
        y_test_binary[:, i],
        y_proba[:, i]
    )

    plt.plot(
        r,
        p,
        label=f"{class_name} (AP = {ap:.3f})"
    )

plt.title("Multiclass Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/06_precision_recall_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

try:

    xgb_model = model.named_steps["xgb"]

    importance = xgb_model.feature_importances_
    preprocessor = model[:-1]
    feature_names = (
        list(preprocessor.get_feature_names_out())
        if hasattr(preprocessor, "get_feature_names_out")
        else list(X_test.columns)
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.title("XGBoost Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/07_feature_importance.png",
        dpi=300
    )

    plt.close()

except Exception as e:

    print("Feature importance chart skipped:", e)


# ==========================================
# 13. ACTUAL VS PREDICTED DISTRIBUTION
# ==========================================

actual_counts = pd.Series(
    y_test
).map({
    0: "High",
    1: "Low",
    2: "Mid"
}).value_counts().reindex(CLASS_NAMES, fill_value=0)

predicted_counts = pd.Series(
    y_pred
).map({
    0: "High",
    1: "Low",
    2: "Mid"
}).value_counts().reindex(CLASS_NAMES, fill_value=0)

distribution_df = pd.DataFrame({
    "Actual": actual_counts,
    "Predicted": predicted_counts
})

distribution_df.plot(
    kind="bar",
    figsize=(9, 6)
)

plt.title("Actual vs Predicted Class Distribution")
plt.xlabel("Risk Class")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/08_class_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. OVERALL PERFORMANCE CHART
# ==========================================

overall_metrics = {
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": macro_f1,
    "Weighted F1": weighted_f1
}

plt.figure(figsize=(10, 6))

bars = plt.bar(
    overall_metrics.keys(),
    overall_metrics.values()
)

plt.ylim(0, 1.1)

plt.title("Overall XGBoost Model Performance")
plt.ylabel("Score")
plt.xticks(rotation=15)

for bar, value in zip(
    bars,
    overall_metrics.values()
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/09_overall_performance.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. SAVE EVALUATION SUMMARY
# ==========================================

summary = {
    "test_records": int(len(X_test)),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "classification_report": report,
    "confusion_matrix": cm.tolist()
}

with open(
    f"{OUTPUT_DIR}/evaluation_summary.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==========================================
# 16. FINISH
# ==========================================

print("\n====================================")
print("MODEL EVALUATION COMPLETED")
print("====================================")

print("\nAll PNG charts saved inside:")

print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):

    print(filename)

print("\nEvaluation completed successfully!")