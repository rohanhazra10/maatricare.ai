
import os
import sys
from pathlib import Path
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = str(Path(__file__).resolve().parent.parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from data_split import (
        DATA_PATH,
        FEATURES,
        LABEL_NAMES as CLASS_NAMES,
        RANDOM_STATE,
        load_and_split_data,
    )
except ImportError:
    from src.data_split import (
        DATA_PATH,
        FEATURES,
        LABEL_NAMES as CLASS_NAMES,
        RANDOM_STATE,
        load_and_split_data,
    )


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/optimized_xgboost_pipeline.joblib"

OUTPUT_DIR = "reports/explainability"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

print("\nLoading dataset and recreating 70/10/20 grouped test split...")

splits = load_and_split_data(DATA_PATH, random_state=RANDOM_STATE)

print("Loading trained XGBoost pipeline...")

pipeline = joblib.load(MODEL_PATH)

X_test = splits["X_test"].copy()

print("Test records:", len(X_test))


# ==========================================
# 4. EXTRACT XGBOOST MODEL
# ==========================================

print("\nExtracting XGBoost estimator...")

xgb_model = pipeline.named_steps["xgb"]

preprocessor = pipeline[:-1]

# Apply the same feature engineering / preprocessing used by the saved pipeline.
X_test_transformed = preprocessor.transform(X_test)

if hasattr(preprocessor, "get_feature_names_out"):
    FEATURES = list(preprocessor.get_feature_names_out())

X_test_imputed = pd.DataFrame(
    X_test_transformed,
    columns=FEATURES,
    index=X_test.index
)


# ==========================================
# 5. LIMIT EXPLANATION SAMPLE
# ==========================================

# SHAP can be computationally expensive.
# Explain up to 500 test records.

X_explain = X_test_imputed.sample(
    n=min(500, len(X_test_imputed)),
    random_state=RANDOM_STATE
)

print("Records selected for SHAP:", len(X_explain))


# ==========================================
# 6. CALCULATE SHAP VALUES
# ==========================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(xgb_model)

shap_values = explainer.shap_values(X_explain)

print("SHAP calculation completed.")


# ==========================================
# 7. HANDLE MULTICLASS SHAP OUTPUT
# ==========================================

# XGBoost multiclass SHAP normally returns
# one explanation per class.
#
# Handle both newer SHAP Explanation objects
# and older list-based output.

if isinstance(shap_values, list):

    class_shap_values = shap_values

elif isinstance(shap_values, np.ndarray):

    if shap_values.ndim == 3:

        # Expected shape:
        # samples x features x classes

        class_shap_values = [
            shap_values[:, :, i]
            for i in range(shap_values.shape[2])
        ]

    else:

        raise ValueError(
            f"Unexpected SHAP array shape: {shap_values.shape}"
        )

else:

    raise ValueError(
        "Unsupported SHAP output format."
    )


if len(class_shap_values) != len(CLASS_NAMES):
    raise ValueError(
        "Expected three SHAP class outputs."
    )


# ==========================================
# 8. MULTICLASS SUMMARY PLOTS
# ==========================================

print("\nGenerating class-wise SHAP plots...")

for i, class_name in enumerate(CLASS_NAMES):

    plt.figure(figsize=(10, 6))

    shap.summary_plot(
        class_shap_values[i],
        X_explain,
        feature_names=FEATURES,
        show=False
    )

    plt.title(
        f"SHAP Summary - {class_name} Risk"
    )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/shap_summary_{class_name.lower()}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 9. GLOBAL FEATURE IMPORTANCE
# ==========================================

print("\nCalculating global feature importance...")

# Mean absolute SHAP values across
# all records and all three classes.

all_shap = np.stack(
    class_shap_values,
    axis=0
)

global_importance = np.mean(
    np.abs(all_shap),
    axis=(0, 1)
)

importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Mean_Absolute_SHAP": global_importance
}).sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    f"{OUTPUT_DIR}/shap_feature_importance.csv",
    index=False
)


# ==========================================
# 10. GLOBAL FEATURE IMPORTANCE PNG
# ==========================================

plt.figure(figsize=(10, 6))

importance_plot = importance_df.sort_values(
    "Mean_Absolute_SHAP",
    ascending=True
)

plt.barh(
    importance_plot["Feature"],
    importance_plot["Mean_Absolute_SHAP"]
)

plt.xlabel("Mean Absolute SHAP Value")

plt.ylabel("Maternal Health Feature")

plt.title("Global SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/shap_global_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 11. SHAP BAR PLOT FOR EACH CLASS
# ==========================================

for i, class_name in enumerate(CLASS_NAMES):

    class_importance = np.mean(
        np.abs(class_shap_values[i]),
        axis=0
    )

    class_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": class_importance
    }).sort_values(
        "Importance",
        ascending=True
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        class_df["Feature"],
        class_df["Importance"]
    )

    plt.xlabel("Mean Absolute SHAP Value")

    plt.title(
        f"Feature Importance - {class_name} Risk"
    )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/shap_importance_{class_name.lower()}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 12. SHAP IMPACT / BEESWARM PLOT
# ==========================================

print("\nGenerating SHAP impact plot...")

# Combine absolute SHAP values across classes
# to show overall feature impact.

mean_shap = np.mean(
    np.abs(all_shap),
    axis=0
)

mean_shap_df = pd.DataFrame(
    mean_shap,
    columns=FEATURES,
    index=X_explain.index
)

# Use the class with the largest average
# absolute SHAP impact for the beeswarm.

strongest_class = int(
    np.argmax(
        np.mean(
            np.abs(all_shap),
            axis=(1, 2)
        )
    )
)

plt.figure(figsize=(10, 7))

shap.summary_plot(
    class_shap_values[strongest_class],
    X_explain,
    feature_names=FEATURES,
    show=False
)

plt.title(
    f"SHAP Feature Impact - {CLASS_NAMES[strongest_class]} Risk"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/shap_feature_impact.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 13. SAVE SHAP VALUES
# ==========================================

print("\nSaving SHAP values...")

for i, class_name in enumerate(CLASS_NAMES):

    shap_df = pd.DataFrame(
        class_shap_values[i],
        columns=FEATURES,
        index=X_explain.index
    )

    shap_df.to_csv(
        f"{OUTPUT_DIR}/shap_values_{class_name.lower()}.csv"
    )


# ==========================================
# 14. SAVE SUMMARY
# ==========================================

summary = {
    "model": "Optimized XGBoost",
    "explained_records": int(len(X_explain)),
    "features": FEATURES,
    "classes": CLASS_NAMES,
    "global_feature_importance": importance_df.to_dict(
        orient="records"
    )
}

import json

with open(
    f"{OUTPUT_DIR}/shap_summary.json",
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==========================================
# 15. COMPLETION
# ==========================================

print("\n====================================")
print("SHAP EXPLAINABILITY COMPLETED")
print("====================================")

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(filename)

print("\nAll SHAP results saved successfully!")
