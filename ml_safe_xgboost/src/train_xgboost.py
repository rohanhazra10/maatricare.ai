
import os
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import optuna
import pandas as pd

BASE_DIR = str(Path(__file__).resolve().parent.parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import label_binarize

from src.data_split import (
    DATA_PATH,
    LABEL_NAMES,
    RANDOM_STATE,
    load_and_split_data,
)
from src.features import ClinicalFeatureEngineer
from src.clinical_safety import (
    apply_clinical_safety_batch,
    apply_temperature_scaling,
    compute_ece,
    compute_ood_bounds,
    fit_temperature_scaler,
    save_safety_config,
    tune_safety_thresholds,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# =========================================
# 1. CONFIGURATION
# =========================================

MODEL_PATH = "models/optimized_xgboost_pipeline.joblib"
SAFETY_CONFIG_PATH = "models/clinical_safety_config.json"
REPORT_DIR = "reports"

N_OPTUNA_TRIALS = 50
TARGET_VAL_HIGH_RECALL = 0.98

os.makedirs("models", exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def build_sample_weights(y_series, high_weight: float, mid_weight: float) -> np.ndarray:
    """Create per-sample weights emphasizing High and Mid maternal risk classes."""
    weight_map = {0: float(high_weight), 1: 1.0, 2: float(mid_weight)}
    return np.asarray([weight_map[int(label)] for label in y_series], dtype=float)


def compute_split_metrics(y_true, y_pred) -> dict:
    """Compute classification metrics including clinical safety error counts."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    high_to_low = int(cm[0, 1])
    high_to_mid = int(cm[0, 2])
    mid_to_low = int(cm[2, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "high_risk_recall": float(
            recall_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)
        ),
        "high_risk_precision": float(
            precision_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)
        ),
        "high_to_low_misses": high_to_low,
        "high_to_mid_misses": high_to_mid,
        "mid_to_low_misses": mid_to_low,
    }


def compute_multiclass_brier(y_true, probs) -> float:
    """Compute macro one-vs-rest Brier score."""
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return float(
        np.mean([brier_score_loss(y_bin[:, i], probs[:, i]) for i in range(3)])
    )


def build_pipeline(xgb_params: dict) -> Pipeline:
    """Create the clinical feature engineering + XGBoost pipeline."""
    return Pipeline([
        ("features", ClinicalFeatureEngineer()),
        (
            "xgb",
            XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=4,
                tree_method="hist",
                **xgb_params,
            ),
        ),
    ])


# =========================================
# 2. LOAD AND SPLIT DATASET (70 / 10 / 20)
# =========================================

print("Loading cleaned dataset and creating 70/10/20 grouped stratified split...")

splits = load_and_split_data(DATA_PATH, random_state=RANDOM_STATE)

X = splits["X"]
y = splits["y"]
X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]
groups_train = splits["groups_train"]

total_rows = len(X)
print(f"Total records:      {total_rows}")
print(f"Training records:   {len(X_train)} ({len(X_train) / total_rows:.2%})")
print(f"Validation records: {len(X_val)} ({len(X_val) / total_rows:.2%})")
print(f"Testing records:    {len(X_test)} ({len(X_test) / total_rows:.2%})")

# =========================================
# 3. OPTUNA BAYESIAN HYPERPARAMETER SEARCH (ON 70% TRAIN)
# =========================================

inner_cv = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=RANDOM_STATE,
)
cv_splits = list(inner_cv.split(X_train, y_train, groups_train))

trial_records = []


def objective(trial: optuna.Trial) -> float:
    xgb_params = {
        "n_estimators": trial.suggest_int("n_estimators", 250, 900, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
        "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
    }
    high_weight = trial.suggest_float("high_weight", 1.0, 2.5, step=0.25)
    mid_weight = trial.suggest_float("mid_weight", 1.0, 1.75, step=0.25)

    fold_f1 = []
    fold_high_rec = []
    for tr_i, va_i in cv_splits:
        X_tr, X_va = X_train.iloc[tr_i], X_train.iloc[va_i]
        y_tr, y_va = y_train.iloc[tr_i], y_train.iloc[va_i]
        sw = build_sample_weights(y_tr, high_weight, mid_weight)

        pipe = build_pipeline(xgb_params)
        pipe.fit(X_tr, y_tr, xgb__sample_weight=sw)
        preds = pipe.predict(X_va)

        fold_f1.append(f1_score(y_va, preds, average="macro", zero_division=0))
        fold_high_rec.append(
            recall_score(y_va, preds, labels=[0], average="macro", zero_division=0)
        )

    mean_f1 = float(np.mean(fold_f1))
    mean_high_rec = float(np.mean(fold_high_rec))
    composite = 0.75 * mean_f1 + 0.25 * mean_high_rec

    trial_records.append(
        {
            "trial_number": trial.number,
            "cv_macro_f1": mean_f1,
            "cv_high_recall": mean_high_rec,
            "cv_composite_score": composite,
            "high_weight": high_weight,
            "mid_weight": mid_weight,
            **xgb_params,
        }
    )
    return composite


print(
    f"\nRunning Optuna hyperparameter search ({N_OPTUNA_TRIALS} trials, 4-fold grouped CV on 70% train)..."
)
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
)
study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)

trials_df = pd.DataFrame(trial_records).sort_values(
    by="cv_composite_score",
    ascending=False,
)

# =========================================
# 4. VALIDATION-SET MODEL SELECTION (10% VAL)
# =========================================

print("\nEvaluating top 5 Optuna candidates on 10% validation split...")

top_candidates = trials_df.head(5)

best_model = None
best_params = None
best_weights = None
best_cv_f1 = -1.0
best_val_composite = -1.0

for _, row in top_candidates.iterrows():
    xgb_params = {
        "n_estimators": int(row["n_estimators"]),
        "max_depth": int(row["max_depth"]),
        "learning_rate": float(row["learning_rate"]),
        "subsample": float(row["subsample"]),
        "colsample_bytree": float(row["colsample_bytree"]),
        "min_child_weight": int(row["min_child_weight"]),
        "gamma": float(row["gamma"]),
        "reg_alpha": float(row["reg_alpha"]),
        "reg_lambda": float(row["reg_lambda"]),
    }
    hw = float(row["high_weight"])
    mw = float(row["mid_weight"])

    candidate = build_pipeline(xgb_params)
    sw_train = build_sample_weights(y_train, hw, mw)
    candidate.fit(X_train, y_train, xgb__sample_weight=sw_train)

    val_preds = candidate.predict(X_val)
    val_m = compute_split_metrics(y_val, val_preds)
    val_score = 0.70 * val_m["macro_f1"] + 0.30 * val_m["high_risk_recall"]

    if val_score > best_val_composite:
        best_val_composite = val_score
        best_model = candidate
        best_params = xgb_params
        best_weights = {"high_weight": hw, "mid_weight": mw}
        best_cv_f1 = float(row["cv_macro_f1"])

# =========================================
# 5. CALIBRATION & CLINICAL SAFETY TUNING (ON 10% VAL)
# =========================================

print("\nFitting probability calibration and safety thresholds on 10% validation split...")

val_raw_probs = best_model.predict_proba(X_val)
val_raw_preds = np.argmax(val_raw_probs, axis=1)
val_raw_metrics = compute_split_metrics(y_val, val_raw_preds)

temperature = fit_temperature_scaler(val_raw_probs, y_val.to_numpy())
val_cal_probs = apply_temperature_scaling(val_raw_probs, temperature)

thresh_result = tune_safety_thresholds(
    val_cal_probs,
    y_val.to_numpy(),
    target_high_recall=TARGET_VAL_HIGH_RECALL,
)
ood_bounds = compute_ood_bounds(X_train, lower_q=0.005, upper_q=0.995)

safety_config = {
    "temperature": temperature,
    "tau_high": thresh_result["tau_high"],
    "tau_non_low": thresh_result["tau_non_low"],
    "target_val_high_recall": TARGET_VAL_HIGH_RECALL,
    "uncertainty_entropy_cutoff": 0.55,
    "uncertainty_margin_cutoff": 0.25,
    "ood_bounds": ood_bounds,
    "sample_weights": best_weights,
}

val_safe_out = apply_clinical_safety_batch(X_val, val_raw_probs, safety_config)
val_safe_metrics = compute_split_metrics(y_val, val_safe_out["predictions"])

# =========================================
# 6. FINAL EVALUATION ON HELD-OUT TEST (20%)
# =========================================

test_raw_probs = best_model.predict_proba(X_test)
test_raw_preds = np.argmax(test_raw_probs, axis=1)
test_raw_metrics = compute_split_metrics(y_test, test_raw_preds)

test_safe_out = apply_clinical_safety_batch(X_test, test_raw_probs, safety_config)
test_safe_preds = test_safe_out["predictions"]
test_cal_probs = test_safe_out["calibrated_probabilities"]
test_safe_metrics = compute_split_metrics(y_test, test_safe_preds)

ece_raw = compute_ece(y_test.to_numpy(), test_raw_probs)
ece_cal = compute_ece(y_test.to_numpy(), test_cal_probs)

metrics = {
    "model": "MAATRICARE Safe-XGBoost (Clinical Features + Optuna + Calibrated + Red-Flag Guardrails)",
    "dataset": DATA_PATH,
    "split_protocol": "70% Train / 10% Validation / 20% Test (StratifiedGroupKFold)",
    "total_rows": int(total_rows),
    "training_rows": int(len(X_train)),
    "validation_rows": int(len(X_val)),
    "testing_rows": int(len(X_test)),
    "best_cv_macro_f1": best_cv_f1,
    "validation_metrics_ml_raw": val_raw_metrics,
    "validation_metrics": val_safe_metrics,
    "test_metrics_ml_raw": test_raw_metrics,
    # Primary top-level metrics reflect the deployed clinically safe pipeline
    "accuracy": test_safe_metrics["accuracy"],
    "macro_precision": test_safe_metrics["macro_precision"],
    "macro_recall": test_safe_metrics["macro_recall"],
    "macro_f1": test_safe_metrics["macro_f1"],
    "weighted_f1": test_safe_metrics["weighted_f1"],
    "high_risk_recall": test_safe_metrics["high_risk_recall"],
    "high_risk_precision": test_safe_metrics["high_risk_precision"],
    "high_to_low_misses": test_safe_metrics["high_to_low_misses"],
    "high_to_mid_misses": test_safe_metrics["high_to_mid_misses"],
    "mid_to_low_misses": test_safe_metrics["mid_to_low_misses"],
    "calibration_comparison": {
        "temperature": temperature,
        "raw_nll": float(log_loss(y_test, test_raw_probs, labels=[0, 1, 2])),
        "calibrated_nll": float(log_loss(y_test, test_cal_probs, labels=[0, 1, 2])),
        "raw_brier": compute_multiclass_brier(y_test, test_raw_probs),
        "calibrated_brier": compute_multiclass_brier(y_test, test_cal_probs),
        "raw_ece": ece_raw,
        "calibrated_ece": ece_cal,
    },
    "clinical_safety_summary": {
        "tau_high": safety_config["tau_high"],
        "tau_non_low": safety_config["tau_non_low"],
        "test_red_flag_overrides": int(test_safe_out["override_count"]),
        "test_ood_flagged": int(test_safe_out["ood_count"]),
        "test_clinician_review_flagged": int(test_safe_out["review_count"]),
    },
    "best_parameters": {**best_params, **best_weights},
}

# =========================================
# 7. SAVE MODEL, SAFETY CONFIG & REPORTS
# =========================================

joblib.dump(best_model, MODEL_PATH)
save_safety_config(safety_config, SAFETY_CONFIG_PATH)

print("\nTrained model saved:", MODEL_PATH)
print("Clinical safety config saved:", SAFETY_CONFIG_PATH)

split_summary = {
    "split_protocol": "70/10/20 Grouped Stratified",
    "random_state": RANDOM_STATE,
    "total_rows": int(total_rows),
    "train": {
        "rows": int(len(X_train)),
        "proportion": round(len(X_train) / total_rows, 4),
        "class_counts": y_train.map({0: "High", 1: "Low", 2: "Mid"}).value_counts().to_dict(),
    },
    "validation": {
        "rows": int(len(X_val)),
        "proportion": round(len(X_val) / total_rows, 4),
        "class_counts": y_val.map({0: "High", 1: "Low", 2: "Mid"}).value_counts().to_dict(),
    },
    "test": {
        "rows": int(len(X_test)),
        "proportion": round(len(X_test) / total_rows, 4),
        "class_counts": y_test.map({0: "High", 1: "Low", 2: "Mid"}).value_counts().to_dict(),
    },
}

with open(os.path.join(REPORT_DIR, "split_summary.json"), "w") as f:
    json.dump(split_summary, f, indent=4)

with open(os.path.join(REPORT_DIR, "xgboost_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

with open(os.path.join(REPORT_DIR, "xgboost_best_parameters.json"), "w") as f:
    json.dump({**best_params, **best_weights}, f, indent=4)

val_report = classification_report(
    y_val,
    val_safe_out["predictions"],
    labels=[0, 1, 2],
    target_names=LABEL_NAMES,
    output_dict=True,
    zero_division=0,
)
pd.DataFrame(val_report).transpose().to_csv(
    os.path.join(REPORT_DIR, "xgboost_validation_report.csv")
)

val_matrix = confusion_matrix(y_val, val_safe_out["predictions"], labels=[0, 1, 2])
pd.DataFrame(val_matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
    os.path.join(REPORT_DIR, "xgboost_validation_confusion_matrix.csv")
)

report = classification_report(
    y_test,
    test_safe_preds,
    labels=[0, 1, 2],
    target_names=LABEL_NAMES,
    output_dict=True,
    zero_division=0,
)
pd.DataFrame(report).transpose().to_csv(
    os.path.join(REPORT_DIR, "xgboost_classification_report.csv")
)

matrix = confusion_matrix(y_test, test_safe_preds, labels=[0, 1, 2])
pd.DataFrame(matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
    os.path.join(REPORT_DIR, "xgboost_confusion_matrix.csv")
)

trials_df.to_csv(
    os.path.join(REPORT_DIR, "xgboost_search_results.csv"),
    index=False,
)

# =========================================
# 8. DISPLAY FINAL RESULTS
# =========================================

print("\n========== MAATRICARE SAFE-XGBOOST RESULTS (70/10/20 SPLIT) ==========")
print(json.dumps(metrics, indent=4))

print("\nTest Classification Report (Raw ML argmax):")
print(
    classification_report(
        y_test,
        test_raw_preds,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        zero_division=0,
    )
)

print("\nTest Classification Report (Clinically Safe Pipeline):")
print(
    classification_report(
        y_test,
        test_safe_preds,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        zero_division=0,
    )
)

print("\nTest Confusion Matrix - Clinically Safe [High, Low, Mid]:")
print(matrix)

print("\nAll files saved successfully.")


