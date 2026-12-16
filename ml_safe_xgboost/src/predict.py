
import math
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.clinical_safety import apply_clinical_safety_single, load_safety_config


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = BASE_DIR / "models" / "optimized_xgboost_pipeline.joblib"
SAFETY_CONFIG_PATH = BASE_DIR / "models" / "clinical_safety_config.json"

FEATURES = [
    "Age",
    "SBP",
    "DBP",
    "Temp_F",
    "HR",
    "BMI"
]

CLASS_NAMES = {
    0: "High",
    1: "Low",
    2: "Mid"
}

CLASS_TO_ID = {v: k for k, v in CLASS_NAMES.items()}


# ==========================================
# 2. LOAD TRAINED MODEL & SAFETY CONFIG
# ==========================================

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


def load_safety():
    if SAFETY_CONFIG_PATH.exists():
        return load_safety_config(str(SAFETY_CONFIG_PATH))
    return None


model = load_model()
safety_config = load_safety()
_SHAP_EXPLAINER = None


def _get_shap_explainer():
    global _SHAP_EXPLAINER
    if _SHAP_EXPLAINER is None and hasattr(model, "named_steps") and "xgb" in model.named_steps:
        _SHAP_EXPLAINER = shap.TreeExplainer(model.named_steps["xgb"])
    return _SHAP_EXPLAINER


def _explain_patient(input_data: pd.DataFrame, class_id: int, top_k: int = 3) -> list:
    """Compute top local SHAP feature contributions for the assigned risk class."""
    explainer = _get_shap_explainer()
    if explainer is None:
        return []

    preprocessor = model[:-1]
    transformed = preprocessor.transform(input_data)
    feature_names = (
        list(preprocessor.get_feature_names_out())
        if hasattr(preprocessor, "get_feature_names_out")
        else FEATURES
    )
    transformed_df = pd.DataFrame(transformed, columns=feature_names)
    shap_vals = explainer.shap_values(transformed_df)

    if isinstance(shap_vals, list):
        class_shap = np.asarray(shap_vals[class_id])[0]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        class_shap = shap_vals[0, :, class_id]
    else:
        return []

    ranked_indices = np.argsort(np.abs(class_shap))[::-1][:top_k]
    drivers = []
    for idx in ranked_indices:
        val = float(transformed_df.iloc[0, idx])
        drivers.append({
            "feature": feature_names[idx],
            "value": None if pd.isna(val) else round(val, 3),
            "shap_impact": round(float(class_shap[idx]), 4),
        })
    return drivers


# ==========================================
# 3. INPUT VALIDATION
# ==========================================

def validate_input(age, sbp, dbp, temp_f, hr, bmi):

    values = {
        "Age": age,
        "SBP": sbp,
        "DBP": dbp,
        "Temp_F": temp_f,
        "HR": hr,
        "BMI": bmi
    }

    for name, value in values.items():

        if isinstance(value, bool):
            raise ValueError(f"{name} must be numeric.")

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric.")

        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite.")

        if number <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    # Basic data-entry safeguards, not clinical reference ranges.
    if not 10 <= float(age) <= 60:
        raise ValueError("Age must be between 10 and 60.")

    if not 40 <= float(sbp) <= 300:
        raise ValueError("SBP is outside the accepted input range.")

    if not 20 <= float(dbp) <= 200:
        raise ValueError("DBP is outside the accepted input range.")

    if not 80 <= float(temp_f) <= 110:
        raise ValueError("Temperature is outside the accepted input range.")

    if not 25 <= float(hr) <= 250:
        raise ValueError("Heart rate is outside the accepted input range.")

    if not 10 <= float(bmi) <= 80:
        raise ValueError("BMI is outside the accepted input range.")

    if float(sbp) <= float(dbp):
        raise ValueError("SBP must be greater than DBP.")

    return values


# ==========================================
# 4. MATERNAL RISK PREDICTION
# ==========================================

def predict_maternal_risk(
    age,
    sbp,
    dbp,
    temp_f,
    hr,
    bmi
):

    values = validate_input(
        age,
        sbp,
        dbp,
        temp_f,
        hr,
        bmi
    )

    patient_dict = {
        "Age": float(values["Age"]),
        "SBP": float(values["SBP"]),
        "DBP": float(values["DBP"]),
        "Temp_F": float(values["Temp_F"]),
        "HR": float(values["HR"]),
        "BMI": float(values["BMI"]),
    }

    input_data = pd.DataFrame([patient_dict], columns=FEATURES)

    raw_probabilities = model.predict_proba(input_data)[0]
    model_classes = list(model.classes_)
    aligned_probs = np.zeros(3, dtype=float)
    for class_id in range(3):
        aligned_probs[class_id] = raw_probabilities[model_classes.index(class_id)]

    if safety_config is not None:
        safe_result = apply_clinical_safety_single(
            patient_dict,
            aligned_probs,
            safety_config,
        )
        assigned_class_id = CLASS_TO_ID[safe_result["risk_category"]]
        top_drivers = _explain_patient(input_data, assigned_class_id, top_k=3)
        result = {
            **safe_result,
            "top_shap_drivers": top_drivers,
            "model": "MAATRICARE Safe-XGBoost",
            "clinical_status": (
                "Research prototype - not clinically validated. "
                "Not intended for standalone diagnosis or treatment decisions."
            ),
        }
        return result

    prediction = int(np.argmax(aligned_probs))
    probability_results = {
        CLASS_NAMES[i]: round(float(aligned_probs[i]) * 100, 2) for i in range(3)
    }

    return {
        "risk_category": CLASS_NAMES[prediction],
        "probabilities": probability_results,
        "top_shap_drivers": _explain_patient(input_data, prediction, top_k=3),
        "model": "Optimized XGBoost",
        "clinical_status": (
            "Research prototype - not clinically validated. "
            "Not intended for diagnosis or treatment decisions."
        ),
    }


# ==========================================
# 5. COMMAND LINE TEST
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("MAATRICARE.AI RISK PREDICTION")
    print("================================")

    try:

        age = float(input("Enter Age: "))
        sbp = float(input("Enter Systolic BP (SBP): "))
        dbp = float(input("Enter Diastolic BP (DBP): "))
        temp_f = float(input("Enter Temperature (F): "))
        hr = float(input("Enter Heart Rate (HR): "))
        bmi = float(input("Enter BMI: "))

        result = predict_maternal_risk(
            age,
            sbp,
            dbp,
            temp_f,
            hr,
            bmi
        )

        print("\n========== PREDICTION RESULT ==========")

        print("Predicted Risk:", result["risk_category"])
        if "triage_action" in result:
            print("Triage Action:", result["triage_action"])

        print("\nRisk Probabilities:")

        for risk, probability in result["probabilities"].items():

            print(f"{risk}: {probability}%")

        if result.get("red_flags"):
            print("\nClinical Red Flags:", ", ".join(result["red_flags"]))
        if result.get("ood_detected"):
            print("OOD Warning:", ", ".join(result["ood_features"]))

        print("\n", result["clinical_status"])

        print("\n=======================================")

    except ValueError as error:

        print("\nInput Error:", error)

    except Exception as error:

        print("\nPrediction Error:", error)
