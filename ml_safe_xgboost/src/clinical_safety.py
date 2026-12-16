import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss, recall_score

try:
    from features import BASE_FEATURES
except ImportError:
    from src.features import BASE_FEATURES

CLASS_NAMES = ["High", "Low", "Mid"]
CLASS_TO_ID = {"High": 0, "Low": 1, "Mid": 2}


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to predicted class probabilities."""
    probs_arr = np.asarray(probs, dtype=float)
    clipped = np.clip(probs_arr, 1e-12, 1.0)
    logits = np.log(clipped) / max(float(temperature), 1e-3)
    return softmax(logits, axis=-1)


def fit_temperature_scaler(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation probabilities to minimize NLL."""
    y_arr = np.asarray(y_val, dtype=int)

    def nll_objective(temp: float) -> float:
        scaled = apply_temperature_scaling(val_probs, temp)
        return float(log_loss(y_arr, scaled, labels=[0, 1, 2]))

    res = minimize_scalar(nll_objective, bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    """Compute top-label and per-class one-vs-rest Expected Calibration Error (ECE)."""
    y_arr = np.asarray(y_true, dtype=int)
    probs_arr = np.asarray(probs, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _binary_ece(targets: np.ndarray, confs: np.ndarray) -> float:
        ece = 0.0
        n = len(targets)
        if n == 0:
            return 0.0
        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
            if np.any(mask):
                acc = float(np.mean(targets[mask]))
                conf = float(np.mean(confs[mask]))
                ece += (np.sum(mask) / n) * abs(acc - conf)
        return float(ece)

    pred_classes = np.argmax(probs_arr, axis=1)
    top_confs = np.max(probs_arr, axis=1)
    top_correct = (pred_classes == y_arr).astype(float)
    top_label_ece = _binary_ece(top_correct, top_confs)

    class_ece = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        class_ece[class_name] = _binary_ece(
            (y_arr == class_id).astype(float),
            probs_arr[:, class_id],
        )

    return {
        "top_label_ece": float(top_label_ece),
        "macro_class_ece": float(np.mean(list(class_ece.values()))),
        "class_ece": class_ece,
    }


def predict_with_thresholds(
    probs: np.ndarray,
    tau_high: float,
    tau_non_low: float,
) -> np.ndarray:
    """Apply asymmetric clinical decision thresholds to calibrated probabilities."""
    probs_arr = np.asarray(probs, dtype=float)
    p_high = probs_arr[:, 0]
    p_mid = probs_arr[:, 2]

    preds = np.ones(len(probs_arr), dtype=int)  # Default Low (1)
    non_low_mask = (p_high + p_mid) >= tau_non_low
    preds[non_low_mask] = 2  # Escalate to Mid (2)
    high_mask = p_high >= tau_high
    preds[high_mask] = 0  # Escalate to High (0)
    return preds


def tune_safety_thresholds(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    target_high_recall: float = 0.98,
    min_tau_high: float = 0.25,
) -> dict:
    """Tune asymmetric thresholds on the validation set to protect High-risk sensitivity."""
    y_arr = np.asarray(y_val, dtype=int)

    best_feasible = None
    best_fallback = None

    for tau_high in np.round(np.linspace(min_tau_high, 0.50, 26), 4):
        for tau_non_low in np.round(np.linspace(0.35, 0.65, 31), 4):
            preds = predict_with_thresholds(val_probs, tau_high, tau_non_low)
            high_rec = float(recall_score(y_arr, preds, labels=[0], average="macro", zero_division=0))
            mid_rec = float(recall_score(y_arr, preds, labels=[2], average="macro", zero_division=0))
            macro_f1 = float(f1_score(y_arr, preds, average="macro", zero_division=0))
            high_to_low = int(np.sum((y_arr == 0) & (preds == 1)))

            # Clinical penalty emphasizes preventing High -> Low misses while preserving F1
            clinical_score = macro_f1 - 0.015 * high_to_low + 0.03 * high_rec
            record = {
                "tau_high": float(tau_high),
                "tau_non_low": float(tau_non_low),
                "val_high_recall": high_rec,
                "val_mid_recall": mid_rec,
                "val_macro_f1": macro_f1,
                "val_high_to_low": high_to_low,
                "clinical_score": float(clinical_score),
            }

            if high_rec >= target_high_recall and mid_rec >= 0.88:
                if best_feasible is None or record["clinical_score"] > best_feasible["clinical_score"]:
                    best_feasible = record

            if best_fallback is None or record["clinical_score"] > best_fallback["clinical_score"]:
                best_fallback = record

    return best_feasible if best_feasible is not None else best_fallback


def evaluate_clinical_red_flags(patient: dict) -> dict:
    """Evaluate deterministic obstetric vital-sign emergency overrides and clinical alerts."""
    sbp = float(patient["SBP"])
    dbp = float(patient["DBP"])
    temp_f = float(patient["Temp_F"])
    hr = float(patient["HR"])
    shock_index = hr / sbp if sbp > 0 else np.inf

    critical_flags = []
    clinical_alerts = []

    # Life-threatening / high-specificity obstetric emergencies -> hard High-risk override
    if sbp >= 160 or dbp >= 110:
        critical_flags.append("SEVERE_HYPERTENSION (SBP>=160 or DBP>=110)")
    if hr < 50:
        critical_flags.append("SEVERE_BRADYCARDIA (HR<50)")
    if hr >= 140:
        critical_flags.append("CRITICAL_TACHYCARDIA (HR>=140)")
    if temp_f >= 103.0:
        critical_flags.append("HYPERPYREXIA (Temp_F>=103.0)")
    if shock_index >= 1.2:
        critical_flags.append("SEVERE_SHOCK_INDEX (HR/SBP>=1.2)")

    # WHO/ACOG triage alerts -> mandate clinician review & surface red flags
    if 120 <= hr < 140:
        clinical_alerts.append("TACHYCARDIA (HR>=120)")
    if 100.4 <= temp_f < 103.0:
        clinical_alerts.append("MATERNAL_FEVER (Temp_F>=100.4)")
    if 1.0 <= shock_index < 1.2:
        clinical_alerts.append("ELEVATED_SHOCK_INDEX (HR/SBP>=1.0)")
    if sbp < 90:
        clinical_alerts.append("LOW_SYSTOLIC_BP (SBP<90)")

    return {
        "critical_flags": critical_flags,
        "clinical_alerts": clinical_alerts,
        "all_flags": critical_flags + clinical_alerts,
    }


def compute_ood_bounds(X_train: pd.DataFrame, lower_q: float = 0.005, upper_q: float = 0.995) -> dict:
    """Compute empirical quantile bounds from the training set for OOD detection."""
    bounds = {}
    for col in BASE_FEATURES:
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        bounds[col] = {
            "q_low": float(series.quantile(lower_q)),
            "q_high": float(series.quantile(upper_q)),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    return bounds


def check_ood(patient: dict, ood_bounds: dict) -> list:
    """Identify features falling outside the training distribution quantiles."""
    ood_features = []
    for col, limits in ood_bounds.items():
        val = patient.get(col)
        if val is None or pd.isna(val):
            continue
        num = float(val)
        if num < limits["q_low"] or num > limits["q_high"]:
            ood_features.append(
                f"{col}={num:.2f} outside [{limits['q_low']:.2f}, {limits['q_high']:.2f}]"
            )
    return ood_features


def compute_uncertainty(prob_vector: np.ndarray) -> dict:
    """Compute normalized predictive entropy and top-two confidence margin."""
    p = np.clip(np.asarray(prob_vector, dtype=float), 1e-12, 1.0)
    p = p / np.sum(p)
    entropy = -float(np.sum(p * np.log(p)))
    normalized_entropy = entropy / float(np.log(len(p)))
    sorted_p = np.sort(p)[::-1]
    margin = float(sorted_p[0] - sorted_p[1])
    return {
        "normalized_entropy": round(normalized_entropy, 4),
        "confidence_margin": round(margin, 4),
    }


def apply_clinical_safety_single(
    patient: dict,
    raw_prob: np.ndarray,
    safety_config: dict,
) -> dict:
    """Apply calibration, safety thresholds, red-flag overrides, OOD, and uncertainty flags."""
    temperature = float(safety_config["temperature"])
    tau_high = float(safety_config["tau_high"])
    tau_non_low = float(safety_config["tau_non_low"])
    entropy_cutoff = float(safety_config.get("uncertainty_entropy_cutoff", 0.55))
    margin_cutoff = float(safety_config.get("uncertainty_margin_cutoff", 0.25))
    ood_bounds = safety_config.get("ood_bounds", {})

    raw_prob_arr = np.asarray(raw_prob, dtype=float)
    cal_prob = apply_temperature_scaling(raw_prob_arr, temperature)

    raw_class_id = int(np.argmax(raw_prob_arr))
    thresh_class_id = int(predict_with_thresholds(cal_prob.reshape(1, -1), tau_high, tau_non_low)[0])

    flags = evaluate_clinical_red_flags(patient)
    ood_features = check_ood(patient, ood_bounds)
    uncertainty = compute_uncertainty(cal_prob)

    final_class_id = thresh_class_id
    safety_override = False
    override_reason = None

    if flags["critical_flags"]:
        if final_class_id != 0:
            safety_override = True
            override_reason = "Critical vital-sign emergency triggered High-risk override."
        final_class_id = 0

    threshold_escalated = final_class_id != raw_class_id and not safety_override

    review_reasons = []
    if safety_override:
        review_reasons.append("Emergency override applied from critical vital-sign limits")
    if flags.get("clinical_alerts"):
        review_reasons.append("Clinical vital-sign red-flag alert requires clinician review")
    if threshold_escalated:
        review_reasons.append("Asymmetric safety threshold escalated risk category")
    if ood_features:
        review_reasons.append("Input vitals outside training cohort quantile range (OOD)")
    if (
        uncertainty["normalized_entropy"] >= entropy_cutoff
        or uncertainty["confidence_margin"] <= margin_cutoff
    ):
        review_reasons.append("Borderline model probability (high predictive uncertainty)")

    clinician_review_required = len(review_reasons) > 0 or final_class_id in (0, 2)

    final_label = CLASS_NAMES[final_class_id]
    if final_label == "High":
        triage_action = "Immediate obstetric clinical evaluation recommended"
    elif final_label == "Mid" or clinician_review_required:
        triage_action = "Prompt clinician review and closer maternal monitoring recommended"
    else:
        triage_action = "Routine antenatal monitoring (re-evaluate if symptoms develop)"

    return {
        "risk_category": final_label,
        "ml_raw_risk_category": CLASS_NAMES[raw_class_id],
        "probabilities": {
            CLASS_NAMES[i]: round(float(cal_prob[i]) * 100.0, 2) for i in range(3)
        },
        "raw_probabilities": {
            CLASS_NAMES[i]: round(float(raw_prob_arr[i]) * 100.0, 2) for i in range(3)
        },
        "safety_override": safety_override,
        "threshold_escalated": threshold_escalated,
        "override_reason": override_reason,
        "red_flags": flags["all_flags"],
        "ood_detected": len(ood_features) > 0,
        "ood_features": ood_features,
        "uncertainty": uncertainty,
        "clinician_review_required": clinician_review_required,
        "review_reasons": review_reasons,
        "triage_action": triage_action,
    }


def apply_clinical_safety_batch(
    X_base: pd.DataFrame,
    raw_probs: np.ndarray,
    safety_config: dict,
) -> dict:
    """Apply the full clinical safety layer row-by-row over a DataFrame."""
    cal_probs = apply_temperature_scaling(raw_probs, safety_config["temperature"])
    final_preds = np.zeros(len(X_base), dtype=int)
    override_count = 0
    ood_count = 0
    review_count = 0

    for idx, (_, row) in enumerate(X_base.iterrows()):
        res = apply_clinical_safety_single(row.to_dict(), raw_probs[idx], safety_config)
        final_preds[idx] = CLASS_TO_ID[res["risk_category"]]
        if res["safety_override"]:
            override_count += 1
        if res["ood_detected"]:
            ood_count += 1
        if res["clinician_review_required"]:
            review_count += 1

    return {
        "predictions": final_preds,
        "calibrated_probabilities": cal_probs,
        "override_count": override_count,
        "ood_count": ood_count,
        "review_count": review_count,
    }


def save_safety_config(config: dict, path: str) -> None:
    """Persist clinical safety configuration JSON."""
    with open(path, "w") as f:
        json.dump(config, f, indent=4)


def load_safety_config(path: str) -> dict:
    """Load clinical safety configuration JSON."""
    with open(path, "r") as f:
        return json.load(f)
