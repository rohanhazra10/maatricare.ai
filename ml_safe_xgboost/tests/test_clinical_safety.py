import math

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.clinical_safety import evaluate_clinical_red_flags
from src.predict import predict_maternal_risk

client = TestClient(app)

VALID_CLASSES = {"High", "Low", "Mid"}


def _flags(sbp=115, dbp=75, temp_f=98.4, hr=74):
    return evaluate_clinical_red_flags(
        {"Age": 25, "SBP": sbp, "DBP": dbp, "Temp_F": temp_f, "HR": hr, "BMI": 22.0}
    )


# ==========================================
# ORIGINAL TESTS (unchanged)
# ==========================================

def test_routine_low_risk_prediction_schema():
    res = predict_maternal_risk(25, 115, 75, 98.4, 74, 22.0)
    assert res["risk_category"] in VALID_CLASSES
    assert set(res["probabilities"].keys()) == VALID_CLASSES
    assert math.isclose(sum(res["probabilities"].values()), 100.0, abs_tol=0.1)
    assert "top_shap_drivers" in res
    assert len(res["top_shap_drivers"]) == 3


def test_severe_hypertension_triggers_high_override():
    flags = evaluate_clinical_red_flags(
        {"Age": 26, "SBP": 168, "DBP": 112, "Temp_F": 98.4, "HR": 78, "BMI": 23.0}
    )
    assert any("SEVERE_HYPERTENSION" in f for f in flags["critical_flags"])
    res = predict_maternal_risk(26, 168, 112, 98.4, 78, 23.0)
    assert res["risk_category"] == "High"
    assert res["clinician_review_required"] is True


def test_severe_bradycardia_triggers_high_override():
    res = predict_maternal_risk(24, 110, 70, 98.2, 44, 21.5)
    assert res["risk_category"] == "High"
    assert any("SEVERE_BRADYCARDIA" in f for f in res["red_flags"])


def test_moderate_fever_prevents_low_triage():
    res = predict_maternal_risk(23, 112, 72, 100.8, 82, 22.0)
    assert res["risk_category"] in {"Mid", "High"}
    assert res["clinician_review_required"] is True


def test_ood_input_is_flagged():
    res = predict_maternal_risk(58, 120, 78, 98.6, 76, 45.0)
    assert res["ood_detected"] is True
    assert len(res["ood_features"]) >= 1
    assert res["clinician_review_required"] is True


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        predict_maternal_risk(25, 110, 120, 98.6, 75, 22.0)  # SBP <= DBP
    with pytest.raises(ValueError):
        predict_maternal_risk(25, float("nan"), 80, 98.6, 75, 22.0)
    with pytest.raises(ValueError):
        predict_maternal_risk(True, 120, 80, 98.6, 75, 22.0)


def test_fastapi_endpoints():
    health = client.get("/health")
    assert health.status_code == 200
    resp = client.post(
        "/predict",
        json={"Age": 26, "SBP": 120, "DBP": 80, "Temp_F": 98.6, "HR": 75, "BMI": 22.5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "MAATRICARE.ai"
    assert body["prediction"]["risk_category"] in VALID_CLASSES

    bad = client.post(
        "/predict",
        json={"Age": 5, "SBP": 120, "DBP": 80, "Temp_F": 98.6, "HR": 75, "BMI": 22.5},
    )
    assert bad.status_code == 400


# ==========================================
# NEW: DETERMINISTIC RED-FLAG RULES
# Flag-name checks use short keywords so they survive small renames.
# ==========================================

def test_normal_vitals_raise_no_flags():
    f = _flags()
    assert f["critical_flags"] == []
    assert f["clinical_alerts"] == []


def test_hypertensive_crisis_is_critical():
    assert _flags(sbp=190, dbp=100)["critical_flags"]
    assert _flags(sbp=150, dbp=125)["critical_flags"]


def test_extreme_vitals_are_critical():
    assert any("TACHYCARDIA" in x for x in _flags(hr=150, sbp=160)["critical_flags"])
    assert any("HYPERPYREXIA" in x for x in _flags(temp_f=104.0)["critical_flags"])
    assert any("SHOCK" in x for x in _flags(sbp=100, hr=130)["all_flags"])


def test_fever_is_flagged():
    assert any("FEVER" in x for x in _flags(temp_f=100.6)["all_flags"])


def test_low_systolic_is_flagged():
    assert any("LOW_SYSTOLIC" in x for x in _flags(sbp=85, dbp=55)["all_flags"])


# ==========================================
# NEW: END-TO-END OVERRIDES
# ==========================================

@pytest.mark.parametrize(
    "args",
    [
        (26, 190, 100, 98.4, 78, 23.0),   # hypertensive crisis
        (26, 110, 70, 98.4, 150, 23.0),   # critical tachycardia
        (26, 110, 70, 104.0, 80, 23.0),   # hyperpyrexia
    ],
)
def test_critical_flags_force_high(args):
    res = predict_maternal_risk(*args)
    assert res["risk_category"] == "High"
    assert res["clinician_review_required"] is True


def test_triage_action_matches_category():
    res = predict_maternal_risk(23, 112, 72, 100.8, 82, 22.0)
    action = res["triage_action"].lower()
    if res["risk_category"] == "High":
        assert "obstetric" in action
    elif res["risk_category"] == "Mid":
        assert "clinician review" in action


def test_result_has_expected_keys():
    res = predict_maternal_risk(25, 115, 75, 98.4, 74, 22.0)
    for key in (
        "risk_category",
        "probabilities",
        "red_flags",
        "ood_detected",
        "uncertainty",
        "clinician_review_required",
        "triage_action",
        "top_shap_drivers",
    ):
        assert key in res


# ==========================================
# NEW: INPUT VALIDATION BOUNDARIES
# ==========================================

@pytest.mark.parametrize("age", [10, 60])
def test_age_boundaries_accepted(age):
    res = predict_maternal_risk(age, 115, 75, 98.4, 74, 22.0)
    assert res["risk_category"] in VALID_CLASSES


@pytest.mark.parametrize(
    "args",
    [
        (9, 115, 75, 98.4, 74, 22.0),        # age too low
        (61, 115, 75, 98.4, 74, 22.0),       # age too high
        (25, 115, 75, 79.9, 74, 22.0),       # temp too low
        (25, 115, 75, 98.4, 24, 22.0),       # HR too low
        (25, 115, 75, 98.4, 74, 9.0),        # BMI too low
        (25, 115, 75, 98.4, 74, 0),          # BMI zero
        (25, "abc", 75, 98.4, 74, 22.0),     # non-numeric
        (25, float("inf"), 75, 98.4, 74, 22.0),
    ],
)
def test_out_of_range_inputs_rejected(args):
    with pytest.raises(ValueError):
        predict_maternal_risk(*args)


# ==========================================
# NEW: API
# ==========================================

def test_root_and_about_endpoints():
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["status"] == "Running"

    about = client.get("/about")
    assert about.status_code == 200
    body = about.json()
    assert body["risk_classes"] == ["High", "Low", "Mid"]
    assert len(body["input_features"]) == 6


def test_predict_includes_disclaimer():
    resp = client.post(
        "/predict",
        json={"Age": 26, "SBP": 120, "DBP": 80, "Temp_F": 98.6, "HR": 75, "BMI": 22.5},
    )
    assert resp.status_code == 200
    assert "disclaimer" in resp.json()


def test_predict_rejects_bad_payloads():
    base = {"Age": 26, "SBP": 120, "DBP": 80, "Temp_F": 98.6, "HR": 75, "BMI": 22.5}

    # Pydantic-level failure (Age must be > 0) -> 422
    assert client.post("/predict", json={**base, "Age": 0}).status_code == 422
    # Missing fields -> 422
    assert client.post("/predict", json={"Age": 26}).status_code == 422
    # SBP <= DBP -> 400
    assert client.post("/predict", json={**base, "SBP": 80, "DBP": 90}).status_code == 400