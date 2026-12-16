# MAATRICARE.AI – Complete Project Workflow

**Project Title:** Personalized Maternal Risk Trajectory Prediction and Early Warning System for Rural Healthcare

MAATRICARE.AI is an AI-assisted maternal healthcare decision-support system designed to help ASHA workers identify maternal health risks early, monitor patients across antenatal visits, and escalate high-risk cases to medical officers.

For presentation and research reporting, the system is organized into three architectural layers:
1. **Data Acquisition Layer:** Authentication, patient registration, and antenatal measurement collection *(external/planned application modules)*.
2. **Intelligence Layer (`maatricare_member1`):** Validation, clinical feature engineering, calibrated XGBoost risk prediction, clinical safety guardrails, OOD & uncertainty assessment, and SHAP explainability *(implemented and verified in this repository)*.
3. **Healthcare Action Layer:** Early warnings, medical officer review, longitudinal record management, and continuous monitoring *(FastAPI prediction interface implemented; database, UI, and longitudinal trajectory modeling planned/under integration)*.

---

## End-to-End 10-Stage Clinical Workflow

### 1. ASHA Worker / User Login *(Application Layer – Under Development)*
- The ASHA worker authenticates with credentials and role-based permissions to access the maternal monitoring dashboard securely.

### 2. Patient Registration *(Application Layer – Under Development)*
- Registers a pregnant woman with basic demographics, contact/location details, pregnancy details, and medical history under a unique patient profile.

### 3. Antenatal Health Data Collection *(Data Acquisition)*
During antenatal visits, six primary physiological parameters are passed to the ML prediction pipeline:

| Parameter | Description |
|---|---|
| `Age` | Mother's age (years) |
| `SBP` | Systolic blood pressure (mmHg) |
| `DBP` | Diastolic blood pressure (mmHg) |
| `Temp_F` | Body temperature (°F) |
| `HR` | Heart rate (bpm) |
| `BMI` | Body Mass Index (kg/m²) |

Additional antenatal variables (`BS_mmolL`, `PrevComplications`, `PreexistingDiabetes`, `GestationalDiabetes`, `MentalHealth`) are retained in the research dataset and evaluated in the extended ablation study.

### 4. Data Validation and Preprocessing *(Intelligence Layer – Implemented)*
Before inference (`src/predict.py`, `src/api.py`, `src/features.py`), inputs pass through:
- **Type & Finiteness Checks:** Rejects booleans, non-numeric values, `NaN`, `inf`, and non-positive entries.
- **Physiological Data-Entry Bounds:** Enforces `Age` (`10–60`), `SBP` (`40–300`), `DBP` (`20–200`), `Temp_F` (`80–110`), `HR` (`25–250`), `BMI` (`10–80`), and logical consistency (`SBP > DBP`).
- **Clinical Hemodynamic Feature Engineering (`ClinicalFeatureEngineer`):** Expands the `6` validated inputs into **`12` features** by computing `MAP`, `Pulse_Pressure`, `Shock_Index`, `Rate_Pressure_Product`, `Temp_Deviation`, and `BMI_Missing`, while preserving native `NaN` values for XGBoost.

### 5. Machine Learning-Based Risk Prediction *(Intelligence Layer – Implemented)*
The `12`-feature vector is evaluated by the Optuna-tuned, cost-sensitive **XGBoost (`tree_method="hist"`)** classifier (`models/optimized_xgboost_pipeline.joblib`), producing class probabilities for:
- **Low Risk (`1`):** No acute risk pattern detected by the model.
- **Mid Risk (`2`):** Moderate risk requiring closer attention and follow-up.
- **High Risk (`0`):** Elevated risk requiring prompt medical assessment.

### 6. Clinical Safety and Risk Assessment *(Intelligence Layer – Implemented)*
Model probabilities pass through the clinical safety layer (`src/clinical_safety.py`, `models/clinical_safety_config.json`):
- **A. Temperature-Scaled Probability Calibration:** Calibrates softmax probabilities using scalar temperature scaling ($T = 0.9950$) fitted on the `10%` validation split.
- **B. Asymmetric Safety Thresholds:** Applies validation-tuned escalation cutoffs (`tau_high = 0.43`, `tau_non_low = 0.35`) to reduce dangerous `High → Low` and `Mid → Low` under-triage misses.
- **C. Deterministic Red-Flag Detection & Emergency Override:**
  - *Critical Emergency Overrides (force `High` Risk):* Severe hypertension (`SBP >= 160` or `DBP >= 110`), severe bradycardia (`HR < 50`), critical tachycardia (`HR >= 140`), hyperpyrexia (`Temp_F >= 103.0`), and severe shock index (`HR/SBP >= 1.2`).
  - *Clinical Triage Alerts (flag `clinician_review_required = True`):* Tachycardia (`120 <= HR < 140`), maternal fever (`100.4 <= Temp_F < 103.0`), elevated shock index (`1.0 <= HR/SBP < 1.2`), and low systolic BP (`SBP < 90`).
- **D. Out-of-Distribution (OOD) Detection:** Checks inputs against empirical `[0.5%, 99.5%]` training-set quantiles and flags out-of-range vitals.
- **E. Uncertainty & Local Explainability:** Computes normalized predictive entropy and top-two confidence margin, and extracts top-3 per-patient SHAP feature drivers (`top_shap_drivers`).

### 7. Risk Classification and Early Warning *(Intelligence Layer – Implemented)*

| Risk Category | Recommended System Response |
|---|---|
| **Low** | Routine antenatal monitoring (re-evaluate if symptoms develop) |
| **Mid** | Prompt clinician review and closer maternal monitoring recommended |
| **High** | Immediate obstetric clinical evaluation recommended |

The API/CLI returns the final `risk_category`, `ml_raw_risk_category`, calibrated and raw `probabilities`, `safety_override`, `threshold_escalated`, `red_flags`, `ood_detected`, `ood_features`, `uncertainty`, `clinician_review_required`, `review_reasons`, `triage_action`, and `top_shap_drivers`.

### 8. Medical Officer / Doctor Review *(Healthcare Action Layer – Requires Integration)*
Escalated cases are reviewed alongside patient profile, vitals, red-flag alerts, and SHAP drivers. **Important:** MAATRICARE.AI is a clinical decision-support prototype and does not replace medical diagnosis or professional clinical judgment.

### 9. Patient Monitoring and Longitudinal Follow-Up *(Planned Extension)*
Subsequent antenatal visits will record updated vitals alongside historical visits to track risk progression. Longitudinal trajectory forecasting is a **planned future extension** and is not part of the current single-visit classifier.

### 10. Database Storage and Continuous Monitoring *(Application Layer – Under Development)*
Persistent storage of patient profiles, visit histories, and risk assessments in a relational database (e.g., MySQL) will support auditability and future longitudinal modeling.

---

## Technical ML Architecture & Pipeline

### Technology Stack (Implemented in `maatricare_member1`)
| Stage | Implemented Technology / Component |
|---|---|
| Dataset preparation | Python, Pandas, NumPy (`5,846` rows across 3 merged cohorts) |
| Data splitting | Nested `StratifiedGroupKFold` (`70%` Train / `10%` Val / `20%` Test, `0` profile overlap) |
| Feature engineering | Custom scikit-learn `ClinicalFeatureEngineer` (`6` base vitals → `12` features, native `NaN`) |
| Model training | Cost-sensitive `XGBClassifier` (`tree_method="hist"`, `high_weight=2.5`, `mid_weight=1.25`) |
| Hyperparameter optimization | Optuna Bayesian optimization (`TPESampler`, 50 trials, 4-fold grouped CV) |
| Model calibration | Temperature Scaling (`scipy.optimize.minimize_scalar` on `10%` validation split) |
| Safety thresholding & rules | Constrained 2D grid search (`tau_high`, `tau_non_low`) + deterministic vital-sign guardrails + OOD bounds |
| Model evaluation & paper suite | Accuracy, Macro/Weighted F1, High-Risk Recall, Specificity, ROC-AUC, PR-AUC, Brier Score, ECE, SHAP, Decision Curve Analysis (DCA), 1,000-resample Bootstrap 95% CIs, McNemar's test, Leave-One-Dataset-Out (LODO), Subgroup Fairness |
| Inference & API | Python CLI (`src/predict.py`) and FastAPI (`src/api.py`) |
| Automated testing | `pytest` (`30` unit & API integration tests in `tests/test_clinical_safety.py`) |

### Training & Calibration Pipeline
```text
Master Maternal Dataset (5,846 rows)
               │
               ▼
 70 / 10 / 20 Grouped Stratified Split (StratifiedGroupKFold, 0 profile overlap)
      ├── 70% Train (4,084) ──► ClinicalFeatureEngineer (12 features) ──► Optuna + Cost-Sensitive XGBoost
      ├── 10% Val   (586)   ──► Candidate Selection ──► Temperature Scaling + Safety Threshold Tuning
      └── 20% Test  (1,176) ──► Held-Out Evaluation, Calibration, SHAP, DCA, Bootstrap, McNemar, LODO
               │
               ▼
 Saved Artifacts (optimized_xgboost_pipeline.joblib + clinical_safety_config.json)
```

### Online Inference Pipeline (`FastAPI /predict` & `predict.py`)
```text
Patient Vitals (Age, SBP, DBP, Temp_F, HR, BMI)
               │
               ▼
  Input & Consistency Validation (SBP > DBP, finite bounds)
               │
               ▼
  ClinicalFeatureEngineer (MAP, Pulse_Pressure, Shock_Index, RPP, Temp_Deviation, BMI_Missing)
               │
               ▼
  XGBoost Softmax Probabilities ──► Temperature Scaling ──► Asymmetric Thresholds
               │
               ▼
  Clinical Safety Layer (Red-Flag Emergency Overrides + OOD Check + Uncertainty + Local SHAP)
               │
               ▼
  Final Triage Assessment (Low / Mid / High + Clinician Review Flag + Triage Action)
```

---

## Implemented vs. Planned Status

| Component | Current Status |
|---|---|
| Grouped 70/10/20 split & leakage prevention (`src/data_split.py`) | **Implemented & Verified** |
| Hemodynamic feature engineering & native `NaN` handling (`src/features.py`) | **Implemented & Verified** |
| Optuna-tuned cost-sensitive XGBoost training (`src/train_xgboost.py`) | **Implemented & Verified** |
| Temperature scaling calibration & ECE evaluation (`src/clinical_safety.py`, `src/evaluate_calibration.py`) | **Implemented & Verified** |
| Asymmetric safety thresholds, red-flag overrides, OOD & uncertainty (`src/clinical_safety.py`) | **Implemented & Verified** |
| Global & per-patient SHAP explainability (`src/explain_model.py`, `src/predict.py`) | **Implemented & Verified** |
| Paper benchmark, ablation, LODO, DCA, Bootstrap CIs, McNemar, Fairness (`src/run_paper_experiments.py`) | **Implemented & Verified** |
| FastAPI prediction service & CLI (`src/api.py`, `src/predict.py`) | **Implemented & Verified** |
| Automated safety & API test suite (`tests/test_clinical_safety.py`, 30 tests) | **Implemented & Passing (30/30)** |
| User authentication, patient registration, MySQL database & frontend UI | **External / Planned** |
| Longitudinal multi-visit risk trajectory prediction | **Planned Extension** |
