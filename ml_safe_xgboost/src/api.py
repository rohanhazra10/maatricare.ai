
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import sys

# Make the src directory available for imports
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from predict import predict_maternal_risk

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="MAATRICARE.ai API",
    description=(
        "Maternal Health Risk Prediction API "
        "using an XGBoost machine learning model."
    ),
    version="1.0.0"
)


# ==========================================
# INPUT DATA MODEL
# ==========================================

class MaternalHealthInput(BaseModel):

    Age: float = Field(..., gt=0, le=120)
    SBP: float = Field(..., gt=0, le=300)
    DBP: float = Field(..., gt=0, le=200)
    Temp_F: float = Field(..., gt=0, le=150)
    HR: float = Field(..., gt=0, le=300)
    BMI: float = Field(..., gt=0, le=100)


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "project": "MAATRICARE.ai",
        "message": "Maternal Health Risk Prediction API",
        "status": "Running",
        "version": "1.0.0",
        "documentation": "/docs"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "XGBoost",
        "project": "MAATRICARE.ai"
    }


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict_risk(patient: MaternalHealthInput):

    try:

        # Check blood pressure relationship
        if patient.SBP <= patient.DBP:
            raise HTTPException(
                status_code=400,
                detail="SBP must be greater than DBP."
            )

        # Call the prediction function
        result = predict_maternal_risk(
            patient.Age,
            patient.SBP,
            patient.DBP,
            patient.Temp_F,
            patient.HR,
            patient.BMI,
        )

        return {
            "project": "MAATRICARE.ai",
            "prediction": result,
            "disclaimer": (
                "Research prototype only. "
                "Not validated for clinical diagnosis "
                "or treatment decisions."
            )
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ==========================================
# APPLICATION START
# ==========================================

@app.get("/about")
def about():

    return {
        "project": "MAATRICARE.ai",
        "model": "MAATRICARE Safe-XGBoost Pipeline",
        "risk_classes": ["High", "Low", "Mid"],
        "input_features": [
            "Age",
            "SBP",
            "DBP",
            "Temp_F",
            "HR",
            "BMI"
        ],
        "safety_features": [
            "Hemodynamic feature engineering",
            "Temperature-scaled probability calibration",
            "Asymmetric High-risk escalation thresholds",
            "Deterministic vital-sign red-flag overrides",
            "Out-of-distribution (OOD) & uncertainty flagging",
            "Per-patient SHAP feature attribution"
        ]
    }
