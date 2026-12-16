import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BASE_FEATURES = [
    "Age",
    "SBP",
    "DBP",
    "Temp_F",
    "HR",
    "BMI",
]

ENGINEERED_FEATURES = [
    "MAP",
    "Pulse_Pressure",
    "Shock_Index",
    "Rate_Pressure_Product",
    "Temp_Deviation",
    "BMI_Missing",
]

ALL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES

EXTENDED_CLINICAL_FEATURES = [
    "BS_mmolL",
    "PrevComplications",
    "PreexistingDiabetes",
    "GestationalDiabetes",
    "MentalHealth",
]


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute clinically grounded hemodynamic and missingness features from 6 vitals."""
    out = pd.DataFrame(index=df.index)
    for col in BASE_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce")

    sbp_safe = out["SBP"].where(out["SBP"] > 0, np.nan)
    out["MAP"] = (out["SBP"] + 2.0 * out["DBP"]) / 3.0
    out["Pulse_Pressure"] = out["SBP"] - out["DBP"]
    out["Shock_Index"] = out["HR"] / sbp_safe
    out["Rate_Pressure_Product"] = out["HR"] * out["SBP"]
    out["Temp_Deviation"] = (out["Temp_F"] - 98.6).abs()
    out["BMI_Missing"] = out["BMI"].isna().astype(float)
    return out[ALL_FEATURES]


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for maternal hemodynamic feature engineering."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(BASE_FEATURES, dtype=object)
        self.n_features_in_ = len(BASE_FEATURES)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            df = X[BASE_FEATURES].copy()
        else:
            df = pd.DataFrame(X, columns=BASE_FEATURES)
        return engineer_clinical_features(df)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ALL_FEATURES, dtype=object)
