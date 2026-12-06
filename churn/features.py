"""Feature engineering and preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import BINARY, CATEGORICAL, NUMERIC

SERVICES = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
ENGINEERED = ["num_services", "avg_monthly_spend", "charge_increase", "is_new_customer"]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Adds domain features. Stateless, so it is safe inside cross-validation."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["num_services"] = (X[SERVICES] == "Yes").sum(axis=1)
        tenure = X["tenure"].replace(0, np.nan)
        X["avg_monthly_spend"] = (X["TotalCharges"] / tenure).fillna(X["MonthlyCharges"])
        # positive when the current bill is higher than the customer's historical average
        X["charge_increase"] = X["MonthlyCharges"] - X["avg_monthly_spend"]
        X["is_new_customer"] = (X["tenure"] <= 6).astype(int)
        return X


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    columns = ColumnTransformer([
        ("num", numeric, NUMERIC + ENGINEERED),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
    ])
    return Pipeline([("features", ChurnFeatures()), ("columns", columns)])
