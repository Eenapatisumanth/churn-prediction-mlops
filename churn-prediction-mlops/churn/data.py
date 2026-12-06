"""Data loading, cleaning and validation for the Telco customer churn dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/telco_churn.csv")
TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + BINARY + CATEGORICAL


class DataValidationError(ValueError):
    pass


def download(path: Path = RAW_PATH) -> Path:
    """Fetch the public dataset from the Hugging Face Hub and cache it as CSV."""
    if path.exists():
        return path
    from datasets import load_dataset

    path.parent.mkdir(parents=True, exist_ok=True)
    load_dataset("scikit-learn/churn-prediction", split="train").to_pandas().to_csv(path, index=False)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # TotalCharges is a string column with blanks for brand-new customers (tenure == 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    if TARGET in df:
        df[TARGET] = (df[TARGET].astype(str).str.strip() == "Yes").astype(int)
    return df.drop_duplicates(subset=ID_COL) if ID_COL in df else df


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    """Fail fast on schema or range problems before they reach the model."""
    required = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if df[NUMERIC].isna().any().any():
        raise DataValidationError("null values in numeric columns")
    if (df[NUMERIC] < 0).any().any():
        raise DataValidationError("negative values in numeric columns")
    if (df["tenure"] > 120).any():
        raise DataValidationError("tenure above 120 months looks wrong")
    if require_target and not set(df[TARGET].unique()) <= {0, 1}:
        raise DataValidationError("target must be binary")


def load(path: Path = RAW_PATH) -> pd.DataFrame:
    df = clean(pd.read_csv(download(path)))
    validate(df)
    return df
