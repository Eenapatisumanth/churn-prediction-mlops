import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.data import FEATURES, DataValidationError, clean, validate
from churn.drift import drift_report, psi_numeric
from churn.features import ENGINEERED, ChurnFeatures, build_preprocessor
from churn.train import best_threshold

CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5, "TotalCharges": "191.0",
}


def make_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        r = dict(CUSTOMER, customerID=f"c{i}")
        r["tenure"] = int(rng.integers(0, 72))
        r["MonthlyCharges"] = float(rng.uniform(20, 110))
        r["TotalCharges"] = "" if r["tenure"] == 0 else str(r["tenure"] * r["MonthlyCharges"])
        r["Contract"] = rng.choice(["Month-to-month", "One year", "Two year"])
        r["Churn"] = "Yes" if rng.random() < 0.3 else "No"
        rows.append(r)
    return pd.DataFrame(rows)


def test_clean_handles_blank_total_charges():
    df = clean(make_df())
    assert df["TotalCharges"].isna().sum() == 0
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert set(df["Churn"]) <= {0, 1}
    validate(df)


def test_validation_rejects_bad_data():
    df = clean(make_df())
    with pytest.raises(DataValidationError):
        validate(df.drop(columns=["Contract"]))
    df.loc[0, "tenure"] = -5
    with pytest.raises(DataValidationError):
        validate(df)


def test_engineered_features():
    X = ChurnFeatures().transform(clean(make_df())[FEATURES])
    assert set(ENGINEERED) <= set(X.columns)
    assert X[ENGINEERED].isna().sum().sum() == 0


def test_preprocessor_handles_unseen_category():
    df = clean(make_df())
    prep = build_preprocessor().fit(df[FEATURES])
    new = df[FEATURES].head(1).copy()
    new["PaymentMethod"] = "Crypto"
    assert prep.transform(new).shape[0] == 1


def test_threshold_moves_lower_when_false_negatives_cost_more():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    proba = np.clip(y * 0.3 + rng.uniform(0, 0.7, 1000), 0, 1)
    t, _ = best_threshold(y, proba)
    assert t < 0.5


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(ref, pd.Series(rng.normal(0, 1, 5000))) < 0.1
    assert psi_numeric(ref, pd.Series(rng.normal(1.5, 1, 5000))) > 0.25


def test_drift_report_flags_contract_shift():
    ref = clean(make_df(500, seed=1))
    cur = ref.copy()
    cur["Contract"] = "Month-to-month"
    assert "Contract" in drift_report(ref, cur)["drifted"]


def test_api_predicts(tmp_path, monkeypatch):
    import json

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    df = clean(make_df())
    model = Pipeline([("prep", build_preprocessor()), ("clf", LogisticRegression(max_iter=500))])
    model.fit(df[FEATURES], df["Churn"])
    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(json.dumps({"threshold": 0.4, "version": "test", "model_name": "lr"}))

    from churn import serve
    monkeypatch.setattr(serve, "MODEL_DIR", tmp_path)
    serve.load_model.cache_clear()
    client = TestClient(serve.app)
    body = dict(CUSTOMER, TotalCharges=191.0)
    r = client.post("/predict", json=[body])
    assert r.status_code == 200
    out = r.json()[0]
    assert 0 <= out["churn_probability"] <= 1 and out["model_version"] == "test"
    assert client.post("/predict", json=[dict(body, tenure=-1)]).status_code == 422
