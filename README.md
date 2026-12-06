# Customer Churn Prediction: End-to-End ML with MLOps

A production-style machine learning pipeline that predicts which telecom customers will cancel their subscription. It covers the full lifecycle: data validation, feature engineering, model selection with cross-validation, cost-based threshold tuning, experiment tracking, a REST API, drift monitoring, Docker and CI with a model-quality gate.

**Dataset:** [Telco Customer Churn](https://huggingface.co/datasets/scikit-learn/churn-prediction), with 7,043 customers and 19 features. 26.5% of the customers churned.

```
raw CSV ─► clean + validate ─► feature engineering ─► 5-fold CV model comparison ─► threshold tuning ─► test eval
                                                                                                      │
                     drift monitor (PSI) ◄── reference data ◄── model registry (joblib + metadata) ◄─┘
                                                                         │
                                                            FastAPI /predict  ─►  Docker
```

## Results

5-fold stratified cross-validation on the training set:

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** | **0.847 ± 0.011** |
| Random Forest | 0.845 ± 0.008 |
| HistGradientBoosting | 0.839 ± 0.008 |

Held-out test set (1,409 customers), selected model:

| ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.846 | 0.654 | **0.906** | 0.437 | 0.590 |

**Takeaways**

- **The simplest model won.** With good feature engineering and class weighting, logistic regression matched the tree ensembles, and it is faster and easier to explain to a business team.
- **The threshold is a business decision.** I assumed that missing a churner costs 5 times as much as sending an unnecessary retention offer. Under that assumption the best cut-off is 0.32, not 0.5. This trades some precision and F1 for catching about 91% of churners. The threshold is tuned on a separate validation split so the test set stays untouched.

## Features

- **Data validation** (`churn/data.py`): schema, null and range checks that fail fast. It fixes a real quirk in the data: `TotalCharges` is blank for brand-new customers.
- **Feature engineering** (`churn/features.py`): number of subscribed services, average historical spend, recent price increase and a new-customer flag. It is implemented as a stateless sklearn transformer, so there is no leakage inside CV.
- **Model selection and threshold tuning** (`churn/train.py`)
- **Experiment tracking:** every run is logged to MLflow when it is installed (`mlflow ui` to browse)
- **Model registry:** the model, decision threshold, feature list, git SHA and metrics are versioned together
- **Serving** (`churn/serve.py`): FastAPI with strict Pydantic input validation and batch prediction
- **Drift monitoring** (`churn/drift.py`): Population Stability Index per feature against the training data
- **CI:** lint, unit tests, then a training job that fails the build if test ROC-AUC drops below 0.82

## Quickstart

```bash
git clone https://github.com/Eenapatisumanth/churn-prediction-mlops.git
cd churn-prediction-mlops/churn-prediction-mlops

make install
make train          # downloads data, trains, writes models/ and reports/metrics.json
make serve          # http://localhost:8000/docs
make test
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '[{
  "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,
  "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
  "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
  "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
  "MonthlyCharges":95.5,"TotalCharges":191.0}]'
```

Check a new batch for drift: `python -m churn.drift new_customers.csv`

Docker (a multi-stage build that trains inside the image and runs as a non-root user): `make docker && docker run -p 8000:8000 churn-api`

## What I would add next

- SHAP explanations returned with each prediction
- A scheduled job that runs the drift check and triggers retraining
- Probability calibration (Platt or isotonic) so scores can be read as real probabilities
