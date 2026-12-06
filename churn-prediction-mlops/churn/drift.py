"""Data drift monitoring with the Population Stability Index (PSI).

PSI = sum((actual% - expected%) * ln(actual% / expected%)) over bins.
Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.

    python -m churn.drift new_batch.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC

EPS = 1e-6


def psi_numeric(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    cats = set(expected.unique()) | set(actual.unique())
    e = expected.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    report = {}
    for col in NUMERIC:
        report[col] = psi_numeric(reference[col], current[col])
    for col in CATEGORICAL:
        report[col] = psi_categorical(reference[col].astype(str), current[col].astype(str))
    status = {c: ("drift" if v > 0.25 else "warning" if v > 0.1 else "ok") for c, v in report.items()}
    return {
        "psi": {k: round(v, 4) for k, v in report.items()},
        "status": status,
        "drifted": [c for c, s in status.items() if s == "drift"],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("current_csv")
    p.add_argument("--reference", default="models/reference.csv")
    args = p.parse_args()
    ref = pd.read_parquet(args.reference) if args.reference.endswith(".parquet") else pd.read_csv(args.reference)
    from .data import clean

    print(json.dumps(drift_report(ref, clean(pd.read_csv(args.current_csv))), indent=2))


if __name__ == "__main__":
    main()
