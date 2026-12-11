"""Reproduce held-out metrics and descriptive synthetic-group diagnostics."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import train_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = train_model.DATA_PATH
MODEL_PATH = train_model.MODEL_PATH
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "evaluation_results.json"
GROUP_COLUMN = "group"
CLASS_LABELS = train_model.CLASS_LABELS
CLASS_NAMES = train_model.CLASS_NAMES


def _per_group_metrics(
    dataset: pd.DataFrame,
    y_test: pd.Series,
    predictions: pd.Series,
) -> dict[str, dict[str, Any]]:
    group_values = dataset.loc[y_test.index, GROUP_COLUMN]
    metrics: dict[str, dict[str, Any]] = {}
    for group_name in sorted(group_values.dropna().unique()):
        indices = group_values[group_values == group_name].index
        actual = y_test.loc[indices]
        predicted = predictions.loc[indices]
        metrics[str(group_name)] = {
            "n": int(len(indices)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "actual_high_risk_rate": float((actual == 2).mean()),
            "predicted_high_risk_rate": float((predicted == 2).mean()),
            "high_risk_recall": float(
                recall_score(
                    actual,
                    predicted,
                    labels=[2],
                    average="macro",
                    zero_division=0,
                )
            ),
            "class_recall": {
                CLASS_NAMES[class_id]: float(
                    recall_score(
                        actual,
                        predicted,
                        labels=[class_id],
                        average="macro",
                        zero_division=0,
                    )
                )
                for class_id in CLASS_LABELS
            },
        }
    return metrics


def evaluate_saved_model() -> dict[str, Any]:
    """Evaluate the saved fitted estimator without refitting or overwriting it."""
    dataset = pd.read_csv(DATA_PATH)
    if GROUP_COLUMN not in dataset.columns:
        raise ValueError(f"Dataset is missing fairness-analysis column {GROUP_COLUMN!r}.")

    features, target = train_model.load_data()
    _, x_test, _, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    prediction = pd.Series(model.predict(x_test), index=y_test.index)

    report = classification_report(
        y_test,
        prediction,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    group_metrics = _per_group_metrics(dataset, y_test, prediction)
    group_names = list(group_metrics)

    def absolute_gap(metric_name: str) -> float | None:
        if len(group_names) < 2:
            return None
        return abs(
            group_metrics[group_names[0]][metric_name]
            - group_metrics[group_names[1]][metric_name]
        )

    data_digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    results: dict[str, Any] = {
        "evaluation_type": "saved_model_stratified_holdout",
        "model_artifact": MODEL_PATH.name,
        "dataset_artifact": DATA_PATH.name,
        "dataset_sha256": data_digest,
        "dataset_rows": int(len(dataset)),
        "test_rows": int(len(y_test)),
        "test_size": 0.2,
        "random_state": 42,
        "stratified": True,
        "feature_names": list(train_model.FEATURE_COLUMNS),
        "group_column_excluded_from_model_features": GROUP_COLUMN
        not in train_model.FEATURE_COLUMNS,
        "metrics": {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision_weighted": float(
                precision_score(
                    y_test, prediction, average="weighted", zero_division=0
                )
            ),
            "recall_weighted": float(
                recall_score(
                    y_test, prediction, average="weighted", zero_division=0
                )
            ),
            "f1_weighted": float(
                f1_score(y_test, prediction, average="weighted", zero_division=0)
            ),
            "precision_macro": float(
                precision_score(
                    y_test, prediction, average="macro", zero_division=0
                )
            ),
            "recall_macro": float(
                recall_score(y_test, prediction, average="macro", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(y_test, prediction, average="macro", zero_division=0)
            ),
        },
        "confusion_matrix": confusion_matrix(
            y_test, prediction, labels=CLASS_LABELS
        ).tolist(),
        "classification_report": {
            key: value
            for key, value in report.items()
            if isinstance(value, dict)
        },
        "synthetic_group_diagnostics": {
            "method": (
                "Descriptive per-group metrics on the same stratified synthetic "
                "holdout. These are exploratory diagnostics, not a fairness "
                "certification or evidence of real-world parity."
            ),
            "groups": group_metrics,
            "absolute_gaps": {
                "accuracy": absolute_gap("accuracy"),
                "predicted_high_risk_rate": absolute_gap(
                    "predicted_high_risk_rate"
                ),
                "high_risk_recall": absolute_gap("high_risk_recall"),
            },
        },
        "limitations": [
            "Synthetic data only; results do not estimate real-world performance.",
            "A single held-out split; no repeated cross-validation or confidence intervals.",
            "Synthetic group diagnostics are small-sample descriptive comparisons only.",
            "No independent dataset, calibration study, or causal evaluation was conducted.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    results = evaluate_saved_model()
    print(json.dumps(results, indent=2, allow_nan=False))
