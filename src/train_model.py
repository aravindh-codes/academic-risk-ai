"""Train and evaluate a multiclass XGBoost academic risk model."""

import json
from pathlib import Path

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "academic_risk.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_model.json"
FEATURE_NAMES_PATH = PROJECT_ROOT / "models" / "feature_names.json"
TARGET_COLUMN = "academic_risk"
FEATURE_COLUMNS = [
    "attendance",
    "internal_marks",
    "assignment_completion",
    "study_hours",
    "previous_gpa",
    "class_participation",
    "missed_deadlines",
]
CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = ["Low Risk", "Moderate Risk", "High Risk"]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the CSV and select only academic features and the target."""
    dataset = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in dataset]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_columns)}"
        )

    features = dataset[FEATURE_COLUMNS]
    target = dataset[TARGET_COLUMN]
    if target.nunique() != len(CLASS_LABELS) or set(target.unique()) != set(
        CLASS_LABELS
    ):
        raise ValueError(f"{TARGET_COLUMN} must contain classes {CLASS_LABELS}.")
    return features, target


def train_and_evaluate() -> dict[str, float]:
    """Fit the classifier, print evaluation results, and save model artifacts."""
    features, target = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, labels=CLASS_LABELS, average="weighted"
        ),
        "recall": recall_score(
            y_test, predictions, labels=CLASS_LABELS, average="weighted"
        ),
        "f1_score": f1_score(
            y_test, predictions, labels=CLASS_LABELS, average="weighted"
        ),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)
    FEATURE_NAMES_PATH.write_text(
        json.dumps(FEATURE_COLUMNS, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f} (weighted)")
    print(f"Recall:    {metrics['recall']:.4f} (weighted)")
    print(f"F1-score:  {metrics['f1_score']:.4f} (weighted)")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=CLASS_LABELS))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_LABELS,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Feature names saved to: {FEATURE_NAMES_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
