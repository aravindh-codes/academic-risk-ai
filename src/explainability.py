"""Generate global and student-level SHAP explanations for the risk model."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "academic_risk.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_model.json"
FEATURE_NAMES_PATH = PROJECT_ROOT / "models" / "feature_names.json"
EVALUATION_PATH = PROJECT_ROOT / "evaluation"
CLASS_NAMES = ["Low Risk", "Moderate Risk", "High Risk"]


def load_artifacts() -> tuple[XGBClassifier, pd.DataFrame, list[str]]:
    """Load the trained model, its ordered feature names, and dataset features."""
    for path in (MODEL_PATH, FEATURE_NAMES_PATH, DATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required project file was not found: {path}")

    feature_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
    if not isinstance(feature_names, list) or not all(
        isinstance(name, str) for name in feature_names
    ):
        raise ValueError(f"{FEATURE_NAMES_PATH} must contain a JSON list of names.")

    dataset = pd.read_csv(DATA_PATH)
    missing_features = [name for name in feature_names if name not in dataset.columns]
    if missing_features:
        raise ValueError(
            "Dataset is missing model features: " + ", ".join(missing_features)
        )

    features = dataset[feature_names]
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    if model.n_features_in_ != len(feature_names):
        raise ValueError(
            "Saved model feature count does not match the ordered feature names."
        )
    return model, features, feature_names


def _normalize_shap_values(
    explanation: shap.Explanation,
    sample_count: int,
    feature_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize supported SHAP output layouts to (samples, features, classes)."""
    values = explanation.values
    base_values = np.asarray(explanation.base_values)

    if isinstance(values, list):
        values = np.stack([np.asarray(class_values) for class_values in values], axis=-1)
    else:
        values = np.asarray(values)

    if values.ndim == 2 and sample_count == 1 and values.shape[0] == feature_count:
        values = values[np.newaxis, :, :]
    if (
        values.ndim == 3
        and values.shape[0] == sample_count
        and values.shape[2] == feature_count
    ):
        values = values.transpose(0, 2, 1)
    if values.ndim != 3 or values.shape[:2] != (sample_count, feature_count):
        raise ValueError(
            "Unexpected SHAP values shape "
            f"{values.shape}; expected ({sample_count}, {feature_count}, classes)."
        )

    if base_values.ndim == 1 and values.shape[0] == 1:
        base_values = base_values[np.newaxis, :]
    elif base_values.ndim == 1 and base_values.shape[0] == values.shape[2]:
        base_values = np.tile(base_values, (sample_count, 1))
    if base_values.ndim == 0:
        base_values = np.full((sample_count, values.shape[2]), base_values.item())
    if base_values.shape != (sample_count, values.shape[2]):
        raise ValueError(
            "Unexpected SHAP base values shape "
            f"{base_values.shape}; expected ({sample_count}, {values.shape[2]})."
        )
    return values, base_values


def calculate_shap_values(
    model: XGBClassifier, features: pd.DataFrame
) -> tuple[shap.Explanation, np.ndarray, np.ndarray]:
    """Calculate TreeSHAP values for all records and normalize multiclass output."""
    explanation = shap.TreeExplainer(model)(features)
    values, base_values = _normalize_shap_values(
        explanation,
        sample_count=len(features),
        feature_count=features.shape[1],
    )
    if values.shape[2] != len(CLASS_NAMES):
        raise ValueError(
            f"Expected SHAP values for {len(CLASS_NAMES)} classes, "
            f"received {values.shape[2]}."
        )
    return explanation, values, base_values


def calculate_global_importance(
    shap_values: np.ndarray, feature_names: list[str]
) -> pd.DataFrame:
    """Rank features by mean absolute SHAP contribution across classes."""
    importance = np.mean(np.abs(shap_values), axis=(0, 2))
    return (
        pd.DataFrame(
            {"feature_name": feature_names, "mean_absolute_shap": importance}
        )
        .sort_values("mean_absolute_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_student(
    model: XGBClassifier,
    features: pd.DataFrame,
    shap_values: np.ndarray,
    base_values: np.ndarray,
    student_index: int = 0,
) -> tuple[str, pd.DataFrame, shap.Explanation]:
    """Return predicted class and actual feature contributions for one row."""
    if not 0 <= student_index < len(features):
        raise IndexError(
            f"student_index must be between 0 and {len(features) - 1}."
        )

    student = features.iloc[[student_index]]
    predicted_class = int(model.predict(student)[0])
    contributions = shap_values[student_index, :, predicted_class]
    contribution_table = pd.DataFrame(
        {
            "feature_name": features.columns,
            "feature_value": features.iloc[student_index].to_numpy(),
            "shap_contribution": contributions,
            "contribution_direction": np.where(
                contributions >= 0, "positive", "negative"
            ),
        }
    )
    contribution_table["absolute_contribution"] = contribution_table[
        "shap_contribution"
    ].abs()
    contribution_table = contribution_table.sort_values(
        "absolute_contribution", ascending=False
    ).reset_index(drop=True)

    student_explanation = shap.Explanation(
        values=contributions,
        base_values=base_values[student_index, predicted_class],
        data=student.iloc[0].to_numpy(),
        feature_names=list(features.columns),
    )
    return CLASS_NAMES[predicted_class], contribution_table, student_explanation


def save_plots(
    features: pd.DataFrame,
    shap_values: np.ndarray,
    student_explanation: shap.Explanation,
) -> tuple[Path, Path]:
    """Save an all-class SHAP summary plot and selected-student waterfall plot."""
    EVALUATION_PATH.mkdir(parents=True, exist_ok=True)
    summary_path = EVALUATION_PATH / "shap_summary.png"
    waterfall_path = EVALUATION_PATH / "shap_waterfall.png"

    sample_count, feature_count, class_count = shap_values.shape
    summary_values = shap_values.transpose(0, 2, 1).reshape(
        sample_count * class_count, feature_count
    )
    summary_features = pd.DataFrame(
        np.repeat(features.to_numpy(), class_count, axis=0),
        columns=features.columns,
    )
    shap.summary_plot(
        summary_values,
        summary_features,
        feature_names=list(features.columns),
        show=False,
        plot_size=(10, 6),
    )
    plt.title("SHAP summary across all risk classes")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    shap.plots.waterfall(student_explanation, show=False)
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
    plt.close()
    return summary_path, waterfall_path


def main(student_index: int = 0) -> None:
    """Print global importance and selected-student SHAP contributions."""
    model, features, feature_names = load_artifacts()
    _, shap_values, base_values = calculate_shap_values(model, features)
    global_importance = calculate_global_importance(shap_values, feature_names)
    predicted_class, contributions, student_explanation = explain_student(
        model, features, shap_values, base_values, student_index
    )
    summary_path, waterfall_path = save_plots(
        features, shap_values, student_explanation
    )

    print("Global feature importance (mean absolute SHAP across classes):")
    print(global_importance.to_string(index=False))
    print(f"\nStudent row {student_index} predicted risk: {predicted_class}")
    print("Class-specific contributions (positive raises, negative lowers model output):")
    print(contributions.to_string(index=False))
    print(f"\nSHAP summary plot saved to: {summary_path}")
    print(f"SHAP waterfall plot saved to: {waterfall_path}")


if __name__ == "__main__":
    main()
