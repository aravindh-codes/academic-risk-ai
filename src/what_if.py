"""Temporary, non-persistent what-if evaluation using the trained risk model."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from xgboost import DMatrix, XGBClassifier

from src import explainability, shap_validation, train_model


FEATURES = tuple(train_model.FEATURE_COLUMNS)
CLASS_NAMES = tuple(train_model.CLASS_NAMES)
FEATURE_BOUNDS = {
    "attendance": (0.0, 100.0),
    "internal_marks": (0.0, 100.0),
    "assignment_completion": (0.0, 100.0),
    "study_hours": (0.0, 12.0),
    "previous_gpa": (0.0, 4.0),
    "class_participation": (0.0, 10.0),
    "missed_deadlines": (0.0, 10.0),
}


def feature_frame_from_values(values: Mapping[str, float]) -> pd.DataFrame:
    """Validate a feature mapping and return a fresh frame in model feature order."""
    if set(values) != set(FEATURES):
        raise ValueError("Feature input names do not exactly match the trained model.")

    clean_values: list[float] = []
    for feature in FEATURES:
        try:
            value = float(values[feature])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{feature} must be a finite number.") from error
        low, high = FEATURE_BOUNDS[feature]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{feature} must be between {low:g} and {high:g}.")
        if feature == "missed_deadlines" and not value.is_integer():
            raise ValueError("missed_deadlines must be a whole number.")
        clean_values.append(value)
    return pd.DataFrame([clean_values], columns=FEATURES)


def create_hypothetical_values(
    original_values: Mapping[str, float],
    changes: Mapping[str, float],
) -> dict[str, float]:
    """Return a validated independent scenario without mutating its source mapping."""
    if not set(changes) <= set(FEATURES):
        raise ValueError("Changes may include only trained academic features.")
    original_frame = feature_frame_from_values(original_values)
    scenario = {
        feature: float(original_frame.iloc[0][feature])
        for feature in FEATURES
    }
    scenario.update(changes)
    validated = feature_frame_from_values(scenario)
    return {
        feature: float(validated.iloc[0][feature])
        for feature in FEATURES
    }


def evaluate_scenario(
    model: XGBClassifier,
    feature_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Run one feature row through the saved model and matching predicted-class SHAP."""
    if list(feature_frame.columns) != list(FEATURES) or len(feature_frame) != 1:
        raise ValueError("A scenario must contain one row of ordered model features.")

    values = {
        feature: float(feature_frame.iloc[0][feature])
        for feature in FEATURES
    }
    scenario_frame = feature_frame_from_values(values)
    predicted_class = int(model.predict(scenario_frame)[0])
    probabilities = model.predict_proba(scenario_frame)[0]
    class_probabilities = {
        CLASS_NAMES[int(class_id)]: float(probability)
        for class_id, probability in zip(model.classes_, probabilities)
    }
    predicted_category = CLASS_NAMES[predicted_class]
    if max(class_probabilities, key=class_probabilities.get) != predicted_category:
        raise RuntimeError("Model class and maximum probability disagree.")

    _, shap_values, base_values = explainability.calculate_shap_values(
        model, scenario_frame
    )
    shap_category, contribution_frame, student_explanation = (
        explainability.explain_student(
            model,
            scenario_frame,
            shap_values,
            base_values,
            student_index=0,
        )
    )
    if shap_category != predicted_category:
        raise RuntimeError("SHAP and XGBoost disagree on the predicted class.")

    contributions = contribution_frame.to_dict(orient="records")
    base_value = float(np.asarray(student_explanation.base_values).item())
    shap_output = base_value + sum(
        float(item["shap_contribution"]) for item in contributions
    )
    raw_outputs = model.get_booster().predict(
        DMatrix(scenario_frame),
        output_margin=True,
    )
    model_output = float(raw_outputs.reshape(1, -1)[0, predicted_class])
    if not np.isclose(shap_output, model_output, rtol=1e-4, atol=1e-3):
        raise RuntimeError(
            "The SHAP baseline and contributions do not sum to the predicted "
            "class's XGBoost raw output."
        )

    shap_validation.validate_shap_integrity(
        model=model,
        feature_frame=scenario_frame,
        predicted_class=predicted_class,
        shap_contributions=contributions,
        shap_base_value=base_value,
        class_probabilities=class_probabilities,
        predicted_category=predicted_category,
    )

    sorted_probabilities = sorted(class_probabilities.values(), reverse=True)
    return {
        "predicted_category": predicted_category,
        "class_probabilities": class_probabilities,
        "feature_values": values,
        "shap_contributions": contributions,
        "shap_base_value": base_value,
        "shap_model_output": model_output,
        "probabilities_are_close": (
            sorted_probabilities[0] - sorted_probabilities[1] < 0.10
        ),
    }


def scenario_widget_key(student_id: int, feature: str) -> str:
    """Scope widget state to one student so scenarios cannot cross identities."""
    if feature not in FEATURES:
        raise ValueError(f"Unknown model feature: {feature}.")
    return f"what_if_{student_id}_{feature}"
