"""SHAP validation layer for academic risk predictions.

Validates two concerns:
1. Mathematical integrity: SHAP base value + contributions ≈ raw model output.
2. Agent fidelity: the AI agent's textual response correctly reflects the
   actual SHAP values, directions, feature values, and predicted category.
"""

import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import DMatrix, XGBClassifier

# Ensure project root is in sys.path regardless of how the script is executed
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src import train_model
except ImportError:
    try:
        from . import train_model
    except ImportError:
        import train_model

FEATURES = tuple(train_model.FEATURE_COLUMNS)
CLASS_NAMES = tuple(train_model.CLASS_NAMES)
_SHAP_SUM_RTOL = 1e-4
_SHAP_SUM_ATOL = 1e-3
_PROBABILITY_SUM_ATOL = 0.02
_DIRECTION_PROXIMITY = 100


class ShapValidationError(RuntimeError):
    """Raised when a SHAP integrity check fails."""


class AgentShapFidelityError(RuntimeError):
    """Raised when the agent's text misrepresents the actual SHAP evidence."""


# ---------------------------------------------------------------------------
# Part 1 — Mathematical / structural integrity of SHAP values
# ---------------------------------------------------------------------------

def validate_shap_integrity(
    model: XGBClassifier,
    feature_frame: "pd.DataFrame",
    predicted_class: int,
    shap_contributions: Sequence[Mapping[str, Any]],
    shap_base_value: float,
    class_probabilities: Mapping[str, float],
    predicted_category: str,
) -> dict[str, Any]:
    """Validate that SHAP values are structurally and mathematically correct.

    Returns a summary dict with validation details on success.
    Raises ``ShapValidationError`` on any failure.
    """
    import pandas as pd

    errors: list[str] = []

    # --- 1. Feature completeness ---
    contribution_features = {
        item["feature_name"] for item in shap_contributions
    }
    expected_features = set(FEATURES)
    if contribution_features != expected_features:
        missing = expected_features - contribution_features
        extra = contribution_features - expected_features
        parts = []
        if missing:
            parts.append(f"missing features: {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unexpected features: {', '.join(sorted(extra))}")
        errors.append(f"Feature mismatch — {'; '.join(parts)}.")

    # --- 2. All values must be finite ---
    for item in shap_contributions:
        name = item.get("feature_name", "<unknown>")
        try:
            sv = float(item["shap_contribution"])
            fv = float(item["feature_value"])
        except (TypeError, ValueError, KeyError):
            errors.append(f"Non-numeric SHAP data for {name}.")
            continue
        if not math.isfinite(sv):
            errors.append(f"Non-finite SHAP contribution for {name}: {sv}.")
        if not math.isfinite(fv):
            errors.append(f"Non-finite feature value for {name}: {fv}.")

    if not math.isfinite(shap_base_value):
        errors.append(f"Non-finite SHAP base value: {shap_base_value}.")

    # --- 3. Contribution directions must match signs ---
    for item in shap_contributions:
        direction = item.get("contribution_direction")
        try:
            sv = float(item["shap_contribution"])
        except (TypeError, ValueError, KeyError):
            continue
        expected_direction = "positive" if sv >= 0 else "negative"
        if direction is not None and direction != expected_direction:
            errors.append(
                f"Direction mismatch for {item['feature_name']}: "
                f"contribution is {sv:+.6f} but direction says '{direction}'."
            )

    # --- 4. Additivity: base + sum(contributions) ≈ raw model output ---
    shap_sum = shap_base_value + sum(
        float(item["shap_contribution"]) for item in shap_contributions
    )
    raw_outputs = model.get_booster().predict(
        DMatrix(feature_frame), output_margin=True
    )
    model_raw_output = float(raw_outputs.reshape(1, -1)[0, predicted_class])

    if not np.isclose(shap_sum, model_raw_output, rtol=_SHAP_SUM_RTOL, atol=_SHAP_SUM_ATOL):
        errors.append(
            f"SHAP additivity violation: base ({shap_base_value:.6f}) + "
            f"contributions ({shap_sum - shap_base_value:+.6f}) = {shap_sum:.6f}, "
            f"but model raw output for class {predicted_class} is "
            f"{model_raw_output:.6f}."
        )

    # --- 5. Predicted category must be the argmax of probabilities ---
    if predicted_category not in CLASS_NAMES:
        errors.append(f"Unknown predicted category: {predicted_category}.")
    else:
        argmax_category = max(class_probabilities, key=class_probabilities.get)
        if argmax_category != predicted_category:
            errors.append(
                f"Predicted category '{predicted_category}' does not match the "
                f"highest-probability category '{argmax_category}'."
            )

    # --- 6. Probabilities must sum to ≈ 1.0 ---
    prob_sum = sum(class_probabilities.values())
    if not math.isclose(prob_sum, 1.0, abs_tol=_PROBABILITY_SUM_ATOL):
        errors.append(
            f"Class probabilities sum to {prob_sum:.6f}, expected ≈ 1.0."
        )

    # --- 7. SHAP class matches predicted class ---
    predicted_class_from_name = CLASS_NAMES.index(predicted_category)
    if predicted_class != predicted_class_from_name:
        errors.append(
            f"predicted_class index {predicted_class} does not match "
            f"predicted_category '{predicted_category}' (index "
            f"{predicted_class_from_name})."
        )

    if errors:
        raise ShapValidationError(
            "SHAP integrity validation failed:\n• " + "\n• ".join(errors)
        )

    return {
        "valid": True,
        "shap_base_value": shap_base_value,
        "shap_sum": shap_sum,
        "model_raw_output": model_raw_output,
        "additivity_error": abs(shap_sum - model_raw_output),
        "predicted_category": predicted_category,
        "probability_sum": prob_sum,
        "feature_count": len(contribution_features),
    }


# ---------------------------------------------------------------------------
# Part 2 — Agent fidelity: verify the AI agent told SHAP correctly
# ---------------------------------------------------------------------------

_POSITIVE_DIRECTION = re.compile(
    r"\b(?:positive|upward|increas\w*|rais\w*|boost\w*|push\w*.{0,20}\bup)\b",
    flags=re.IGNORECASE,
)
_NEGATIVE_DIRECTION = re.compile(
    r"\b(?:negative|downward|decreas\w*|lower\w*|reduc\w*|push\w*.{0,20}\bdown)\b",
    flags=re.IGNORECASE,
)
_SHAP_NUMERIC = re.compile(
    r"(?<![.\w])[+-]?\d+(?:\.\d+)?(?![.\w])"
)
_CATEGORY_PATTERN = re.compile(
    r"\b(?:prediction|predicted|risk|classification|category)\s*"
    r"(?:is|was|:)\s*(Low Risk|Moderate Risk|High Risk)\b",
    flags=re.IGNORECASE,
)
_LIKELIHOOD_CLAIM = re.compile(
    r"\b(?:more|less)\s+likely\b|"
    r"\b(?:increase|decrease)\w*\s+(?:the\s+)?(?:probability|likelihood)\b",
    flags=re.IGNORECASE,
)
_CAUSAL_CLAIM = re.compile(
    r"\b(?:caused|causes|causing|driven\s+by|leads?\s+to)\b",
    flags=re.IGNORECASE,
)
_CAUSAL_NEGATION = re.compile(
    r"\b(?:not|never|doesn't|does not|cannot|can't)\b.{0,30}"
    r"\b(?:cause|caused|causes|causing|driven|lead)\b",
    flags=re.IGNORECASE,
)


def validate_agent_shap_fidelity(
    agent_response: str,
    predicted_category: str,
    class_probabilities: Mapping[str, float],
    shap_contributions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Check that the agent's textual response faithfully reflects SHAP evidence.

    Returns a summary dict on success.
    Raises ``AgentShapFidelityError`` on any detected misrepresentation.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # Build a lookup of the ground-truth SHAP evidence
    contribution_map: dict[str, dict[str, Any]] = {}
    for item in shap_contributions:
        name = item["feature_name"]
        contribution_map[name] = {
            "feature_value": float(item["feature_value"]),
            "shap_contribution": float(item["shap_contribution"]),
            "direction": "positive" if float(item["shap_contribution"]) >= 0 else "negative",
        }

    # --- 1. Predicted category stated correctly ---
    for match in _CATEGORY_PATTERN.finditer(agent_response):
        stated = match.group(1)
        if stated.casefold() != predicted_category.casefold():
            errors.append(
                f"Agent stated predicted category as '{stated}' but the "
                f"actual prediction is '{predicted_category}'."
            )

    # --- 2. SHAP direction consistency per feature ---
    sentences = re.split(r"(?<=[.!?])\s+", agent_response)
    for sentence in sentences:
        normalized = sentence.casefold()
        for feature_name, evidence in contribution_map.items():
            feature_label = feature_name.replace("_", " ")
            feature_pos = normalized.find(feature_label)
            if feature_pos < 0:
                feature_pos = normalized.find(feature_name)
            if feature_pos < 0:
                continue

            # Find nearest direction marker
            positive_markers = list(_POSITIVE_DIRECTION.finditer(sentence))
            negative_markers = list(_NEGATIVE_DIRECTION.finditer(sentence))
            all_markers = [
                (abs(m.start() - feature_pos), "positive") for m in positive_markers
            ] + [
                (abs(m.start() - feature_pos), "negative") for m in negative_markers
            ]
            if all_markers:
                nearest_distance, stated_direction = min(all_markers)
                if (
                    nearest_distance <= _DIRECTION_PROXIMITY
                    and stated_direction != evidence["direction"]
                ):
                    errors.append(
                        f"Agent stated '{feature_label}' has {stated_direction} "
                        f"direction, but actual SHAP contribution is "
                        f"{evidence['shap_contribution']:+.6f} "
                        f"({evidence['direction']})."
                    )

            # Verify any SHAP numeric values near the feature mention
            if "shap" in normalized or "contribution" in normalized:
                for numeric_match in _SHAP_NUMERIC.finditer(sentence):
                    if abs(numeric_match.start() - feature_pos) > 120:
                        continue
                    stated_value = float(numeric_match.group())
                    actual = evidence["shap_contribution"]
                    actual_fv = evidence["feature_value"]
                    # Allow if it matches either the SHAP value or feature value
                    if not (
                        math.isclose(stated_value, actual, abs_tol=0.005)
                        or math.isclose(stated_value, actual_fv, abs_tol=0.005)
                    ):
                        errors.append(
                            f"Agent stated SHAP-related value {stated_value} near "
                            f"'{feature_label}', but actual SHAP contribution is "
                            f"{actual:+.6f} and feature value is {actual_fv:g}."
                        )

    # --- 3. Probability values in the response ---
    for category in CLASS_NAMES:
        pattern = re.compile(
            re.escape(category) + r".{0,60}?(\d+(?:\.\d+)?)\s*%",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(agent_response):
            stated_pct = float(match.group(1))
            actual_pct = class_probabilities[category] * 100
            if not math.isclose(stated_pct, actual_pct, abs_tol=0.6):
                errors.append(
                    f"Agent stated {category} probability as {stated_pct:.1f}%, "
                    f"but actual is {actual_pct:.1f}%."
                )

    # --- 4. Forbidden causal claims ---
    for sentence in sentences:
        if _CAUSAL_CLAIM.search(sentence) and not _CAUSAL_NEGATION.search(sentence):
            # Only flag if the sentence involves SHAP or model features
            normalized = sentence.casefold()
            if any(
                f.replace("_", " ") in normalized or f in normalized
                for f in contribution_map
            ):
                warnings.append(
                    f"Agent made a causal claim involving a model feature: "
                    f"'{sentence.strip()[:120]}…'"
                )

    # --- 5. Forbidden likelihood claims about SHAP ---
    for sentence in sentences:
        normalized = sentence.casefold()
        if (
            ("shap" in normalized or "contribution" in normalized)
            and _LIKELIHOOD_CLAIM.search(sentence)
        ):
            warnings.append(
                f"Agent described SHAP as changing likelihood/probability: "
                f"'{sentence.strip()[:120]}…'"
            )

    if errors:
        raise AgentShapFidelityError(
            "Agent SHAP fidelity check failed:\n• " + "\n• ".join(errors)
        )

    return {
        "faithful": True,
        "features_checked": len(contribution_map),
        "sentences_scanned": len(sentences),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Convenience: run both validations together
# ---------------------------------------------------------------------------

def validate_prediction_shap(
    model: XGBClassifier,
    feature_frame: "pd.DataFrame",
    predicted_class: int,
    predicted_category: str,
    class_probabilities: Mapping[str, float],
    shap_contributions: Sequence[Mapping[str, Any]],
    shap_base_value: float,
    agent_response: str | None = None,
) -> dict[str, Any]:
    """Run the full SHAP validation pipeline.

    Always validates mathematical integrity.  If ``agent_response`` is
    supplied, also validates agent fidelity.

    Returns a combined result dict.  Raises ``ShapValidationError`` or
    ``AgentShapFidelityError`` on failure.
    """
    integrity_result = validate_shap_integrity(
        model=model,
        feature_frame=feature_frame,
        predicted_class=predicted_class,
        shap_contributions=shap_contributions,
        shap_base_value=shap_base_value,
        class_probabilities=class_probabilities,
        predicted_category=predicted_category,
    )

    fidelity_result = None
    if agent_response is not None:
        fidelity_result = validate_agent_shap_fidelity(
            agent_response=agent_response,
            predicted_category=predicted_category,
            class_probabilities=class_probabilities,
            shap_contributions=shap_contributions,
        )

    return {
        "integrity": integrity_result,
        "agent_fidelity": fidelity_result,
    }


if __name__ == "__main__":
    print(f"Project root resolved to: {PROJECT_ROOT}")
    print(f"Features: {FEATURES}")
    print(f"Classes: {CLASS_NAMES}")
    print("SHAP validation module loaded and imports verified successfully.")
