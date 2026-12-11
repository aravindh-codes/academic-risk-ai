"""Run the curated explanation-agent suite against real saved-model evidence."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import DMatrix

from src import ai_agent, explainability, train_model
from src.knowledge_base import retrieve_knowledge


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTION_SET_PATH = PROJECT_ROOT / "tests" / "assistant_question_set.json"
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "assistant_question_results.json"
ASSESSMENT_CASES = {
    "prediction-high-risk": "High Risk",
    "prediction-moderate-risk": "Moderate Risk",
    "prediction-largest-feature": "High Risk",
    "prediction-attendance": "High Risk",
    "prediction-counterfactual": "High Risk",
    "prediction-similar-marks": "High Risk",
    "prediction-contribution-direction": "High Risk",
    "prediction-confidence": "High Risk",
}
DETERMINISTIC_CASES = {
    "prediction-counterfactual",
    "prediction-similar-marks",
    "prediction-confidence",
    "conversation-typo",
    "shap-simple",
    "shap-positive",
    "shap-global-vs-local",
    "shap-causality",
    "shap-waterfall",
    "shap-interactions",
    "model-xgboost",
    "model-training",
    "model-selection-rationale",
    "model-classes",
    "model-metrics",
    "model-confusion-matrix",
    "responsible-hallucination",
}


def _representative_assessments() -> dict[str, dict[str, Any]]:
    """Choose one real synthetic example predicted into each available class."""
    dataset = pd.read_csv(train_model.DATA_PATH)
    features = dataset[train_model.FEATURE_COLUMNS]
    model = train_model.XGBClassifier()
    model.load_model(train_model.MODEL_PATH)
    predictions = model.predict(features)
    available: dict[str, dict[str, Any]] = {}
    for row_index, predicted_class in enumerate(predictions):
        category = train_model.CLASS_NAMES[int(predicted_class)]
        if category in available:
            continue
        row = features.iloc[[row_index]]
        probabilities = model.predict_proba(row)[0]
        class_probabilities = {
            train_model.CLASS_NAMES[int(class_id)]: float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        }
        _, values, bases = explainability.calculate_shap_values(model, row)
        shap_category, contributions, student_explanation = (
            explainability.explain_student(model, row, values, bases)
        )
        if shap_category != category:
            raise RuntimeError("SHAP returned a different category than XGBoost.")
        base_value = float(np.asarray(student_explanation.base_values).item())
        class_output = float(
            model.get_booster()
            .predict(DMatrix(row), output_margin=True)
            .reshape(1, -1)[0, int(predicted_class)]
        )
        shap_output = base_value + float(contributions["shap_contribution"].sum())
        if abs(shap_output - class_output) > 1e-3:
            raise RuntimeError("Representative SHAP values failed the additivity check.")
        available[category] = {
            "row_index": int(row_index),
            "predicted_category": category,
            "class_probabilities": class_probabilities,
            "shap_contributions": contributions.to_dict(orient="records"),
        }
        if len(available) == len(train_model.CLASS_NAMES):
            break
    missing = set(train_model.CLASS_NAMES) - set(available)
    if missing:
        raise ValueError(
            "The saved model did not predict these classes in the supplied "
            f"synthetic dataset: {', '.join(sorted(missing))}."
        )
    return available


def run_question_suite() -> dict[str, Any]:
    """Generate answers for every question using the local Ollama model only."""
    if not ai_agent.check_model_available():
        raise ai_agent.OllamaConnectionError(
            f"{ai_agent.MODEL_NAME} is not installed in the local Ollama service."
        )
    cases = json.loads(QUESTION_SET_PATH.read_text(encoding="utf-8"))
    assessments = _representative_assessments()
    results_by_id: dict[str, dict[str, Any]] = {}
    result_cases: list[dict[str, Any]] = []

    for index, case in enumerate(cases, start=1):
        print(f"Running {index}/{len(cases)}: {case['id']}", flush=True)
        previous = results_by_id.get(case.get("follow_up_to"))
        history = (
            [
                {"role": "user", "content": previous["question"]},
                {"role": "assistant", "content": previous["answer"]},
            ]
            if previous
            else []
        )
        retrieved = retrieve_knowledge(
            " ".join(
                [*(message["content"] for message in history), case["question"]]
            ),
            limit=3,
            max_characters=2600,
        )
        category = ASSESSMENT_CASES.get(case["id"])
        assessment = assessments.get(category) if category else None
        if assessment:
            answer = ai_agent.explain_prediction(
                assessment["predicted_category"],
                assessment["class_probabilities"],
                assessment["shap_contributions"],
                case["question"],
                conversation_history=history,
            )
        else:
            answer = ai_agent.explain_prediction(
                question=case["question"],
                conversation_history=history,
            )
        if case["id"] in DETERMINISTIC_CASES:
            response_source = "trusted deterministic response"
        elif (
            "Qwen's generated explanation was omitted" in answer
            or "I couldn't verify all details in the generated response" in answer
        ):
            response_source = "trusted evidence fallback after Qwen validation"
        else:
            response_source = "local Qwen response"
        result = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_knowledge_section": case["expected_section"],
            "retrieved_knowledge_sections": [
                section["id"] for section in retrieved
            ],
            "conversation_context": [
                message["role"] for message in history
            ],
            "assessment_row_index": (
                assessment["row_index"] if assessment else None
            ),
            "assessment_category": (
                assessment["predicted_category"] if assessment else None
            ),
            "response_source": response_source,
            "answer": answer,
        }
        results_by_id[case["id"]] = result
        result_cases.append(result)

    output = {
        "evaluation_type": "local_explanation_agent_question_suite",
        "model": ai_agent.MODEL_NAME,
        "assessment_evidence": (
            "Actual predictions and SHAP values from the saved model on the "
            "checked-in synthetic dataset; no records were written to MySQL."
        ),
        "question_count": len(result_cases),
        "questions": result_cases,
        "review_note": (
            "Qwen responses and trusted deterministic responses are distinguished "
            "per case. Responses are not an automated correctness score. "
            "Review them for factual correctness, evidence grounding, unsupported "
            "claims, relevance, clarity, completeness, and consistency."
        ),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    results = run_question_suite()
    print(f"Generated {results['question_count']} local Qwen answers.")
    print(f"Results saved to: {OUTPUT_PATH}")
