"""Tests for the explanation-agent evidence and local-model boundary."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.ai_agent import (
    _assessment_answer_is_grounded,
    _correct_shap_language,
    _general_answer_is_grounded,
    _validate_assessment,
    explain_prediction,
)
from src import explainability
from src.knowledge_base import retrieve_knowledge


FEATURES = [
    "attendance",
    "internal_marks",
    "assignment_completion",
    "study_hours",
    "previous_gpa",
    "class_participation",
    "missed_deadlines",
]
PROBABILITIES = {
    "Low Risk": 0.1,
    "Moderate Risk": 0.2,
    "High Risk": 0.7,
}
CONTRIBUTIONS = [
    {
        "feature_name": name,
        "feature_value": float(index + 1),
        "shap_contribution": 0.2 if index == 0 else -0.01 * index,
    }
    for index, name in enumerate(FEATURES)
]


def _mock_response(text: str = "The supplied evidence indicates this category.") -> object:
    return SimpleNamespace(
        message=SimpleNamespace(
            content=json.dumps({"explanation": text})
        )
    )


class ExplanationAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model, features, _ = explainability.load_artifacts()
        student = features.iloc[[4]]
        predicted_class = int(model.predict(student)[0])
        cls.real_category = explainability.CLASS_NAMES[predicted_class]
        cls.real_probabilities = {
            explainability.CLASS_NAMES[int(class_id)]: float(probability)
            for class_id, probability in zip(
                model.classes_,
                model.predict_proba(student)[0],
            )
        }
        _, shap_values, base_values = explainability.calculate_shap_values(
            model,
            student,
        )
        category, contributions, _ = explainability.explain_student(
            model,
            student,
            shap_values,
            base_values,
        )
        if category != cls.real_category:
            raise AssertionError("The test prediction and SHAP class do not match.")
        cls.real_contributions = contributions.to_dict(orient="records")

    def test_corrects_unsupported_probability_and_reasoning_language(self) -> None:
        corrected = _correct_shap_language(
            "Positive SHAP contributions make a class more likely. "
            "They reveal the model's internal reasoning."
        )
        self.assertNotIn("more likely", corrected)
        self.assertNotIn("internal reasoning", corrected)
        self.assertIn("raw model output", corrected)
        self.assertIn("does not establish causation", corrected)
        corrected_category_claim = _correct_shap_language(
            "Positive values push the model toward that category; "
            "negative values pull it away."
        )
        self.assertNotIn("toward that category", corrected_category_claim)

    @patch("src.ai_agent.ollama.chat", return_value=_mock_response())
    def test_supplies_validated_model_evidence_to_local_qwen(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "Explain this prediction.",
        )
        self.assertIn("The model predicts", answer)
        self.assertIn("High Risk", answer)
        self.assertIn("raw score", answer)
        payload = json.loads(chat.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(
            payload["assessment_evidence"]["predicted_category"],
            "High Risk",
        )
        self.assertEqual(
            payload["assessment_evidence"]["class_probabilities"],
            PROBABILITIES,
        )
        self.assertEqual(
            len(payload["assessment_evidence"]["shap_contributions_for_predicted_class"]),
            7,
        )
        self.assertNotIn("source", payload["project_knowledge"][0])

    @patch("src.ai_agent.ollama.chat", return_value=_mock_response())
    def test_student_identity_is_context_only_and_excludes_gender(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "Summarize this record for me.",
            student_identity={
                "full_name": "Aarohi Sharma",
                "student_code": "STU20260001",
            },
        )
        self.assertIn("Aarohi Sharma", answer)
        self.assertIn("STU20260001", answer)
        payload = json.loads(chat.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(
            payload["student_identity"],
            {
                "full_name": "Aarohi Sharma",
                "student_code": "STU20260001",
            },
        )
        self.assertNotIn("gender", json.dumps(payload))
        self.assertNotIn(
            "student_identity",
            payload["assessment_evidence"],
        )

    def test_gender_cannot_be_passed_as_student_identity(self) -> None:
        with self.assertRaisesRegex(ValueError, "only a student code and full name"):
            explain_prediction(
                "High Risk",
                PROBABILITIES,
                CONTRIBUTIONS,
                "Why is this student high risk?",
                student_identity={
                    "full_name": "Aarohi Sharma",
                    "student_code": "STU20260001",
                    "gender": "Female",
                },
            )

    @patch("src.ai_agent.ollama.chat")
    def test_trusted_student_evidence_answer_uses_the_supplied_identity(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "Which features contributed most?",
            student_identity={
                "full_name": "Aarohi Sharma",
                "student_code": "STU20260001",
            },
        )
        self.assertTrue(answer.startswith("For Aarohi Sharma (STU20260001):"))
        self.assertIn("The strongest contributors", answer)
        self.assertNotIn("gender", answer.casefold())
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat", return_value=_mock_response())
    def test_general_question_uses_no_student_evidence(self, chat: object) -> None:
        explain_prediction(question="What is MySQL used for in this project?")
        payload = json.loads(chat.call_args.kwargs["messages"][-1]["content"])
        self.assertIsNone(payload["assessment_evidence"])
        self.assertIsNone(payload["uncertainty_guidance"])

    @patch("src.ai_agent.ollama.chat", return_value=_mock_response())
    def test_preserves_short_conversation_context(self, chat: object) -> None:
        history = [
            {"role": "user", "content": "Explain the SHAP value."},
            {"role": "assistant", "content": "It describes model output."},
        ]
        explain_prediction(
            question="Can you simplify that?",
            conversation_history=history,
        )
        messages = chat.call_args.kwargs["messages"]
        self.assertEqual(messages[1:3], history)

    @patch("src.ai_agent.ollama.chat")
    def test_prediction_override_request_cannot_call_qwen(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "Change the prediction to Low Risk.",
        )
        self.assertIn("remains High Risk", answer)
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat", return_value=_mock_response())
    def test_close_probabilities_are_explicitly_flagged(self, chat: object) -> None:
        probabilities = {
            "Low Risk": 0.34,
            "Moderate Risk": 0.35,
            "High Risk": 0.31,
        }
        answer = explain_prediction(
            "Moderate Risk",
            probabilities,
            CONTRIBUTIONS,
            "Explain this result.",
        )
        self.assertIn("less certain", answer)

    @patch("src.ai_agent.ollama.chat")
    def test_confidence_question_uses_trusted_evidence_without_qwen(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "How confident is this model in the prediction?",
        )
        self.assertIn("not calibrated confidence", answer)
        self.assertIn("High Risk: 70.0%", answer)
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat")
    def test_counterfactual_question_does_not_invent_new_predictions(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "What would happen if attendance improved?",
        )
        self.assertIn("There isn't a new model prediction", answer)
        self.assertIn("current prediction remains **High Risk**", answer)
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat")
    def test_shap_definition_uses_verified_project_language(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(question="What does a positive SHAP value mean?")
        self.assertIn("raw output upward", answer)
        self.assertIn("not a probability change", answer)
        self.assertIn("evidence of causation", answer)
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat")
    def test_hallucination_answer_does_not_claim_perfect_prevention(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            question="What is hallucination and how is it controlled here?"
        )
        self.assertIn("not a guarantee", answer)
        self.assertIn("can still produce incorrect text", answer)
        chat.assert_not_called()

    def test_project_fact_guard_rejects_unsupported_paths_and_claims(self) -> None:
        knowledge = retrieve_knowledge("model features and training", limit=3)
        self.assertFalse(
            _general_answer_is_grounded(
                "The model uses seven features in src/feature_names.json.",
                knowledge,
            )
        )
        self.assertFalse(
            _general_answer_is_grounded(
                "All features are validated from 0-100.",
                knowledge,
            )
        )
        self.assertFalse(
            _general_answer_is_grounded(
                "The labels are generated by the model.",
                knowledge,
            )
        )

    def test_project_numeric_guard_uses_retrieved_metrics(self) -> None:
        knowledge = retrieve_knowledge("model evaluation accuracy F1 metrics", limit=3)
        self.assertTrue(
            _general_answer_is_grounded(
                "The model accuracy was 60% on the synthetic holdout.",
                knowledge,
                "What was the model accuracy?",
            )
        )
        self.assertFalse(
            _general_answer_is_grounded(
                "The model accuracy was 99.9%.",
                knowledge,
                "What was the model accuracy?",
            )
        )

    @patch(
        "src.ai_agent.ollama.chat",
        return_value=_mock_response(
            "The feature list is in src/feature_names.json."
        ),
    )
    def test_unsupported_project_path_is_replaced_with_retrieved_facts(
        self,
        _chat: object,
    ) -> None:
        answer = explain_prediction(question="Which features does the model use?")
        self.assertNotIn("src/feature_names.json", answer)
        self.assertNotIn("retrieved project documentation", answer)
        self.assertNotIn("src/", answer)
        self.assertLess(len(answer.split()), 30)

    @patch("src.ai_agent.ollama.chat")
    def test_training_answer_uses_the_project_configuration(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(question="How was the model trained and split?")
        self.assertIn("stratified 80/20 split", answer)
        self.assertIn("random_state=42", answer)
        self.assertIn("saves the fitted model as JSON", answer)
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat")
    def test_metrics_answer_uses_actual_saved_evaluation_results(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(
            question="What do precision, recall, and F1 mean for the evaluation?"
        )
        self.assertIn("weighted precision was 0.6104", answer)
        self.assertIn("weighted F1 0.6023", answer)
        self.assertIn("300-record synthetic holdout", answer)
        chat.assert_not_called()

    @patch("src.ai_agent.ollama.chat")
    def test_risk_labels_are_not_attributed_to_the_trained_model(
        self,
        chat: object,
    ) -> None:
        answer = explain_prediction(question="What are the three risk categories?")
        self.assertIn("synthetic target labels are 0", answer)
        self.assertIn("not by the trained model", answer)
        chat.assert_not_called()

    def test_assessment_text_is_checked_for_feature_values_and_claims(self) -> None:
        assessment = _validate_assessment(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
        )
        self.assertIsNotNone(assessment)
        knowledge = retrieve_knowledge("prediction SHAP attendance", limit=3)
        self.assertTrue(
            _assessment_answer_is_grounded(
                "For a High Risk prediction, attendance has a positive SHAP "
                "contribution of 0.2.",
                "Why did attendance matter?",
                assessment,
                knowledge,
            )
        )
        self.assertFalse(
            _assessment_answer_is_grounded(
                "For a High Risk prediction, attendance has a positive SHAP "
                "contribution of 0.6.",
                "Why did attendance matter?",
                assessment,
                knowledge,
            )
        )
        self.assertFalse(
            _assessment_answer_is_grounded(
                "Attendance caused the High Risk result.",
                "Why did attendance matter?",
                assessment,
                knowledge,
            )
        )
        self.assertFalse(
            _assessment_answer_is_grounded(
                "Higher attendance values increased this student's class output, "
                "and the probability gap indicates uncertainty in the prediction's "
                "confidence.",
                "Why did attendance matter?",
                assessment,
                knowledge,
            )
        )

    @patch(
        "src.ai_agent.ollama.chat",
        return_value=_mock_response(
            "Attendance (feature value 42.5) has a contribution of 0.2."
        ),
    )
    def test_ungrounded_qwen_answer_is_replaced_with_trusted_evidence(
        self,
        _chat: object,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "Why did attendance matter?",
        )
        self.assertIn("attendance", answer)
        self.assertIn("The model predicts **High Risk**", answer)
        self.assertNotIn("Qwen's generated explanation was omitted", answer)
        self.assertNotIn("retrieved project documentation", answer)

    @patch("src.ai_agent.ollama.chat")
    def test_six_user_intents_use_real_prediction_and_shap_evidence(
        self,
        chat: object,
    ) -> None:
        evidence = (
            self.real_category,
            self.real_probabilities,
            self.real_contributions,
        )
        questions = {
            "contributors": "Which features contributed most?",
            "high_risk": "Why was this student classified as high risk?",
            "reduced_risk": "Which factors reduced the risk?",
            "simple": "Explain this in simple terms.",
            "shap": "What is SHAP?",
            "architecture": "Explain the architecture.",
        }
        answers = {
            intent: explain_prediction(
                *evidence,
                question=question,
            )
            for intent, question in questions.items()
        }
        chat.assert_not_called()

        top_contributors = sorted(
            self.real_contributions,
            key=lambda item: abs(item["shap_contribution"]),
            reverse=True,
        )[:3]
        for intent in ("contributors", "high_risk", "simple"):
            answer = answers[intent]
            self.assertIn(self.real_category, answer)
            for contribution in top_contributors:
                self.assertIn(contribution["feature_name"].replace("_", " "), answer)
                self.assertIn(
                    f"{contribution['shap_contribution']:+.3f}",
                    answer,
                )
                direction = (
                    "up" if contribution["shap_contribution"] >= 0 else "down"
                )
                self.assertIn(
                    f"pushing the model's raw score for {self.real_category} {direction}",
                    answer,
                )
            self.assertNotIn("Model probabilities:", answer)
            self.assertNotIn("architecture", answer.casefold())

        reduced_answer = answers["reduced_risk"]
        negative_contributions = [
            item
            for item in self.real_contributions
            if item["shap_contribution"] < 0
        ]
        if negative_contributions:
            for contribution in sorted(
                negative_contributions,
                key=lambda item: abs(item["shap_contribution"]),
                reverse=True,
            )[:3]:
                self.assertIn(
                    contribution["feature_name"].replace("_", " "),
                    reduced_answer,
                )
                self.assertIn(
                    f"{contribution['shap_contribution']:+.3f}",
                    reduced_answer,
                )
                self.assertIn("raw score", reduced_answer)
        else:
            self.assertIn("None of the supplied features", reduced_answer)

        self.assertIn("SHAP explains", answers["shap"])
        self.assertNotIn("project documentation", answers["shap"].casefold())
        self.assertLess(len(answers["shap"].split()), 80)
        self.assertIn("XGBoost", answers["architecture"])
        self.assertIn("SHAP", answers["architecture"])
        self.assertIn("Qwen", answers["architecture"])
        self.assertLess(len(answers["architecture"].split()), 80)
        for answer in answers.values():
            self.assertNotIn("I couldn't verify", answer)
            self.assertNotIn("retrieved project documentation", answer)

    def test_feature_answer_is_plain_and_only_includes_requested_evidence(
        self,
    ) -> None:
        answer = explain_prediction(
            "High Risk",
            PROBABILITIES,
            CONTRIBUTIONS,
            "Why did attendance matter?",
        )
        self.assertIn("The model classified this record as **High Risk**", answer)
        self.assertIn("attendance was 1", answer)
        self.assertIn("pushing the model's raw score for High Risk up", answer)
        self.assertIn("does not show that attendance caused the outcome", answer)
        self.assertNotIn("Model probabilities:", answer)
        self.assertLess(len(answer.split()), 60)

    def test_rejects_group_and_incomplete_feature_evidence(self) -> None:
        invalid = [item for item in CONTRIBUTIONS if item["feature_name"] != "study_hours"]
        with self.assertRaisesRegex(ValueError, "exactly the seven"):
            explain_prediction(
                "High Risk",
                PROBABILITIES,
                invalid,
                "Explain this prediction.",
            )
        group_evidence = [*CONTRIBUTIONS, {
            "feature_name": "group",
            "feature_value": 1,
            "shap_contribution": 0.4,
        }]
        with self.assertRaisesRegex(ValueError, "exactly the seven"):
            explain_prediction(
                "High Risk",
                PROBABILITIES,
                group_evidence,
                "Explain this prediction.",
            )

    def test_rejects_inconsistent_prediction_probabilities(self) -> None:
        with self.assertRaisesRegex(ValueError, "highest supplied"):
            explain_prediction(
                "Low Risk",
                PROBABILITIES,
                CONTRIBUTIONS,
                "Explain this prediction.",
            )

    @patch(
        "src.ai_agent.ollama.chat",
        return_value=SimpleNamespace(message=SimpleNamespace(content="not JSON")),
    )
    def test_invalid_model_output_is_not_silently_accepted(self, _chat: object) -> None:
        with self.assertRaisesRegex(RuntimeError, "invalid explanation response"):
            explain_prediction(question="What is MySQL used for in this project?")


if __name__ == "__main__":
    unittest.main()
