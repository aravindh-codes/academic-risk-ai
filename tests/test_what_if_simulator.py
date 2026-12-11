"""Integrity and model-evidence tests for temporary what-if scenarios."""

import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src import explainability, train_model, what_if
from src.ai_agent import _validate_assessment, _validate_scenario_comparison, explain_prediction


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _scenario_payload(
    original: dict[str, object],
    hypothetical: dict[str, object],
) -> dict[str, object]:
    return {
        label: {
            "predicted_category": result["predicted_category"],
            "class_probabilities": result["class_probabilities"],
            "feature_values": result["feature_values"],
            "shap_contributions": result["shap_contributions"],
        }
        for label, result in (
            ("original", original),
            ("hypothetical", hypothetical),
        )
    }


class WhatIfSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.dataset_features, _ = explainability.load_artifacts()
        cls.examples = []
        for index in (4, 17):
            source_frame = cls.dataset_features.iloc[[index]].copy(deep=True)
            original_values = {
                feature: float(source_frame.iloc[0][feature])
                for feature in what_if.FEATURES
            }
            hypothetical_values = what_if.create_hypothetical_values(
                original_values,
                {
                    "attendance": (
                        min(100.0, original_values["attendance"] + 5.0)
                        if original_values["attendance"] < 100.0
                        else 95.0
                    ),
                    "internal_marks": min(
                        100.0,
                        original_values["internal_marks"] + 5.0,
                    ),
                },
            )
            original_result = what_if.evaluate_scenario(
                cls.model,
                what_if.feature_frame_from_values(original_values),
            )
            hypothetical_result = what_if.evaluate_scenario(
                cls.model,
                what_if.feature_frame_from_values(hypothetical_values),
            )
            cls.examples.append(
                (
                    source_frame,
                    original_values,
                    hypothetical_values,
                    original_result,
                    hypothetical_result,
                )
            )

    def test_scenario_changes_are_isolated_and_validated(self) -> None:
        source = self.dataset_features.iloc[[4]].copy(deep=True)
        original = {
            feature: float(source.iloc[0][feature])
            for feature in what_if.FEATURES
        }
        snapshot = source.copy(deep=True)
        scenario = what_if.create_hypothetical_values(
            original,
            {"attendance": min(100.0, original["attendance"] + 1.0)},
        )
        self.assertTrue(source.equals(snapshot))
        self.assertEqual(original, {
            feature: float(snapshot.iloc[0][feature])
            for feature in what_if.FEATURES
        })
        self.assertEqual(
            what_if.create_hypothetical_values(original, {}),
            original,
        )
        self.assertNotEqual(
            what_if.scenario_widget_key(100, "attendance"),
            what_if.scenario_widget_key(101, "attendance"),
        )
        with self.assertRaises(ValueError):
            what_if.create_hypothetical_values(original, {"attendance": 101})
        with self.assertRaises(ValueError):
            what_if.create_hypothetical_values(original, {"gender": 0})

    def test_multiple_scenarios_use_real_model_and_matching_predicted_class_shap(self) -> None:
        model_digest_before = hashlib.sha256(
            train_model.MODEL_PATH.read_bytes()
        ).hexdigest()
        for source_frame, _, hypothetical_values, original, hypothetical in self.examples:
            snapshot = source_frame.copy(deep=True)
            self.assertTrue(source_frame.equals(snapshot))
            self.assertAlmostEqual(sum(original["class_probabilities"].values()), 1.0)
            self.assertAlmostEqual(
                sum(hypothetical["class_probabilities"].values()),
                1.0,
            )
            self.assertEqual(
                original["predicted_category"],
                what_if.CLASS_NAMES[
                    int(self.model.predict(source_frame)[0])
                ],
            )
            scenario_frame = what_if.feature_frame_from_values(hypothetical_values)
            self.assertEqual(
                hypothetical["predicted_category"],
                what_if.CLASS_NAMES[int(self.model.predict(scenario_frame)[0])],
            )
            self.assertEqual(
                len(original["shap_contributions"]),
                len(what_if.FEATURES),
            )
            self.assertEqual(
                len(hypothetical["shap_contributions"]),
                len(what_if.FEATURES),
            )
            self.assertAlmostEqual(
                original["shap_base_value"]
                + sum(
                    item["shap_contribution"]
                    for item in original["shap_contributions"]
                ),
                original["shap_model_output"],
                delta=0.001,
            )
            self.assertAlmostEqual(
                hypothetical["shap_base_value"]
                + sum(
                    item["shap_contribution"]
                    for item in hypothetical["shap_contributions"]
                ),
                hypothetical["shap_model_output"],
                delta=0.001,
            )
            self.assertTrue(source_frame.equals(snapshot))
        self.assertEqual(
            model_digest_before,
            hashlib.sha256(train_model.MODEL_PATH.read_bytes()).hexdigest(),
        )

    def test_qwen_receives_validated_original_and_hypothetical_evidence(self) -> None:
        _, _, _, original, hypothetical = self.examples[0]
        scenario = _scenario_payload(original, hypothetical)
        validated_original = _validate_assessment(
            original["predicted_category"],
            original["class_probabilities"],
            original["shap_contributions"],
        )
        validated = _validate_scenario_comparison(scenario, validated_original)
        self.assertEqual(
            validated["hypothetical"]["class_probabilities"],
            hypothetical["class_probabilities"],
        )

        probability_percentages = [
            probability * 100
            for label in ("original", "hypothetical")
            for probability in validated[label]["class_probabilities"].values()
        ] + [
            abs(change) * 100
            for change in validated["probability_changes"].values()
        ]
        unsupported_percentage = next(
            value
            for value in range(101)
            if all(
                abs(value - expected) > 0.51
                for expected in probability_percentages
            )
        )
        response = SimpleNamespace(
            message=SimpleNamespace(
                content=json.dumps(
                    {
                        "explanation": (
                            f"The original prediction was "
                            f"{original['predicted_category']}; the hypothetical "
                            f"prediction was {hypothetical['predicted_category']}. "
                            f"High Risk probability was {unsupported_percentage}%."
                        )
                    }
                )
            )
        )
        with patch("src.ai_agent.ollama.chat", return_value=response) as chat:
            answer = explain_prediction(
                original["predicted_category"],
                original["class_probabilities"],
                original["shap_contributions"],
                "Compare the original and hypothetical predictions, probabilities, "
                "and SHAP evidence. Did the predicted class change?",
                student_identity={
                    "student_code": "STU20260005",
                    "full_name": "Saanvi Bhatia",
                },
                scenario_comparison=scenario,
            )
        self.assertIn("Saanvi Bhatia", answer)
        self.assertIn("Original prediction:", answer)
        self.assertIn("Class probabilities (original → hypothetical):", answer)
        payload = json.loads(
            chat.call_args.kwargs["messages"][-1]["content"]
        )
        self.assertEqual(
            payload["scenario_comparison"]["original"]["predicted_category"],
            original["predicted_category"],
        )
        self.assertEqual(
            payload["scenario_comparison"]["hypothetical"]["predicted_category"],
            hypothetical["predicted_category"],
        )
        self.assertEqual(
            len(
                payload["scenario_comparison"]["hypothetical"][
                    "shap_contributions_for_predicted_class"
                ]
            ),
            len(what_if.FEATURES),
        )

        mismatched = _scenario_payload(original, hypothetical)
        mismatched["original"]["feature_values"]["attendance"] += 1
        with self.assertRaises(ValueError):
            _validate_scenario_comparison(mismatched, validated_original)

    def test_qwen_comparison_rejects_cross_class_shap_and_confidence_claims(self) -> None:
        original_values = self.examples[0][1]
        hypothetical_values = {
            "attendance": 100.0,
            "internal_marks": 100.0,
            "assignment_completion": 100.0,
            "study_hours": 12.0,
            "previous_gpa": 4.0,
            "class_participation": 10.0,
            "missed_deadlines": 0.0,
        }
        original = what_if.evaluate_scenario(
            self.model,
            what_if.feature_frame_from_values(original_values),
        )
        hypothetical = what_if.evaluate_scenario(
            self.model,
            what_if.feature_frame_from_values(hypothetical_values),
        )
        self.assertNotEqual(
            original["predicted_category"],
            hypothetical["predicted_category"],
        )
        response = SimpleNamespace(
            message=SimpleNamespace(
                content=(
                    '{"explanation":"The original prediction was High Risk and the '
                    'hypothetical prediction was Low Risk. Increasing attendance '
                    'increased positive SHAP contributions to Low Risk and gives '
                    '100% confidence."}'
                )
            )
        )
        with patch("src.ai_agent.ollama.chat", return_value=response):
            answer = explain_prediction(
                original["predicted_category"],
                original["class_probabilities"],
                original["shap_contributions"],
                "Compare the original and hypothetical SHAP results.",
                student_identity={
                    "student_code": "STU20260005",
                    "full_name": "Saanvi Bhatia",
                },
                scenario_comparison=_scenario_payload(original, hypothetical),
            )

        self.assertIn("Original prediction:", answer)
        self.assertIn("Class probabilities (original → hypothetical):", answer)
        self.assertNotIn("increased positive SHAP contributions", answer)
        self.assertNotIn("100% confidence", answer)

    def test_streamlit_simulation_does_not_write_to_mysql(self) -> None:
        student = {
            "student_id": 99001,
            "student_code": "STU20260005",
            "full_name": "Saanvi Bhatia",
            "academic_risk": 2,
            **self.examples[0][1],
        }
        original_snapshot = student.copy()
        no_database = (False, "Isolated simulator UI test.")
        with (
            patch("src.ui_pages.common.get_database_state", return_value=no_database),
            patch("src.ui_pages.common.load_students", return_value=[student]),
            patch("src.database.insert_student_records") as insert_students,
            patch("src.database.save_prediction") as save_prediction,
            patch("src.database.save_shap_contributions") as save_shap,
            patch("src.database.save_explanation") as save_explanation,
        ):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()
            app.switch_page("src/ui_pages/what_if_simulator.py").run(timeout=120)
            self.assertFalse(app.exception, [item.message for item in app.exception])
            hypothetical_values = {
                "attendance": 100.0,
                "internal_marks": 100.0,
                "assignment_completion": 100.0,
                "study_hours": 12.0,
                "previous_gpa": 4.0,
                "class_participation": 10.0,
                "missed_deadlines": 0.0,
            }
            for feature, value in hypothetical_values.items():
                app.get_by_key(
                    what_if.scenario_widget_key(99001, feature)
                ).set_value(value)
            app.form_submit_button[0].click().run(timeout=120)
            self.assertFalse(app.exception, [item.message for item in app.exception])
            simulation = app.session_state["active_what_if_simulation"]
            expected = what_if.evaluate_scenario(
                self.model,
                what_if.feature_frame_from_values(hypothetical_values),
            )

        self.assertEqual(student, original_snapshot)
        self.assertEqual(simulation["student_id"], student["student_id"])
        self.assertEqual(
            simulation["hypothetical"]["feature_values"]["attendance"],
            hypothetical_values["attendance"],
        )
        self.assertEqual(
            simulation["hypothetical"]["predicted_category"],
            expected["predicted_category"],
        )
        self.assertEqual(
            simulation["hypothetical"]["class_probabilities"],
            expected["class_probabilities"],
        )
        self.assertEqual(
            simulation["hypothetical"]["shap_contributions"],
            expected["shap_contributions"],
        )
        self.assertFalse(insert_students.called)
        self.assertFalse(save_prediction.called)
        self.assertFalse(save_shap.called)
        self.assertFalse(save_explanation.called)


if __name__ == "__main__":
    unittest.main()
