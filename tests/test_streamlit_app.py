"""Headless multipage and assessment-flow tests without MySQL writes."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = PROJECT_ROOT / "app.py"
NO_DATABASE = (False, "Isolated UI test; MySQL persistence is disabled.")


class StreamlitApplicationTests(unittest.TestCase):
    def test_all_navigation_pages_render(self) -> None:
        with patch("src.ui_pages.common.get_database_state", return_value=NO_DATABASE):
            app = AppTest.from_file(str(ENTRYPOINT), default_timeout=120).run()
            self.assertFalse(app.exception, [item.message for item in app.exception])
            for page in (
                "src/ui_pages/assessment.py",
                "src/ui_pages/ai_explanation.py",
                "src/ui_pages/prediction_history.py",
                "src/ui_pages/model_insights.py",
                "src/ui_pages/responsible_ai.py",
                "src/ui_pages/about.py",
            ):
                with self.subTest(page=page):
                    app.switch_page(page).run(timeout=120)
                    self.assertFalse(
                        app.exception,
                        [item.message for item in app.exception],
                    )

    def test_manual_assessment_and_context_isolation(self) -> None:
        with patch("src.ui_pages.common.get_database_state", return_value=NO_DATABASE):
            app = AppTest.from_file(str(ENTRYPOINT), default_timeout=120).run()
            app.switch_page("src/ui_pages/assessment.py").run(timeout=120)
            self.assertFalse(app.exception, [item.message for item in app.exception])

            app.form_submit_button[0].click().run(timeout=120)
            self.assertFalse(app.exception, [item.message for item in app.exception])
            first = app.session_state["active_assessment"]
            self.assertIsNone(first["prediction_id"])
            self.assertEqual(len(first["shap_contributions"]), 7)
            self.assertAlmostEqual(sum(first["class_probabilities"].values()), 1.0)
            self.assertAlmostEqual(
                first["shap_base_value"]
                + sum(
                    item["shap_contribution"]
                    for item in first["shap_contributions"]
                ),
                first["shap_model_output"],
                delta=0.001,
            )

            app.session_state["assistant_messages"] = [
                {"role": "user", "content": "Previous student's question"},
                {"role": "assistant", "content": "Previous student's answer"},
            ]
            app.get_by_key("manual_attendance").set_value(78.5)
            app.form_submit_button[0].click().run(timeout=120)
            self.assertFalse(app.exception, [item.message for item in app.exception])
            second = app.session_state["active_assessment"]
            self.assertNotEqual(first["context_id"], second["context_id"])
            self.assertEqual(app.session_state["assistant_messages"], [])

    def test_incomplete_stored_record_is_blocked_with_clear_message(self) -> None:
        student = {
            "student_id": 991001,
            "source_record_id": "synthetic_missing_feature",
            "attendance": None,
            "internal_marks": 70.0,
            "assignment_completion": 75.0,
            "study_hours": 4.0,
            "previous_gpa": 2.7,
            "class_participation": 5.0,
            "missed_deadlines": 2.0,
        }
        with (
            patch("src.ui_pages.common.get_database_state", return_value=(True, "")),
            patch("src.ui_pages.common.load_students", return_value=[student]),
            patch(
                "src.ui_pages.common.load_dashboard_summary",
                return_value={
                    "student_count": 1,
                    "assessment_count": 0,
                    "risk_distribution": {},
                    "recent_assessments": [],
                },
            ),
        ):
            app = AppTest.from_file(str(ENTRYPOINT), default_timeout=120).run()
            app.switch_page("src/ui_pages/assessment.py").run(timeout=120)
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertTrue(
            any("No imputation is implemented" in item.value for item in app.warning)
        )

    def test_selected_identity_is_shown_with_assessment(self) -> None:
        student = {
            "student_id": 991002,
            "source_record_id": "dataset_0001",
            "student_code": "STU20260002",
            "full_name": "Aarohi Sharma",
            "gender": "Female",
            "attendance": 78.0,
            "internal_marks": 70.0,
            "assignment_completion": 75.0,
            "study_hours": 4.0,
            "previous_gpa": 2.7,
            "class_participation": 5.0,
            "missed_deadlines": 2.0,
        }
        other_student = {
            **student,
            "student_id": 991003,
            "student_code": "STU20260003",
            "full_name": "Rohan Mehta",
            "attendance": 63.0,
            "internal_marks": 58.0,
        }
        with (
            patch("src.ui_pages.common.get_database_state", return_value=(True, "")),
            patch(
                "src.ui_pages.common.load_students",
                return_value=[student, other_student],
            ),
            patch(
                "src.ui_pages.common.load_dashboard_summary",
                return_value={
                    "student_count": 2,
                    "assessment_count": 0,
                    "risk_distribution": {},
                    "recent_assessments": [],
                },
            ),
            patch(
                "src.database.get_student_identity",
                return_value={
                    "student_code": "STU20260003",
                    "full_name": "Rohan Mehta",
                    "gender": "Male",
                },
            ),
            patch("src.database.save_prediction", return_value=44) as save_prediction,
            patch("src.database.save_shap_contributions", return_value=55) as save_shap,
        ):
            app = AppTest.from_file(str(ENTRYPOINT), default_timeout=120).run()
            app.switch_page("src/ui_pages/assessment.py").run(timeout=120)
            self.assertFalse(app.exception, [item.message for item in app.exception])
            options = app.get_by_key("selected_student_record").options
            self.assertTrue(any("Aarohi Sharma" in option for option in options))
            self.assertTrue(any("STU20260003" in option for option in options))
            app.get_by_key("selected_student_record").select(991003).run(timeout=120)
            self.assertTrue(any("Rohan Mehta" in item.value for item in app.caption))
            app.get_by_key("stored_predict").click().run(timeout=120)

        self.assertFalse(app.exception, [item.message for item in app.exception])
        rendered_markdown = "\n".join(item.value for item in app.markdown)
        self.assertIn("Rohan Mehta", rendered_markdown)
        self.assertIn("STU20260003", rendered_markdown)
        self.assertTrue(save_prediction.called)
        self.assertEqual(save_prediction.call_args.args[0], other_student["student_id"])
        self.assertEqual(len(save_shap.call_args.args[1]), 7)
        result = app.session_state["active_assessment"]
        self.assertEqual(
            result["student_identity"],
            {"student_code": "STU20260003", "full_name": "Rohan Mehta"},
        )
        self.assertEqual(
            result["feature_values"]["attendance"],
            other_student["attendance"],
        )


if __name__ == "__main__":
    unittest.main()
