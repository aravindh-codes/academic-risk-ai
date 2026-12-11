"""Contract tests for topical project-knowledge retrieval."""

import json
import unittest
from pathlib import Path

from src.knowledge_base import retrieve_knowledge


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTION_SET_PATH = PROJECT_ROOT / "tests" / "assistant_question_set.json"


class ProjectKnowledgeTests(unittest.TestCase):
    def test_question_suite_covers_requested_topics(self) -> None:
        cases = json.loads(QUESTION_SET_PATH.read_text(encoding="utf-8"))
        categories = {case["category"] for case in cases}
        self.assertGreaterEqual(len(cases), 20)
        self.assertTrue(
            {
                "prediction",
                "shap",
                "academic_support",
                "model",
                "responsible_ai",
                "conversation",
            }.issubset(categories)
        )

    def test_question_suite_retrieves_expected_project_sections(self) -> None:
        cases = json.loads(QUESTION_SET_PATH.read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(question=case["id"]):
                retrieval_query = case["question"]
                if "follow_up_to" in case:
                    prior = next(
                        candidate
                        for candidate in cases
                        if candidate["id"] == case["follow_up_to"]
                    )
                    retrieval_query = (
                        prior["question"] + " " + retrieval_query
                    )
                sections = retrieve_knowledge(retrieval_query, limit=3)
                self.assertIn(
                    case["expected_section"],
                    {section["id"] for section in sections},
                )

    def test_retrieval_is_bounded_and_rejects_empty_questions(self) -> None:
        sections = retrieve_knowledge(
            "How was this XGBoost model trained?",
            limit=2,
            max_characters=700,
        )
        self.assertLessEqual(len(sections), 2)
        self.assertLessEqual(
            sum(
                sum(len(value) for value in section.values())
                for section in sections
            ),
            700,
        )
        with self.assertRaises(ValueError):
            retrieve_knowledge(" ")


if __name__ == "__main__":
    unittest.main()
