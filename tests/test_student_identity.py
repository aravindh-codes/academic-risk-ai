"""Tests for synthetic identity generation and model-feature separation."""

import hashlib
import unittest

import pandas as pd

from src.generate_data import generate_dataset
from src.student_identity import generate_student_identities
from src.train_model import FEATURE_COLUMNS, load_data


class StudentIdentityTests(unittest.TestCase):
    def test_identity_generation_is_repeatable_unique_and_balanced(self) -> None:
        first = generate_student_identities(1500)
        second = generate_student_identities(1500)

        self.assertEqual(first, second)
        self.assertEqual(
            [identity["student_code"] for identity in first],
            [f"STU2026{number:04d}" for number in range(1, 1501)],
        )
        self.assertEqual(
            len({identity["full_name"] for identity in first}),
            1500,
        )
        self.assertEqual(
            pd.Series([identity["gender"] for identity in first]).value_counts().to_dict(),
            {"Female": 750, "Male": 750},
        )

    def test_academic_data_is_unchanged_and_identity_is_not_a_model_feature(
        self,
    ) -> None:
        dataset = generate_dataset()
        academic_columns = [
            "attendance",
            "internal_marks",
            "assignment_completion",
            "study_hours",
            "previous_gpa",
            "class_participation",
            "missed_deadlines",
            "academic_risk",
            "group",
        ]
        academic_digest = hashlib.sha256(
            dataset[academic_columns].to_csv(index=False).encode("utf-8")
        ).hexdigest()

        self.assertEqual(len(dataset), 1500)
        self.assertEqual(
            academic_digest,
            "d2f87c0b838d21f730dae23874a89a87e8fba690b026f7244602295948926687",
        )
        self.assertEqual(list(dataset.columns[-3:]), ["student_code", "full_name", "gender"])
        self.assertEqual(set(load_data()[0].columns), set(FEATURE_COLUMNS))
        self.assertEqual(len(load_data()[0].columns), 7)


if __name__ == "__main__":
    unittest.main()
