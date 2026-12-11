"""Generate a reproducible synthetic academic risk dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.student_identity import generate_student_identities


RECORD_COUNT = 1500
RANDOM_SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "academic_risk.csv"


def generate_dataset(random_seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create synthetic academic records and separate identity metadata."""
    rng = np.random.default_rng(random_seed)
    academic_standing = rng.normal(loc=0.0, scale=1.0, size=RECORD_COUNT)

    dataset = pd.DataFrame(
        {
            "attendance": np.clip(
                78 + 10 * academic_standing + rng.normal(0, 8, RECORD_COUNT),
                0,
                100,
            ).round(1),
            "internal_marks": np.clip(
                70 + 13 * academic_standing + rng.normal(0, 12, RECORD_COUNT),
                0,
                100,
            ).round(1),
            "assignment_completion": np.clip(
                75 + 12 * academic_standing + rng.normal(0, 13, RECORD_COUNT),
                0,
                100,
            ).round(1),
            "study_hours": np.clip(
                3.8 + 0.9 * academic_standing + rng.normal(0, 0.9, RECORD_COUNT),
                0,
                12,
            ).round(1),
            "previous_gpa": np.clip(
                2.7 + 0.55 * academic_standing + rng.normal(0, 0.55, RECORD_COUNT),
                0,
                4,
            ).round(2),
            "class_participation": np.clip(
                5 + 1.5 * academic_standing + rng.normal(0, 2, RECORD_COUNT),
                0,
                10,
            ).round(1),
            "missed_deadlines": np.clip(
                rng.poisson(
                    np.exp(np.log(2.5) - 0.25 * academic_standing)
                ),
                0,
                10,
            ),
        }
    )

    risk_signal = -academic_standing + rng.normal(0, 0.65, RECORD_COUNT)
    dataset["academic_risk"] = np.select(
        [risk_signal < -0.55, risk_signal > 0.55],
        [0, 2],
        default=1,
    ).astype(int)

    # Keep this group independent of both the features and generated target.
    dataset["group"] = rng.choice(["group_A", "group_B"], size=RECORD_COUNT)
    identities = pd.DataFrame(
        generate_student_identities(RECORD_COUNT, random_seed=random_seed),
        index=dataset.index,
    )
    dataset = pd.concat([dataset, identities], axis=1)
    return dataset


def main() -> None:
    dataset = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUTPUT_PATH, index=False)

    print(f"Dataset shape: {dataset.shape}")
    print("\nFirst five rows:")
    print(dataset.head())
    print("\nMissing values:")
    print(dataset.isnull().sum())
    print("\nTarget distribution:")
    print(dataset["academic_risk"].value_counts().sort_index())


if __name__ == "__main__":
    main()
