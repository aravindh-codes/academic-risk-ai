# Model card: synthetic academic-risk classifier

## Summary

This prototype uses an XGBoost multiclass classifier to map seven synthetic academic features to three synthetic risk labels. It is a teaching/research artifact, not a validated student-risk instrument.

## Data and labels

`data/academic_risk.csv` contains 1,500 procedurally generated records (NumPy seed 42), with no real student data or external dataset. Names, student IDs, and gender labels are independently generated synthetic identity metadata and are not model evidence. The label `academic_risk` is generated from a noisy latent synthetic signal: 0 Low Risk, 1 Moderate Risk, 2 High Risk. `group` is independently sampled and excluded from training.

## Inputs and training

Ordered inputs: `attendance`, `internal_marks`, `assignment_completion`, `study_hours`, `previous_gpa`, `class_participation`, `missed_deadlines`.

The saved estimator was fit on a stratified 80% training split (`random_state=42`; 1,200 records); the 300-record holdout was used for reported metrics. `XGBClassifier` settings: objective `multi:softprob`, `num_class=3`, `eval_metric=mlogloss`, 200 estimators, max depth 4, learning rate 0.1, seed 42, `n_jobs=-1`, and histogram tree method. The Streamlit app loads the saved JSON model; it does not retrain.

## Held-out results

Reproduced from the saved model and original split by `src/evaluate_model.py`; machine-readable results are in `evaluation/evaluation_results.json`.

| Metric | Result |
|---|---:|
| Accuracy | 0.6000 |
| Weighted precision | 0.6104 |
| Weighted recall | 0.6000 |
| Weighted F1 | 0.6023 |

Per-class F1: Low 0.6082 (n=94), Moderate 0.5286 (n=105), High 0.6733 (n=101). Confusion matrix (actual rows, predicted columns in Low/Moderate/High order): `[[52,35,7],[19,60,26],[6,27,68]]`.

## Explanations

SHAP TreeExplainer calculates multiclass contributions for the fitted estimator. A contribution is relative to the expected model output for its class; it is not a probability delta, causal effect, or guarantee that changing a feature will change the outcome.

## Subgroup diagnostics

The `group_A`/`group_B` values are synthetic. On the held-out split (n=153 and n=147), absolute accuracy, predicted-high-rate, and high-risk-recall gaps were 0.0373, 0.0199, and 0.0797 respectively. These one-split descriptive statistics are not a fairness certification, and no fairness threshold is defined.

## Limitations and prohibited uses

No external validation, repeated cross-validation, confidence intervals, calibration evaluation, causal evaluation, real-student fairness evaluation, or educational outcome study has been performed. Synthetic results do not establish real-world performance. Do not use this model for grading, discipline, admissions, eligibility, or any consequential decision about a real person.
