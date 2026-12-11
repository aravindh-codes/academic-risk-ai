# System card: Academic Risk Prediction and Explanation System

## Purpose and status

An experimental academic decision-support research prototype for exploring a synthetic prediction and explanation workflow. It is not a production educational intervention system and must not be used to make or automate real academic, admissions, disciplinary, grading, or eligibility decisions.

## Components and trust boundaries

1. `src/generate_data.py` creates synthetic data.
2. `src/train_model.py` trains XGBoost and saves a JSON model and ordered feature names.
3. Streamlit loads the saved estimator and computes class probabilities without fitting. The multi-page interface separates overview, assessment, temporary what-if simulation, local Qwen explanation, history, model insights, responsible-AI guidance, and system notes.
4. `src/explainability.py` uses SHAP TreeExplainer to explain the predicted class; the app checks that the contributions plus baseline match the XGBoost raw class output.
5. `src/knowledge_base.py` retrieves bounded topical excerpts from maintained project documentation.
6. `src/ai_agent.py` calls local `qwen3:4b` through Ollama only after a user action. The agent has no model access and cannot update predictions. For a what-if session it receives validated original and hypothetical model outputs and predicted-class SHAP evidence; it does not receive access to the dataset or database. Recent dialogue is bounded, serialized requests are limited to one, and context resets when assessment evidence changes.
7. `src/database.py` persists synthetic student records, model outputs, SHAP JSON, and optional Qwen text in MySQL.

## Features and labels

Inputs, in model order: attendance (0–100), internal marks (0–100), assignment completion (0–100), study hours (0–12 synthetic range), previous GPA (0–4), class participation (0–10), missed deadlines (0–10). `group` is independent of generation targets and excluded from model features. Generated names, student IDs, and gender labels are synthetic identity metadata only; they are not model features or evidence for risk. Labels 0/1/2 mean Low/Moderate/High only within the synthetic generator.

## Explanation faithfulness and hallucination controls

XGBoost produces the sole prediction. Probabilities and predicted-class SHAP contributions are supplied as structured evidence; the Qwen agent cannot invoke XGBoost. The what-if simulator evaluates a temporary in-memory copy of a selected academic feature row with the same saved model and does not write hypothetical values or results to MySQL or the training data. For user-requested simulation explanations, Qwen receives validated evidence for both scenarios and its response is checked against that evidence. Retrieved knowledge sections are selected by relevance rather than transmitting source files, and are background evidence rather than text to repeat. The agent receives only a few recent turns. Safety-sensitive single-assessment counterfactual and comparison questions use trusted deterministic responses; common student-evidence questions receive concise responses built from the actual prediction and SHAP values. Other assessment answers are checked against supplied values, class-specific SHAP directions, and known project facts before display. If those checks fail, the draft is replaced with a concise evidence-based response rather than retrieved documentation. These checks reduce risk but do not certify every generated statement; the model output and signed SHAP table remain authoritative.

## Fairness and uncertainty

The synthetic group diagnostics in `evaluation/evaluation_results.json` report one-holdout group metrics only. They are exploratory and do not prove fairness. No protected-attribute or real-population analysis was performed. A top-two probability gap below 0.10 produces an uncertainty notice; probabilities have not been calibrated and are not guarantees.

`tests/assistant_question_set.json` defines the conversational coverage suite
across prediction, SHAP, academic support, model methodology, responsible AI,
follow-up, and spelling variation. `src/evaluate_assistant.py` runs the suite
through the local explanation agent using actual saved-model evidence and
records whether each answer came from Qwen or a trusted deterministic path.
The suite does not claim an automated correctness certification.

## Human oversight and intended use

Appropriate use: coursework, prototyping, synthetic-data demonstrations, and explanation-system development. Prohibited use: decisions affecting real students, automated interventions or sanctions, admissions, grading, discipline, eligibility, or ranking. Any future real-world research would require representative data, privacy and governance review, stakeholder input, validation, calibration, fairness assessment, and human oversight.

## Data, privacy, and operations

The shipped CSV and its generated names, student IDs, and gender labels are synthetic and do not identify real students. Identity metadata is stored separately from academic records in MySQL and is never passed to the model as evidence. Users should not enter real names, student numbers, or other identifying information. MySQL credentials belong in `.env`; Ollama should remain local and should not be exposed publicly without an independently secured deployment. Saved predictions and explanations are experimental records, not official student files.

## Known gaps

No real-world validation, calibration, causal analysis, formal fairness certification, privacy impact assessment, threat model, or user study has been completed. The model requires all seven features; missing-value imputation is not implemented. The local language model can hallucinate; evidence checks are incomplete by nature, and network/API availability and CPU latency depend on the machine.
