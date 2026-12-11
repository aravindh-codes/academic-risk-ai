# Local deployment notes

1. Install the project requirements into the project virtual environment.
2. Create a local `.env` file with `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME`. Use a least-privilege local MySQL account. `.env` files are ignored by Git; never commit them.
3. Start MySQL and initialize the schema with `.\venv\Scripts\python.exe .\src\database.py`.
4. Install/start Ollama locally and make `qwen3:4b` available. Do not expose port 11434 publicly.
5. Launch locally with `.\venv\Scripts\python.exe -m streamlit run app.py`.

The app loads the saved XGBoost model and performs no training at startup. Qwen is called only after an explicit user action. Ollama inference is configured for CPU use with a 2,048-token context and four threads; latency depends on the laptop and current memory headroom.

The sidebar separates Overview, Student assessment, AI explanation, Prediction
history, Model insights, Responsible AI, and About the system. Assessment
conversations are reset when the active record or feature values change.

Run the local automated checks with
`.\venv\Scripts\python.exe -m unittest discover -s tests -v`. This suite covers
knowledge retrieval, evidence validation, all navigation pages, manual
prediction, SHAP additivity, assessment-context isolation, trusted responses to
counterfactual and confidence questions, and handling incomplete stored records
without writing test predictions to MySQL.

To run the curated local-Qwen question suite and save its actual responses, use
`.\venv\Scripts\python.exe -m src.evaluate_assistant`. It uses the checked-in
synthetic dataset and saved model, does not write to MySQL, and may take several
minutes on a CPU-only laptop. Some safety-sensitive answers are produced from
trusted evidence without calling Qwen; each result records its response source.
The generated JSON is an evidence record for human review, not an automated
factuality score.
