"""Lightweight keyword retrieval from curated project-specific knowledge."""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = PROJECT_ROOT / "docs" / "project_knowledge.json"
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did",
    "do", "does", "for", "from", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "our", "the", "this", "to", "was", "what", "when", "where",
    "which", "who", "why", "with", "would", "you", "your",
}
SYNONYMS = {
    "explain": {"shap", "contribution", "architecture"},
    "influence": {"impact", "contribution", "feature", "shap"},
    "largest": {"importance", "shap", "feature"},
    "greatest": {"importance", "shap", "feature"},
    "cause": {"causation", "shap", "limitation", "contribution"},
    "similar": {"interaction", "feature", "shap"},
    "missed": {"assignment", "deadline", "support"},
    "work": {"assignment", "deadline", "support"},
    "fair": {"fairness", "group", "gap", "subgroup"},
    "bias": {"fairness", "group", "subgroup"},
    "reliable": {"evaluation", "metric", "uncertainty", "limitation"},
    "confidence": {"probability", "uncertainty", "calibration"},
    "confident": {"probability", "uncertainty", "calibration"},
    "confusion": {"matrix", "precision", "recall", "f1"},
    "factor": {"feature", "contribution", "shap"},
    "push": {"contribution", "shap", "output"},
    "up": {"positive", "contribution", "shap"},
    "down": {"negative", "contribution", "shap"},
    "influenced": {"influence", "impact", "contribution", "shap"},
    "gpa": {"previous_gpa", "feature"},
    "marks": {"internal_marks", "feature"},
    "deadline": {"missed_deadlines", "feature"},
    "assignment": {"assignment_completion", "support", "feature"},
    "attendance": {"feature", "support"},
    "study": {"study_hours", "support"},
    "participation": {"class_participation", "feature"},
    "probabilities": {"probability", "uncertainty", "metrics"},
    "human": {"oversight", "responsible", "decision"},
    "decision": {"responsible", "human", "prohibited", "student"},
    "model": {"xgboost", "training", "architecture"},
    "history": {"mysql", "database", "prediction"},
    "prediction": {"assessment", "probability", "pipeline"},
    "qwen": {"agent", "ollama", "conversation"},
    "llm": {"qwen", "agent", "ollama", "hallucination"},
    "hallucination": {"hallucinate", "agent", "qwen", "grounding"},
    "unavailable": {"missing", "unknown", "limitations", "evidence"},
    "circumstance": {"student", "support", "limitation"},
    "student": {"record", "assessment", "prediction"},
}
TOKEN_NORMALIZATION = {
    "decisions": "decision",
    "predictions": "prediction",
    "features": "feature",
    "contributions": "contribution",
    "students": "student",
    "values": "value",
    "classes": "class",
    "influenced": "influence",
    "caused": "cause",
    "assignments": "assignment",
    "attendence": "attendance",
    "atendance": "attendance",
    "predicton": "prediction",
    "probablity": "probability",
    "contrubution": "contribution",
    "confidance": "confidence",
    "fairnes": "fairness",
}


@lru_cache(maxsize=1)
def _load_sections() -> tuple[dict[str, Any], ...]:
    if not KNOWLEDGE_PATH.is_file():
        raise FileNotFoundError(f"Project knowledge file is missing: {KNOWLEDGE_PATH}")
    document = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    sections = document.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("Project knowledge file must define non-empty sections.")
    for section in sections:
        if not all(
            isinstance(section.get(key), str)
            for key in ("id", "title", "content", "source")
        ):
            raise ValueError("Each project knowledge section needs id/title/content/source.")
        if not isinstance(section.get("tags"), list):
            raise ValueError(f"Knowledge section {section['id']} needs a tags list.")
    return tuple(sections)


def _tokens(text: str) -> set[str]:
    return {
        TOKEN_NORMALIZATION.get(token, token)
        for token in TOKEN_PATTERN.findall(text.casefold())
        if token not in STOP_WORDS and len(token) > 1
    }


def retrieve_knowledge(
    query: str,
    limit: int = 4,
    max_characters: int = 4800,
) -> list[dict[str, str]]:
    """Return the highest-overlap knowledge excerpts, bounded by count and size."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Knowledge retrieval query must not be empty.")
    if not 1 <= limit <= 8:
        raise ValueError("limit must be between 1 and 8.")
    if not 500 <= max_characters <= 12000:
        raise ValueError("max_characters must be between 500 and 12000.")

    query_tokens = _tokens(query)
    expanded_tokens = set(query_tokens)
    for token in query_tokens:
        expanded_tokens.update(SYNONYMS.get(token, ()))

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for order, section in enumerate(_load_sections()):
        title_tokens = _tokens(section["title"])
        tag_tokens = _tokens(" ".join(section["tags"]))
        content_tokens = _tokens(section["content"])
        score = (
            4 * len(expanded_tokens & title_tokens)
            + 3 * len(expanded_tokens & tag_tokens)
            + len(expanded_tokens & content_tokens)
        )
        if section["id"] == "overview":
            score += 1
        if score:
            scored.append((score, -order, section))

    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    selected: list[dict[str, str]] = []
    remaining = max_characters
    for _, _, section in scored[:limit]:
        excerpt = {
            "id": section["id"],
            "title": section["title"],
            "source": section["source"],
            "content": section["content"],
        }
        excerpt_size = sum(len(value) for value in excerpt.values())
        if excerpt_size > remaining:
            continue
        selected.append(excerpt)
        remaining -= excerpt_size

    if not selected:
        overview = next(
            section for section in _load_sections() if section["id"] == "overview"
        )
        selected.append(
            {
                "id": overview["id"],
                "title": overview["title"],
                "source": overview["source"],
                "content": overview["content"],
            }
        )
    return selected
