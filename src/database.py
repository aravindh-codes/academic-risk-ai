"""MySQL storage helpers for synthetic academic risk predictions."""

import json
import logging
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mysql.connector
from dotenv import load_dotenv

from src.student_identity import generate_student_identity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RISK_CATEGORIES = ("Low Risk", "Moderate Risk", "High Risk")
STUDENT_FEATURES = (
    "attendance",
    "internal_marks",
    "assignment_completion",
    "study_hours",
    "previous_gpa",
    "class_participation",
    "missed_deadlines",
)
TABLE_NAMES = {"students", "student_identity", "predictions", "explanations"}
logger = logging.getLogger(__name__)


class DatabaseConnectionError(RuntimeError):
    """Raised when database configuration or connection setup fails."""


class DatabaseOperationError(RuntimeError):
    """Raised when a database query or transaction fails."""


def _database_name() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    name = os.getenv("DB_NAME")
    if not name:
        raise DatabaseConnectionError(
            "DB_NAME is missing from the environment or project .env file."
        )
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise DatabaseConnectionError(
            "DB_NAME may contain only letters, numbers, and underscores."
        )
    return name


def connect_to_mysql(include_database: bool = True) -> mysql.connector.MySQLConnection:
    """Open a MySQL connection using DB_* settings from the project .env file."""
    load_dotenv(PROJECT_ROOT / ".env")
    required_settings = ("DB_HOST", "DB_PORT", "DB_USER", "DB_PASSWORD")
    missing_settings = [key for key in required_settings if os.getenv(key) is None]
    if missing_settings:
        raise DatabaseConnectionError(
            "Missing MySQL settings: " + ", ".join(missing_settings)
        )

    try:
        port = int(os.environ["DB_PORT"])
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError as error:
        raise DatabaseConnectionError("DB_PORT must be between 1 and 65535.") from error

    config: dict[str, Any] = {
        "host": os.environ["DB_HOST"],
        "port": port,
        "user": os.environ["DB_USER"],
        "password": os.environ["DB_PASSWORD"],
        "connection_timeout": 10,
    }
    if include_database:
        config["database"] = _database_name()

    try:
        return mysql.connector.connect(**config)
    except mysql.connector.Error as error:
        raise DatabaseConnectionError(
            "Could not connect to MySQL. Check the DB_* settings and ensure "
            "the MySQL server is running."
        ) from error


def close_connection(connection: Any | None) -> None:
    """Close a connection safely; report close failures through the module logger."""
    if connection is None:
        return
    try:
        connection.close()
    except mysql.connector.Error:
        logger.exception("Failed to close the MySQL connection cleanly.")


def _close_cursor(cursor: Any | None) -> None:
    if cursor is None:
        return
    try:
        cursor.close()
    except mysql.connector.Error:
        logger.exception("Failed to close the MySQL cursor cleanly.")


def _create_table_statements() -> tuple[str, ...]:
    return (
        """
        CREATE TABLE IF NOT EXISTS students (
            student_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
            source_record_id VARCHAR(128) NOT NULL,
            attendance DECIMAL(5, 2) NULL,
            internal_marks DECIMAL(5, 2) NULL,
            assignment_completion DECIMAL(5, 2) NULL,
            study_hours DECIMAL(5, 2) NULL,
            previous_gpa DECIMAL(4, 2) NULL,
            class_participation DECIMAL(5, 2) NULL,
            missed_deadlines SMALLINT UNSIGNED NULL,
            student_group VARCHAR(32) NULL,
            academic_risk TINYINT UNSIGNED NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                ON UPDATE CURRENT_TIMESTAMP,
            PRIMARY KEY (student_id),
            UNIQUE KEY uq_students_source_record_id (source_record_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
            student_id BIGINT UNSIGNED NOT NULL,
            predicted_category VARCHAR(20) NOT NULL,
            class_probabilities JSON NOT NULL,
            predicted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (prediction_id),
            KEY idx_predictions_student_id (student_id),
            CONSTRAINT fk_predictions_student
                FOREIGN KEY (student_id) REFERENCES students (student_id)
                ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS explanations (
            explanation_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
            prediction_id BIGINT UNSIGNED NOT NULL,
            shap_contributions JSON NOT NULL,
            qwen_explanation TEXT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (explanation_id),
            KEY idx_explanations_prediction_id (prediction_id),
            CONSTRAINT fk_explanations_prediction
                FOREIGN KEY (prediction_id) REFERENCES predictions (prediction_id)
                ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """,
        """
        CREATE TABLE IF NOT EXISTS student_identity (
            student_id BIGINT UNSIGNED NOT NULL,
            student_code VARCHAR(16) NOT NULL,
            full_name VARCHAR(128) NOT NULL,
            gender VARCHAR(16) NOT NULL,
            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (student_id),
            UNIQUE KEY uq_student_identity_code (student_code),
            UNIQUE KEY uq_student_identity_name (full_name),
            CONSTRAINT fk_student_identity_student
                FOREIGN KEY (student_id) REFERENCES students (student_id)
                ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """,
    )


def initialize_database() -> None:
    """Create DB_NAME and the student, identity, prediction, and explanation tables."""
    database_name = _database_name()
    connection = connect_to_mysql(include_database=False)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS `{database_name}` "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
    except mysql.connector.Error as error:
        raise DatabaseOperationError(
            "Could not create or access the configured database."
        ) from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor()
        for statement in _create_table_statements():
            cursor.execute(statement)
        cursor.execute(
            "ALTER TABLE explanations MODIFY COLUMN qwen_explanation TEXT NULL"
        )
        cursor.execute("SHOW TABLES")
        created_tables = {row[0] for row in cursor.fetchall()}
        missing_tables = TABLE_NAMES - created_tables
        if missing_tables:
            raise DatabaseOperationError(
                "Database initialization did not create tables: "
                + ", ".join(sorted(missing_tables))
            )
    except mysql.connector.Error as error:
        raise DatabaseOperationError(
            "Could not create or verify the database tables."
        ) from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def _database_value(value: Any) -> Any:
    """Convert common NumPy/Pandas missing and scalar values for MySQL."""
    if value is None:
        return None
    if value.__class__.__name__ in {"NAType", "NaTType"}:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def get_student_source_ids() -> set[str]:
    """Return stable source keys without changing any existing academic records."""
    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT source_record_id FROM students")
        return {str(row[0]) for row in cursor.fetchall()}
    except mysql.connector.Error as error:
        raise DatabaseOperationError("Could not retrieve student source IDs.") from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def synchronize_student_identities(
    records: Iterable[Mapping[str, Any]],
) -> int:
    """Attach the dataset's deterministic identities to matching stored records."""
    identity_records = list(records)
    if not identity_records:
        return 0

    identities_by_source: dict[str, dict[str, str]] = {}
    seen_codes: set[str] = set()
    seen_names: set[str] = set()
    for record in identity_records:
        source_id = str(record.get("source_record_id", "")).strip()
        student_code = str(record.get("student_code", "")).strip()
        full_name = str(record.get("full_name", "")).strip()
        gender = str(record.get("gender", "")).strip()
        if (
            not source_id
            or len(source_id) > 128
            or not re.fullmatch(r"STU2026\d{4,}", student_code)
            or not full_name
            or len(full_name) > 128
            or gender not in {"Female", "Male"}
        ):
            raise ValueError("Student identity fields are invalid.")
        name_key = full_name.casefold()
        if (
            source_id in identities_by_source
            or student_code in seen_codes
            or name_key in seen_names
        ):
            raise ValueError("Student IDs, names, and source IDs must be unique.")
        identities_by_source[source_id] = {
            "student_code": student_code,
            "full_name": full_name,
            "gender": gender,
        }
        seen_codes.add(student_code)
        seen_names.add(name_key)

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        source_ids = list(identities_by_source)
        placeholders = ", ".join(["%s"] * len(source_ids))
        cursor.execute(
            "SELECT student_id, source_record_id FROM students "
            f"WHERE source_record_id IN ({placeholders})",
            tuple(source_ids),
        )
        students_by_source = {
            row["source_record_id"]: int(row["student_id"])
            for row in cursor.fetchall()
        }
        missing_sources = set(source_ids) - students_by_source.keys()
        if missing_sources:
            raise DatabaseOperationError(
                "Some dataset records are missing from MySQL; identity sync was not "
                "completed."
            )

        cursor.execute(
            "SELECT student_id, student_code, full_name, gender "
            "FROM student_identity"
        )
        stored_identities = cursor.fetchall()
        stored_by_id = {
            int(row["student_id"]): row for row in stored_identities
        }
        codes_by_value = {
            row["student_code"]: int(row["student_id"])
            for row in stored_identities
        }
        names_by_value = {
            row["full_name"].casefold(): int(row["student_id"])
            for row in stored_identities
        }

        rows_to_insert: list[tuple[int, str, str, str]] = []
        for source_id, identity in identities_by_source.items():
            student_id = students_by_source[source_id]
            existing = stored_by_id.get(student_id)
            if existing is not None:
                if any(existing[key] != identity[key] for key in identity):
                    raise DatabaseOperationError(
                        f"Stored identity for {source_id} conflicts with the dataset."
                    )
                continue
            if (
                identity["student_code"] in codes_by_value
                or identity["full_name"].casefold() in names_by_value
            ):
                raise DatabaseOperationError(
                    f"Student identity for {source_id} conflicts with another record."
                )
            rows_to_insert.append(
                (
                    student_id,
                    identity["student_code"],
                    identity["full_name"],
                    identity["gender"],
                )
            )

        if rows_to_insert:
            cursor.executemany(
                """
                INSERT INTO student_identity
                    (student_id, student_code, full_name, gender)
                VALUES (%s, %s, %s, %s)
                """,
                rows_to_insert,
            )
        connection.commit()
        return len(rows_to_insert)
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseOperationError(
            "Could not synchronize student identities. Check for duplicate IDs or names."
        ) from error
    except Exception:
        connection.rollback()
        raise
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def assign_missing_student_identities() -> int:
    """Give legacy or newly added records a unique synthetic identity."""
    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT s.student_id, s.source_record_id
            FROM students AS s
            WHERE NOT EXISTS (
                SELECT 1 FROM student_identity AS i
                WHERE i.student_id = s.student_id
            )
            ORDER BY s.student_id
            FOR UPDATE
            """
        )
        students = cursor.fetchall()
        if not students:
            connection.commit()
            return 0

        cursor.execute(
            "SELECT student_code, full_name, gender FROM student_identity"
        )
        existing = cursor.fetchall()
        existing_names = {row["full_name"] for row in existing}
        gender_counts = {
            gender: sum(row["gender"] == gender for row in existing)
            for gender in ("Female", "Male")
        }
        used_numbers = [
            int(match.group(1))
            for row in existing
            if (match := re.fullmatch(r"STU2026(\d+)", row["student_code"]))
        ]
        next_number = max(used_numbers, default=0) + 1
        rows_to_insert: list[tuple[int, str, str, str]] = []
        for student in students:
            gender = (
                "Female"
                if gender_counts["Female"] <= gender_counts["Male"]
                else "Male"
            )
            identity = generate_student_identity(
                next_number,
                gender,
                existing_names,
            )
            rows_to_insert.append(
                (
                    int(student["student_id"]),
                    identity["student_code"],
                    identity["full_name"],
                    identity["gender"],
                )
            )
            existing_names.add(identity["full_name"])
            gender_counts[gender] += 1
            next_number += 1

        cursor.executemany(
            """
            INSERT INTO student_identity
                (student_id, student_code, full_name, gender)
            VALUES (%s, %s, %s, %s)
            """,
            rows_to_insert,
        )
        connection.commit()
        return len(rows_to_insert)
    except (mysql.connector.Error, ValueError) as error:
        connection.rollback()
        raise DatabaseOperationError(
            "Could not assign identities to all stored student records."
        ) from error
    except Exception:
        connection.rollback()
        raise
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def get_student_identity(student_id: int) -> dict[str, str]:
    """Return the public synthetic identity for an internal student record ID."""
    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT student_code, full_name, gender
            FROM student_identity
            WHERE student_id = %s
            """,
            (int(student_id),),
        )
        identity = cursor.fetchone()
        if identity is None:
            raise DatabaseOperationError(
                "No identity is assigned to the selected student record."
            )
        return identity
    except mysql.connector.Error as error:
        raise DatabaseOperationError(
            "Could not retrieve the selected student's identity."
        ) from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def _json_text(value: Any, label: str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain JSON-compatible finite values.") from error


def insert_student_records(
    records: Iterable[Mapping[str, Any]],
    source_prefix: str = "synthetic",
) -> list[int]:
    """Insert or update synthetic records and return their student IDs.

    Each record may include ``source_record_id`` for stable deduplication.
    Otherwise an ID is derived from source_prefix and its position in the batch,
    making repeated imports of the same ordered batch idempotent.
    """
    record_list = list(records)
    if not record_list:
        return []

    columns = [
        "source_record_id",
        *STUDENT_FEATURES,
        "student_group",
        "academic_risk",
    ]
    placeholders = ", ".join(["%s"] * len(columns))
    updates = ", ".join(
        f"`{column}` = VALUES(`{column}`)" for column in columns[1:]
    )
    statement = (
        f"INSERT INTO students ({', '.join(f'`{name}`' for name in columns)}) "
        f"VALUES ({placeholders}) ON DUPLICATE KEY UPDATE {updates}"
    )
    values_by_source_id: dict[str, tuple[Any, ...]] = {}
    for index, record in enumerate(record_list):
        source_record_id = str(
            _database_value(record.get("source_record_id"))
            or f"{source_prefix}_{index}"
        )
        if len(source_record_id) > 128:
            raise ValueError("source_record_id must be at most 128 characters.")

        values = [source_record_id]
        values.extend(_database_value(record.get(name)) for name in STUDENT_FEATURES)
        values.append(
            _database_value(record.get("student_group", record.get("group")))
        )
        risk = _database_value(record.get("academic_risk"))
        if risk is not None:
            try:
                numeric_risk = float(risk)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "academic_risk must be 0, 1, 2, or missing."
                ) from error
            if (
                not math.isfinite(numeric_risk)
                or not numeric_risk.is_integer()
                or int(numeric_risk) not in (0, 1, 2)
            ):
                raise ValueError("academic_risk must be 0, 1, 2, or missing.")
            risk = int(numeric_risk)
        values.append(risk)
        if source_record_id in values_by_source_id:
            raise ValueError(f"Duplicate source_record_id in batch: {source_record_id}")
        values_by_source_id[source_record_id] = tuple(values)

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.executemany(statement, list(values_by_source_id.values()))
        source_ids = list(values_by_source_id)
        in_placeholders = ", ".join(["%s"] * len(source_ids))
        cursor.execute(
            "SELECT student_id, source_record_id FROM students "
            f"WHERE source_record_id IN ({in_placeholders})",
            tuple(source_ids),
        )
        ids_by_source_id = {
            source_id: int(student_id)
            for student_id, source_id in cursor.fetchall()
        }
        if ids_by_source_id.keys() != values_by_source_id.keys():
            raise DatabaseOperationError(
                "Some student records could not be retrieved after insertion."
            )
        connection.commit()
        return [ids_by_source_id[source_id] for source_id in values_by_source_id]
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseOperationError("Could not save synthetic student records.") from error
    except Exception:
        connection.rollback()
        raise
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def get_students() -> list[dict[str, Any]]:
    """Return student identities and their separate academic record fields."""
    feature_columns = ", ".join(f"s.`{name}`" for name in STUDENT_FEATURES)
    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT s.student_id, i.student_code, i.full_name, i.gender, "
            f"s.source_record_id, {feature_columns}, "
            "s.student_group, s.academic_risk "
            "FROM students AS s "
            "LEFT JOIN student_identity AS i ON i.student_id = s.student_id "
            "ORDER BY s.student_id"
        )
        students = cursor.fetchall()
        if any(student["student_code"] is None for student in students):
            raise DatabaseOperationError(
                "Some stored student records do not have identities. "
                "Refresh the application to synchronize them."
            )
        return students
    except mysql.connector.Error as error:
        raise DatabaseOperationError("Could not load stored student records.") from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def save_prediction(
    student_id: int,
    predicted_category: str,
    class_probabilities: Mapping[str, float],
) -> int:
    """Save an existing model prediction and its probabilities."""
    if predicted_category not in RISK_CATEGORIES:
        raise ValueError(f"predicted_category must be one of {RISK_CATEGORIES}.")
    if set(class_probabilities) != set(RISK_CATEGORIES):
        raise ValueError(
            "class_probabilities must contain Low Risk, Moderate Risk, and High Risk."
        )
    probabilities: dict[str, float] = {}
    for category in RISK_CATEGORIES:
        try:
            probability = float(class_probabilities[category])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid probability for {category}.") from error
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"Invalid probability for {category}.")
        probabilities[category] = probability
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.01):
        raise ValueError("class_probabilities must sum to approximately 1.")

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO predictions
                (student_id, predicted_category, class_probabilities)
            VALUES (%s, %s, %s)
            """,
            (
                int(student_id),
                predicted_category,
                _json_text(probabilities, "class_probabilities"),
            ),
        )
        prediction_id = int(cursor.lastrowid)
        connection.commit()
        return prediction_id
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseOperationError("Could not save the model prediction.") from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def _normalize_contributions(
    contributions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in contributions:
        if not {"feature_name", "feature_value", "shap_contribution"} <= set(item):
            raise ValueError(
                "Each SHAP contribution needs feature_name, feature_value, "
                "and shap_contribution."
            )
        feature_name = item["feature_name"]
        if not isinstance(feature_name, str) or not feature_name.strip():
            raise ValueError("SHAP feature_name must be a non-empty string.")
        feature_value = _database_value(item["feature_value"])
        if feature_value is not None:
            try:
                feature_value = float(feature_value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Feature values must be numeric or missing: {feature_name}."
                ) from error
            if not math.isfinite(feature_value):
                raise ValueError(f"Feature values must be finite: {feature_name}.")
        try:
            contribution = float(_database_value(item["shap_contribution"]))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"SHAP contributions must be finite numbers: {feature_name}."
            ) from error
        if not math.isfinite(contribution):
            raise ValueError("SHAP contributions must be finite numbers.")
        row: dict[str, Any] = {
            "feature_name": feature_name,
            "feature_value": feature_value,
            "shap_contribution": contribution,
            "contribution_direction": "positive" if contribution >= 0 else "negative",
        }
        normalized.append(row)
    if not normalized:
        raise ValueError("At least one SHAP contribution is required.")
    return normalized


def save_shap_contributions(
    prediction_id: int,
    shap_contributions: Sequence[Mapping[str, Any]],
) -> int:
    """Persist SHAP evidence before an optional Qwen explanation is requested."""
    contributions = _normalize_contributions(shap_contributions)
    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO explanations (prediction_id, shap_contributions)
            VALUES (%s, %s)
            """,
            (
                int(prediction_id),
                _json_text(contributions, "shap_contributions"),
            ),
        )
        explanation_id = int(cursor.lastrowid)
        connection.commit()
        return explanation_id
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseOperationError("Could not save SHAP contributions.") from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def save_explanation(
    prediction_id: int,
    shap_contributions: Sequence[Mapping[str, Any]],
    qwen_explanation: str,
) -> int:
    """Save actual SHAP feature evidence and an already-generated Qwen response."""
    contributions = _normalize_contributions(shap_contributions)
    explanation_text = qwen_explanation.strip()
    if not explanation_text:
        raise ValueError("qwen_explanation must not be empty.")

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT explanation_id
            FROM explanations
            WHERE prediction_id = %s AND qwen_explanation IS NULL
            ORDER BY explanation_id DESC
            LIMIT 1
            """,
            (int(prediction_id),),
        )
        pending = cursor.fetchone()
        if pending is not None:
            explanation_id = int(pending[0])
            cursor.execute(
                """
                UPDATE explanations
                SET qwen_explanation = %s
                WHERE explanation_id = %s
                """,
                (explanation_text, explanation_id),
            )
        else:
            cursor.execute(
                """
                INSERT INTO explanations
                    (prediction_id, shap_contributions, qwen_explanation)
                VALUES (%s, %s, %s)
                """,
                (
                    int(prediction_id),
                    _json_text(contributions, "shap_contributions"),
                    explanation_text,
                ),
            )
            explanation_id = int(cursor.lastrowid)
        connection.commit()
        return explanation_id
    except mysql.connector.Error as error:
        connection.rollback()
        raise DatabaseOperationError("Could not save the prediction explanation.") from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def _decode_json(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def get_student_prediction_history(student_id: int) -> list[dict[str, Any]]:
    """Return a student's predictions and any associated SHAP/Qwen explanations."""
    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT
                p.prediction_id,
                p.student_id,
                i.student_code,
                i.full_name,
                p.predicted_category,
                p.class_probabilities,
                p.predicted_at,
                e.explanation_id,
                e.shap_contributions,
                e.qwen_explanation,
                e.created_at AS explanation_created_at
            FROM predictions AS p
            JOIN student_identity AS i ON i.student_id = p.student_id
            LEFT JOIN explanations AS e ON e.prediction_id = p.prediction_id
            WHERE p.student_id = %s
            ORDER BY p.predicted_at DESC, e.created_at DESC
            """,
            (int(student_id),),
        )
        history = cursor.fetchall()
        for record in history:
            record["class_probabilities"] = _decode_json(
                record["class_probabilities"]
            )
            if record["shap_contributions"] is not None:
                record["shap_contributions"] = _decode_json(
                    record["shap_contributions"]
                )
        return history
    except mysql.connector.Error as error:
        raise DatabaseOperationError(
            "Could not retrieve prediction history for this student."
        ) from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def get_dashboard_summary(recent_limit: int = 8) -> dict[str, Any]:
    """Fetch database-backed dashboard totals, category counts, and recent predictions."""
    limit = int(recent_limit)
    if not 1 <= limit <= 100:
        raise ValueError("recent_limit must be between 1 and 100.")

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT COUNT(*) AS student_count FROM students")
        student_count = int(cursor.fetchone()["student_count"])
        cursor.execute("SELECT COUNT(*) AS assessment_count FROM predictions")
        assessment_count = int(cursor.fetchone()["assessment_count"])
        cursor.execute(
            """
            SELECT predicted_category, COUNT(*) AS count
            FROM predictions
            GROUP BY predicted_category
            """
        )
        distribution = {
            category: 0 for category in RISK_CATEGORIES
        }
        for row in cursor.fetchall():
            distribution[row["predicted_category"]] = int(row["count"])

        cursor.execute(
            """
            SELECT
                p.prediction_id,
                p.student_id,
                i.student_code,
                i.full_name,
                p.predicted_category,
                p.class_probabilities,
                p.predicted_at,
                EXISTS (
                    SELECT 1 FROM explanations AS e
                    WHERE e.prediction_id = p.prediction_id
                      AND e.qwen_explanation IS NOT NULL
                ) AS has_qwen_explanation
            FROM predictions AS p
            JOIN students AS s ON s.student_id = p.student_id
            JOIN student_identity AS i ON i.student_id = p.student_id
            ORDER BY p.predicted_at DESC, p.prediction_id DESC
            LIMIT %s
            """,
            (limit,),
        )
        recent = cursor.fetchall()
        for record in recent:
            record["class_probabilities"] = _decode_json(
                record["class_probabilities"]
            )
            record["has_qwen_explanation"] = bool(
                record["has_qwen_explanation"]
            )
        return {
            "student_count": student_count,
            "assessment_count": assessment_count,
            "risk_distribution": distribution,
            "recent_assessments": recent,
        }
    except mysql.connector.Error as error:
        raise DatabaseOperationError(
            "Could not load the dashboard assessment summary."
        ) from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def get_recent_prediction_history(limit: int = 100) -> list[dict[str, Any]]:
    """Fetch recent prediction records with student IDs and saved explanation status."""
    row_limit = int(limit)
    if not 1 <= row_limit <= 1000:
        raise ValueError("limit must be between 1 and 1000.")

    connection = connect_to_mysql()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT
                p.prediction_id,
                p.student_id,
                i.student_code,
                i.full_name,
                p.predicted_category,
                p.class_probabilities,
                p.predicted_at,
                EXISTS (
                    SELECT 1 FROM explanations AS e
                    WHERE e.prediction_id = p.prediction_id
                      AND e.qwen_explanation IS NOT NULL
                ) AS has_qwen_explanation
            FROM predictions AS p
            JOIN students AS s ON s.student_id = p.student_id
            JOIN student_identity AS i ON i.student_id = p.student_id
            ORDER BY p.predicted_at DESC, p.prediction_id DESC
            LIMIT %s
            """,
            (row_limit,),
        )
        history = cursor.fetchall()
        for record in history:
            record["class_probabilities"] = _decode_json(
                record["class_probabilities"]
            )
            record["has_qwen_explanation"] = bool(
                record["has_qwen_explanation"]
            )
        return history
    except mysql.connector.Error as error:
        raise DatabaseOperationError(
            "Could not retrieve recent prediction history."
        ) from error
    finally:
        _close_cursor(cursor)
        close_connection(connection)


def main() -> None:
    """Initialize the configured database and verify the required tables."""
    initialize_database()
    print(f"Database '{_database_name()}' is ready with all required tables.")


if __name__ == "__main__":
    main()
