"""Store time-specific runtime measurements separately from project facts."""
import json
import math
from datetime import datetime, timezone

from memory.memory_manager import MemoryManager


class RuntimeObservationManager:
    """Record and retrieve runtime observations using MemoryManager storage."""

    def __init__(self, memory_manager):
        if not isinstance(memory_manager, MemoryManager):
            raise TypeError("memory_manager must be a MemoryManager instance.")
        self.memory_manager = memory_manager
        self._initialize_table()

    def _initialize_table(self):
        with self.memory_manager._database_connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS runtime_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    observed_at TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    unit TEXT,
                    source TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_runtime_observations_subject_metric_time
                ON runtime_observations(subject, metric, observed_at DESC)
            """)

    @staticmethod
    def _text(name, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")
        return value.strip()

    @staticmethod
    def _value(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Numeric values must be finite.")
            return value
        if isinstance(value, str) and value.strip():
            return value.strip()
        raise TypeError("value must be a non-empty string, integer, float, or boolean.")

    @staticmethod
    def _row(row):
        return {
            "id": row[0],
            "observed_at": row[1],
            "subject": row[2],
            "metric": row[3],
            "value": json.loads(row[4]),
            "unit": row[5],
            "source": row[6],
            "metadata": json.loads(row[7]),
        }

    def record_observation(
        self, subject, metric, value, source, unit=None,
        metadata=None, observed_at=None
    ):
        subject = self._text("subject", subject)
        metric = self._text("metric", metric)
        source = self._text("source", source)
        value = self._value(value)

        if unit is not None:
            unit = self._text("unit", unit)
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None.")
        try:
            metadata_json = json.dumps(metadata, allow_nan=False, separators=(",", ":"))
            value_json = json.dumps(value, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("value and metadata must be valid JSON data.") from exc

        if observed_at is None:
            observed_at = datetime.now(timezone.utc).isoformat()
        else:
            observed_at = self._text("observed_at", observed_at)
            try:
                datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("observed_at must be an ISO-8601 timestamp.") from exc

        with self.memory_manager._database_connection() as connection:
            cursor = connection.execute("""
                INSERT INTO runtime_observations
                    (observed_at, subject, metric, value_json, unit,
                     source, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (observed_at, subject, metric, value_json, unit, source, metadata_json))
            observation_id = cursor.lastrowid

        return self.get_observation(observation_id)

    def get_observation(self, observation_id):
        if not isinstance(observation_id, int) or isinstance(observation_id, bool) or observation_id < 1:
            raise ValueError("observation_id must be a positive integer.")
        with self.memory_manager._database_connection() as connection:
            row = connection.execute("""
                SELECT id, observed_at, subject, metric, value_json,
                       unit, source, metadata_json
                FROM runtime_observations WHERE id = ?
            """, (observation_id,)).fetchone()
        return None if row is None else self._row(row)

    def get_observations(self, subject=None, metric=None, limit=100):
        if subject is not None:
            subject = self._text("subject", subject)
        if metric is not None:
            metric = self._text("metric", metric)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer.")

        clauses, params = [], []
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if metric is not None:
            clauses.append("metric = ?")
            params.append(metric)

        query = """
            SELECT id, observed_at, subject, metric, value_json,
                   unit, source, metadata_json
            FROM runtime_observations
        """
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY observed_at DESC, id DESC LIMIT ?"
        params.append(limit)

        with self.memory_manager._database_connection() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [self._row(row) for row in rows]
