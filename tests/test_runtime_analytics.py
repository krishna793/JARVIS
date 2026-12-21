
import sqlite3
from contextlib import contextmanager

import pytest

from services.runtime_analytics import RuntimeAnalytics


class SQLitePerformanceTracker:
    """Minimal isolated SQLite tracker for RuntimeAnalytics tests."""

    def __init__(self, database_path):
        self.database_path = database_path
        self._create_schema()

    @contextmanager
    def _database_connection(self):
        connection = sqlite3.connect(self.database_path)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _create_schema(self):
        with self._database_connection() as connection:
            connection.execute("""
                CREATE TABLE performance_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    timestamp TEXT,
                    model TEXT,
                    ttft_seconds REAL,
                    total_seconds REAL,
                    generated_tokens INTEGER,
                    prompt_seconds REAL,
                    generation_seconds REAL,
                    load_seconds REAL
                )
            """)

            connection.execute("""
                CREATE TABLE inference_phases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    phase_name TEXT NOT NULL,
                    start_elapsed_seconds REAL NOT NULL,
                    end_elapsed_seconds REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    timing_source TEXT NOT NULL,
                    boundary_type TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE hardware_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    elapsed_seconds REAL,
                    cpu_percent REAL,
                    ram_percent REAL,
                    gpu_percent REAL,
                    vram_used_mb REAL,
                    vram_total_mb REAL,
                    temperature_c REAL,
                    power_watts REAL
                )
            """)

    def add_run(
        self,
        run_id,
        model="qwen3.5:4b",
        ttft=1.0,
        total=5.0,
        tokens=100,
        generation=4.0,
        loading=0.5,
        prompt=0.5,
    ):
        with self._database_connection() as connection:
            connection.execute("""
                INSERT INTO performance_runs (
                    run_id, timestamp, model, ttft_seconds,
                    total_seconds, generated_tokens,
                    prompt_seconds, generation_seconds, load_seconds
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                "2026-12-21T10:00:00",
                model,
                ttft,
                total,
                tokens,
                prompt,
                generation,
                loading,
            ))

    def add_phase(
        self,
        run_id,
        phase_name,
        duration,
    ):
        with self._database_connection() as connection:
            connection.execute("""
                INSERT INTO inference_phases (
                    run_id, phase_name,
                    start_elapsed_seconds,
                    end_elapsed_seconds,
                    duration_seconds,
                    timing_source,
                    boundary_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                phase_name,
                0.0,
                duration,
                duration,
                "test",
                "test",
            ))

    def add_hardware_sample(
        self,
        run_id,
        cpu=10.0,
        ram=50.0,
        gpu=60.0,
        vram=2000.0,
        temperature=60.0,
        power=50.0,
    ):
        with self._database_connection() as connection:
            connection.execute("""
                INSERT INTO hardware_samples (
                    run_id, timestamp, elapsed_seconds,
                    cpu_percent, ram_percent, gpu_percent,
                    vram_used_mb, vram_total_mb,
                    temperature_c, power_watts
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                "2026-12-21T10:00:00",
                1.0,
                cpu,
                ram,
                gpu,
                vram,
                8192.0,
                temperature,
                power,
            ))


@pytest.fixture
def tracker(tmp_path):
    return SQLitePerformanceTracker(
        tmp_path / "test_performance.db"
    )


@pytest.fixture
def analytics(tracker):
    return RuntimeAnalytics(tracker)


def test_constructor_rejects_missing_tracker():
    with pytest.raises(ValueError):
        RuntimeAnalytics(None)


def test_empty_database_returns_no_performance_records(analytics):
    result = analytics.get_overview()

    assert result["sample_count"] == 0
    assert "message" in result


def test_empty_model_comparison_returns_empty_dictionary(analytics):
    assert analytics.get_model_comparison() == {}


def test_empty_phase_breakdown_returns_empty_dictionary(analytics):
    assert analytics.get_phase_breakdown() == {}


def test_empty_hardware_overview_returns_zero_samples(analytics):
    result = analytics.get_hardware_overview()

    assert result["sample_count"] == 0
    assert result["average_cpu_percent"] is None
    assert result["peak_gpu_percent"] is None


def test_overview_calculates_response_statistics(tracker, analytics):
    tracker.add_run("r1", total=2.0)
    tracker.add_run("r2", total=4.0)
    tracker.add_run("r3", total=6.0)
    tracker.add_run("r4", total=8.0)

    result = analytics.get_overview()

    assert result["sample_count"] == 4
    assert result["average_total_seconds"] == pytest.approx(5.0)
    assert result["median_total_seconds"] == pytest.approx(5.0)
    assert result["p95_total_seconds"] == pytest.approx(7.7)
    assert result["fastest_total_seconds"] == pytest.approx(2.0)
    assert result["slowest_total_seconds"] == pytest.approx(8.0)


def test_overview_calculates_weighted_throughput(tracker, analytics):
    tracker.add_run(
        "r1",
        tokens=100,
        generation=10.0,
    )
    tracker.add_run(
        "r2",
        tokens=300,
        generation=30.0,
    )

    result = analytics.get_overview()

    assert result["generated_tokens"] == 400
    assert result["generation_time_seconds"] == pytest.approx(40.0)
    assert result["overall_tokens_per_second"] == pytest.approx(10.0)


def test_overview_applies_model_filter(tracker, analytics):
    tracker.add_run("r1", model="model-a")
    tracker.add_run("r2", model="model-b")

    result = analytics.get_overview(model="model-a")

    assert result["sample_count"] == 1
    assert result["model_filter"] == "model-a"


def test_model_comparison_separates_models(tracker, analytics):
    tracker.add_run("r1", model="model-a", total=4.0)
    tracker.add_run("r2", model="model-a", total=6.0)
    tracker.add_run("r3", model="model-b", total=10.0)

    result = analytics.get_model_comparison()

    assert set(result) == {"model-a", "model-b"}
    assert result["model-a"]["sample_count"] == 2
    assert result["model-a"]["average_total_seconds"] == pytest.approx(5.0)
    assert result["model-b"]["sample_count"] == 1
    assert result["model-b"]["average_total_seconds"] == pytest.approx(10.0)


def test_phase_breakdown_aggregates_durations(tracker, analytics):
    tracker.add_run("r1")
    tracker.add_run("r2")

    tracker.add_phase("r1", "token_generation", 2.0)
    tracker.add_phase("r2", "token_generation", 4.0)
    tracker.add_phase("r1", "model_loading", 1.0)

    result = analytics.get_phase_breakdown()

    assert result["token_generation"]["sample_count"] == 2
    assert result["token_generation"]["average_seconds"] == pytest.approx(3.0)
    assert result["token_generation"]["minimum_seconds"] == pytest.approx(2.0)
    assert result["token_generation"]["maximum_seconds"] == pytest.approx(4.0)

    assert result["model_loading"]["sample_count"] == 1


def test_hardware_overview_aggregates_samples(tracker, analytics):
    tracker.add_run("r1")

    tracker.add_hardware_sample(
        "r1",
        cpu=10.0,
        ram=40.0,
        gpu=30.0,
        vram=2000.0,
        temperature=55.0,
        power=40.0,
    )

    tracker.add_hardware_sample(
        "r1",
        cpu=30.0,
        ram=60.0,
        gpu=90.0,
        vram=4000.0,
        temperature=70.0,
        power=80.0,
    )

    result = analytics.get_hardware_overview()

    assert result["sample_count"] == 2
    assert result["average_cpu_percent"] == pytest.approx(20.0)
    assert result["peak_cpu_percent"] == pytest.approx(30.0)
    assert result["average_ram_percent"] == pytest.approx(50.0)
    assert result["peak_gpu_percent"] == pytest.approx(90.0)
    assert result["peak_vram_used_mb"] == pytest.approx(4000.0)
    assert result["peak_temperature_c"] == pytest.approx(70.0)
    assert result["peak_power_watts"] == pytest.approx(80.0)


def test_missing_performance_metrics_return_none(tracker, analytics):
    tracker.add_run(
        "r1",
        ttft=None,
        total=None,
        tokens=None,
        generation=None,
        loading=None,
    )

    result = analytics.get_overview()

    assert result["sample_count"] == 1
    assert result["average_ttft_seconds"] is None
    assert result["average_total_seconds"] is None
    assert result["median_total_seconds"] is None
    assert result["p95_total_seconds"] is None
    assert result["average_generation_seconds"] is None
    assert result["average_load_seconds"] is None
    assert result["overall_tokens_per_second"] is None


def test_zero_generation_time_is_excluded_from_throughput(
    tracker,
    analytics,
):
    tracker.add_run(
        "r1",
        tokens=100,
        generation=0.0,
    )

    result = analytics.get_overview()

    assert result["generated_tokens"] == 0
    assert result["generation_time_seconds"] == 0
    assert result["overall_tokens_per_second"] is None


@pytest.mark.parametrize(
    "limit",
    [0, -1, 1.5, True, "10", None],
)
def test_invalid_limits_are_rejected(analytics, limit):
    with pytest.raises(ValueError):
        analytics.get_overview(limit=limit)

    with pytest.raises(ValueError):
        analytics.get_phase_breakdown(limit=limit)

    with pytest.raises(ValueError):
        analytics.get_hardware_overview(limit=limit)


def test_invalid_model_filter_is_rejected(analytics):
    with pytest.raises(ValueError):
        analytics.get_overview(model=" ")

    with pytest.raises(ValueError):
        analytics.get_overview(model=123)


def test_limit_restricts_recent_runs(tracker, analytics):
    tracker.add_run("r1", total=2.0)
    tracker.add_run("r2", total=4.0)
    tracker.add_run("r3", total=8.0)

    result = analytics.get_overview(limit=2)

    assert result["sample_count"] == 2
    assert result["average_total_seconds"] == pytest.approx(6.0)
