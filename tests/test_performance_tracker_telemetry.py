
import tempfile
import sqlite3
import unittest
from pathlib import Path

from services.performance_tracker import PerformanceTracker


class TestPerformanceTrackerTelemetry(unittest.TestCase):

    def setUp(self):
        # Create an isolated temporary database for every test.
        self.temp_dir = tempfile.TemporaryDirectory()

        self.tracker = PerformanceTracker.__new__(
            PerformanceTracker
        )

        self.tracker.database_path = (
            Path(self.temp_dir.name) / "test_performance.db"
        )

        self.tracker.initialize_database()
        self.tracker.initialize_telemetry_schema()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_record_and_retrieve_hardware_sample(self):

        report = {
            "gpu": {
                "available": True,
                "utilization_percent": 65.0,
                "vram_used_mb": 3000.0,
                "vram_total_mb": 8188.0,
                "temperature_c": 55.0,
                "power_watts": 75.0
            },
            "system": {
                "cpu_percent": 25.0,
                "ram_percent": 60.0
            }
        }

        self.tracker.record_hardware_sample(
            run_id="run-001",
            report=report,
            elapsed_seconds=2.5,
            sample_started_elapsed_seconds=2.4,
            sample_completed_elapsed_seconds=2.5
        )

        samples = self.tracker.get_hardware_samples("run-001")

        self.assertEqual(len(samples), 1)

        sample = samples[0]

        self.assertEqual(sample["run_id"], "run-001")
        self.assertEqual(sample["cpu_percent"], 25.0)
        self.assertEqual(sample["ram_percent"], 60.0)
        self.assertEqual(sample["gpu_percent"], 65.0)
        self.assertEqual(sample["vram_used_mb"], 3000.0)
        self.assertEqual(sample["temperature_c"], 55.0)
        self.assertEqual(sample["power_watts"], 75.0)

        self.assertEqual(sample["elapsed_seconds"], 2.5)
        self.assertEqual(
            sample["sample_started_elapsed_seconds"], 2.4
        )
        self.assertEqual(
            sample["sample_completed_elapsed_seconds"], 2.5
        )

    def test_partial_gpu_metrics_are_stored_as_null(self):

        report = {
            "gpu": {
                "available": True,
                "utilization_percent": 0.0,
                "vram_used_mb": None,
                "vram_total_mb": 8188.0,
                "temperature_c": 45.0,
                "power_watts": None
            },
            "system": {
                "cpu_percent": 0.0,
                "ram_percent": 50.0
            }
        }

        self.tracker.record_hardware_sample(
            run_id="run-partial",
            report=report
        )

        samples = self.tracker.get_hardware_samples("run-partial")

        self.assertEqual(len(samples), 1)

        sample = samples[0]

        self.assertEqual(sample["gpu_percent"], 0.0)
        self.assertIsNone(sample["vram_used_mb"])
        self.assertEqual(sample["vram_total_mb"], 8188.0)
        self.assertEqual(sample["temperature_c"], 45.0)
        self.assertIsNone(sample["power_watts"])
        self.assertEqual(sample["cpu_percent"], 0.0)

    def test_unavailable_gpu_metrics_are_stored_as_null(self):

        report = {
            "gpu": {
                "available": False,
                "error": "GPU unavailable"
            },
            "system": {
                "cpu_percent": 15.0,
                "ram_percent": 55.0
            }
        }

        self.tracker.record_hardware_sample(
            run_id="run-no-gpu",
            report=report
        )

        samples = self.tracker.get_hardware_samples("run-no-gpu")

        self.assertEqual(len(samples), 1)

        sample = samples[0]

        gpu_columns = [
            "gpu_percent",
            "vram_used_mb",
            "vram_total_mb",
            "temperature_c",
            "power_watts"
        ]

        for column in gpu_columns:
            with self.subTest(column=column):
                self.assertIsNone(sample[column])

        self.assertEqual(sample["cpu_percent"], 15.0)
        self.assertEqual(sample["ram_percent"], 55.0)

    def test_hardware_statistics_ignore_null_values(self):

        reports = [
            {
                "gpu": {
                    "available": True,
                    "utilization_percent": 0.0,
                    "vram_used_mb": None,
                    "vram_total_mb": 8188.0,
                    "temperature_c": 40.0,
                    "power_watts": None
                },
                "system": {
                    "cpu_percent": 10.0,
                    "ram_percent": 50.0
                }
            },
            {
                "gpu": {
                    "available": True,
                    "utilization_percent": 80.0,
                    "vram_used_mb": 3000.0,
                    "vram_total_mb": 8188.0,
                    "temperature_c": 60.0,
                    "power_watts": 70.0
                },
                "system": {
                    "cpu_percent": 30.0,
                    "ram_percent": 70.0
                }
            }
        ]

        for report in reports:
            self.tracker.record_hardware_sample(
                run_id="run-stats",
                report=report
            )

        stats = self.tracker.get_hardware_statistics("run-stats")

        self.assertEqual(stats["sample_count"], 2)

        self.assertEqual(stats["cpu_average"], 20.0)
        self.assertEqual(stats["cpu_peak"], 30.0)

        self.assertEqual(stats["ram_average"], 60.0)
        self.assertEqual(stats["ram_peak"], 70.0)

        self.assertEqual(stats["gpu_average"], 40.0)
        self.assertEqual(stats["gpu_peak"], 80.0)

        self.assertEqual(stats["vram_average_mb"], 3000.0)
        self.assertEqual(stats["vram_peak_mb"], 3000.0)

        self.assertEqual(stats["temperature_average"], 50.0)
        self.assertEqual(stats["temperature_peak"], 60.0)

        self.assertEqual(stats["power_average_watts"], 70.0)
        self.assertEqual(stats["power_peak_watts"], 70.0)

    def test_samples_are_isolated_by_run_id(self):

        report = {
            "gpu": {"available": False},
            "system": {
                "cpu_percent": 20.0,
                "ram_percent": 50.0
            }
        }

        self.tracker.record_hardware_sample(
            run_id="run-A",
            report=report
        )

        self.tracker.record_hardware_sample(
            run_id="run-B",
            report=report
        )

        samples_a = self.tracker.get_hardware_samples("run-A")
        samples_b = self.tracker.get_hardware_samples("run-B")

        self.assertEqual(len(samples_a), 1)
        self.assertEqual(len(samples_b), 1)

        self.assertEqual(samples_a[0]["run_id"], "run-A")
        self.assertEqual(samples_b[0]["run_id"], "run-B")

    def test_missing_run_returns_empty_statistics(self):

        stats = self.tracker.get_hardware_statistics(
            "nonexistent-run"
        )

        self.assertEqual(stats["sample_count"], 0)
        self.assertIn("message", stats)


    def test_database_transaction_rolls_back_on_error(self):

        # Create a table and commit it successfully.
        with self.tracker._database_connection() as connection:
            connection.execute("""
                CREATE TABLE rollback_test (
                    id INTEGER PRIMARY KEY,
                    value TEXT
                )
            """)

        # Insert a row, then simulate an application failure.
        with self.assertRaises(RuntimeError):

            with self.tracker._database_connection() as connection:

                connection.execute(
                    "INSERT INTO rollback_test (value) VALUES (?)",
                    ("should_be_rolled_back",)
                )

                raise RuntimeError("Simulated transaction failure")

        # Verify that the failed transaction left no row behind.
        connection = sqlite3.connect(self.tracker.database_path)

        try:
            result = connection.execute(
                "SELECT COUNT(*) FROM rollback_test"
            ).fetchone()
        finally:
            connection.close()

        self.assertEqual(result[0], 0)

    def test_database_connection_closes_after_success(self):

        with self.tracker._database_connection() as connection:
            connection.execute("SELECT 1")

        # Using a closed SQLite connection must raise an error.
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
