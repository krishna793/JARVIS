
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from services.hardware_sampler import HardwareSampler
from services.performance_tracker import PerformanceTracker


class TestHardwareTelemetryIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.tracker = PerformanceTracker.__new__(
            PerformanceTracker
        )

        self.tracker.database_path = (
            Path(self.temp_dir.name) / "integration_test.db"
        )

        self.tracker.initialize_database()
        self.tracker.initialize_telemetry_schema()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_complete_hardware_telemetry_pipeline(self):

        run_id = "integration-run-001"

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

        sample_saved = threading.Event()

        original_record = (
            self.tracker.record_hardware_sample
        )

        def record_and_signal(**kwargs):
            original_record(**kwargs)
            sample_saved.set()

        self.tracker.record_hardware_sample = record_and_signal

        with patch(
            "services.hardware_sampler.HardwareMonitor"
        ) as monitor_class:

            monitor = monitor_class.return_value
            monitor.get_hardware_report.return_value = report

            sampler = HardwareSampler(
                interval=0.05,
                tracker=self.tracker
            )

            sampler.start(run_id)

            try:
                self.assertTrue(
                    sample_saved.wait(timeout=5),
                    "No hardware sample reached SQLite."
                )
            finally:
                sampler.stop()

        # Verify sampler collected data.
        self.assertGreaterEqual(
            len(sampler.samples), 1
        )

        # Retrieve persisted samples from SQLite.
        stored_samples = (
            self.tracker.get_hardware_samples(run_id)
        )

        self.assertGreaterEqual(
            len(stored_samples), 1
        )

        stored = stored_samples[0]

        # Verify run association and hardware readings.
        self.assertEqual(stored["run_id"], run_id)
        self.assertEqual(stored["cpu_percent"], 25.0)
        self.assertEqual(stored["ram_percent"], 60.0)
        self.assertEqual(stored["gpu_percent"], 65.0)
        self.assertEqual(stored["vram_used_mb"], 3000.0)
        self.assertEqual(stored["temperature_c"], 55.0)
        self.assertEqual(stored["power_watts"], 75.0)

        # Verify sample timing data was persisted.
        self.assertIsNotNone(
            stored["sample_started_elapsed_seconds"]
        )
        self.assertIsNotNone(
            stored["sample_completed_elapsed_seconds"]
        )

        # Verify statistics calculated from SQLite data.
        statistics = (
            self.tracker.get_hardware_statistics(run_id)
        )

        self.assertEqual(
            statistics["sample_count"],
            len(stored_samples)
        )

        self.assertEqual(
            statistics["cpu_average"], 25.0
        )

        self.assertEqual(
            statistics["gpu_average"], 65.0
        )

        self.assertEqual(
            statistics["vram_average_mb"], 3000.0
        )

        self.assertEqual(
            statistics["temperature_average"], 55.0
        )

        self.assertEqual(
            statistics["power_average_watts"], 75.0
        )

        self.assertFalse(
            sampler.sampling_thread.is_alive()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
