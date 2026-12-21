
import threading
import time
import unittest
from unittest.mock import Mock, patch

from services.hardware_sampler import HardwareSampler


class TestHardwareSamplerStatistics(unittest.TestCase):

    def setUp(self):
        self.sampler = HardwareSampler()

    def test_empty_samples(self):
        summary = self.sampler.get_summary()

        self.assertEqual(summary["sample_count"], 0)
        self.assertIn("message", summary)

    def test_partial_gpu_metrics(self):
        self.sampler.samples = [
            {
                "report": {
                    "gpu": {
                        "available": True,
                        "utilization_percent": 0.0,
                        "vram_used_mb": None,
                        "vram_total_mb": 8188.0,
                        "temperature_c": 45.0,
                        "power_watts": None
                    },
                    "system": {
                        "cpu_percent": 10.0,
                        "ram_percent": 50.0
                    }
                }
            },
            {
                "report": {
                    "gpu": {
                        "available": True,
                        "utilization_percent": 80.0,
                        "vram_used_mb": 3000.0,
                        "vram_total_mb": 8188.0,
                        "temperature_c": None,
                        "power_watts": 60.0
                    },
                    "system": {
                        "cpu_percent": 20.0,
                        "ram_percent": 60.0
                    }
                }
            }
        ]

        summary = self.sampler.get_summary()

        self.assertEqual(summary["sample_count"], 2)

        self.assertEqual(
            summary["average_gpu_utilization"], 40.0
        )

        self.assertEqual(
            summary["peak_gpu_utilization"], 80.0
        )

        self.assertEqual(
            summary["average_vram_used_mb"], 3000.0
        )

        self.assertEqual(
            summary["average_gpu_temperature"], 45.0
        )

        self.assertEqual(
            summary["average_gpu_power_watts"], 60.0
        )

        self.assertEqual(
            summary["gpu_metric_sample_counts"],
            {
                "utilization_percent": 2,
                "vram_used_mb": 1,
                "temperature_c": 1,
                "power_watts": 1
            }
        )

    def test_zero_is_valid_measurement(self):
        self.sampler.samples = [
            {
                "report": {
                    "gpu": {
                        "available": True,
                        "utilization_percent": 0.0,
                        "vram_used_mb": 0.0,
                        "temperature_c": 40.0,
                        "power_watts": 0.0
                    },
                    "system": {
                        "cpu_percent": 0.0,
                        "ram_percent": 0.0
                    }
                }
            }
        ]

        summary = self.sampler.get_summary()

        self.assertEqual(
            summary["average_gpu_utilization"], 0.0
        )

        self.assertEqual(
            summary["average_vram_used_mb"], 0.0
        )

        self.assertEqual(
            summary["average_gpu_power_watts"], 0.0
        )

        self.assertEqual(
            summary["average_cpu_percent"], 0.0
        )

    def test_unavailable_gpu_is_not_counted(self):
        self.sampler.samples = [
            {
                "report": {
                    "gpu": {
                        "available": False,
                        "error": "GPU unavailable"
                    },
                    "system": {
                        "cpu_percent": 15.0,
                        "ram_percent": 55.0
                    }
                }
            }
        ]

        summary = self.sampler.get_summary()

        self.assertEqual(summary["sample_count"], 1)
        self.assertNotIn("gpu_samples", summary)
        self.assertEqual(
            summary["average_cpu_percent"], 15.0
        )

    def test_non_finite_values_are_ignored(self):
        self.sampler.samples = [
            {
                "report": {
                    "gpu": {
                        "available": True,
                        "utilization_percent": float("nan"),
                        "vram_used_mb": float("inf"),
                        "temperature_c": 50.0,
                        "power_watts": 30.0
                    },
                    "system": {
                        "cpu_percent": 10.0,
                        "ram_percent": 50.0
                    }
                }
            }
        ]

        summary = self.sampler.get_summary()

        self.assertNotIn(
            "average_gpu_utilization", summary
        )

        self.assertNotIn(
            "average_vram_used_mb", summary
        )

        self.assertEqual(
            summary["average_gpu_temperature"], 50.0
        )


class TestHardwareSamplerLifecycle(unittest.TestCase):

    def test_start_requires_tracker(self):
        sampler = HardwareSampler(tracker=None)

        with self.assertRaises(ValueError):
            sampler.start("test-run")

    def test_start_requires_run_id(self):
        sampler = HardwareSampler(tracker=Mock())

        with self.assertRaises(ValueError):
            sampler.start(None)

    def test_start_collects_and_persists_sample(self):

        tracker = Mock()

        report = {
            "gpu": {
                "available": True,
                "utilization_percent": 25.0,
                "vram_used_mb": 2000.0,
                "vram_total_mb": 8188.0,
                "temperature_c": 45.0,
                "power_watts": 35.0
            },
            "system": {
                "cpu_percent": 12.0,
                "ram_percent": 55.0
            }
        }

        sample_recorded = threading.Event()

        def record_sample(**kwargs):
            sample_recorded.set()

        tracker.record_hardware_sample.side_effect = record_sample

        with patch(
            "services.hardware_sampler.HardwareMonitor"
        ) as monitor_class:

            monitor = monitor_class.return_value
            monitor.get_hardware_report.return_value = report

            sampler = HardwareSampler(
                interval=0.05,
                tracker=tracker
            )

            sampler.start("test-run-001")

            try:
                self.assertTrue(
                    sample_recorded.wait(timeout=3),
                    "Sampler did not record a sample."
                )
            finally:
                sampler.stop()

        self.assertGreaterEqual(len(sampler.samples), 1)

        tracker.record_hardware_sample.assert_called()

        recorded_call = (
            tracker.record_hardware_sample.call_args
        )

        self.assertEqual(
            recorded_call.kwargs["run_id"],
            "test-run-001"
        )

        self.assertEqual(
            recorded_call.kwargs["report"],
            report
        )

        self.assertIn(
            "elapsed_seconds",
            recorded_call.kwargs
        )

        self.assertIn(
            "sample_started_elapsed_seconds",
            recorded_call.kwargs
        )

        self.assertIn(
            "sample_completed_elapsed_seconds",
            recorded_call.kwargs
        )

        self.assertFalse(
            sampler.sampling_thread.is_alive()
        )

    def test_double_start_is_rejected(self):

        tracker = Mock()
        monitor_entered = threading.Event()
        release_monitor = threading.Event()

        report = {
            "gpu": {"available": False},
            "system": {
                "cpu_percent": 10.0,
                "ram_percent": 50.0
            }
        }

        with patch(
            "services.hardware_sampler.HardwareMonitor"
        ) as monitor_class:

            monitor = monitor_class.return_value

            def blocking_report():
                monitor_entered.set()
                release_monitor.wait(timeout=3)
                return report

            monitor.get_hardware_report.side_effect = (
                blocking_report
            )

            sampler = HardwareSampler(
                interval=0.05,
                tracker=tracker
            )

            sampler.start("test-run-002")

            try:
                self.assertTrue(
                    monitor_entered.wait(timeout=3)
                )

                with self.assertRaises(RuntimeError):
                    sampler.start("test-run-003")

            finally:
                release_monitor.set()
                sampler.stop()

    def test_monitor_error_is_recorded(self):

        tracker = Mock()

        sample_attempted = threading.Event()

        with patch(
            "services.hardware_sampler.HardwareMonitor"
        ) as monitor_class:

            monitor = monitor_class.return_value

            def raise_error():
                sample_attempted.set()
                raise RuntimeError("Simulated hardware failure")

            monitor.get_hardware_report.side_effect = raise_error

            sampler = HardwareSampler(
                interval=0.05,
                tracker=tracker
            )

            sampler.start("test-run-004")

            try:
                self.assertTrue(
                    sample_attempted.wait(timeout=3)
                )

                # Wait until the sampling thread handles the error.
                for _ in range(50):
                    if sampler.last_error is not None:
                        break
                    time.sleep(0.01)

            finally:
                sampler.stop()

        self.assertEqual(
            sampler.last_error,
            "Simulated hardware failure"
        )

        tracker.record_hardware_sample.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
