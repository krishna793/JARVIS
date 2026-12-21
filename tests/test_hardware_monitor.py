
import csv
import subprocess
import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from services.hardware_monitor import HardwareMonitor


class TestHardwareMetricParsing(unittest.TestCase):

    def test_numeric_value_is_converted_to_float(self):
        self.assertEqual(
            HardwareMonitor._parse_gpu_metric("45.5"),
            45.5
        )

    def test_zero_is_preserved(self):
        self.assertEqual(
            HardwareMonitor._parse_gpu_metric("0"),
            0.0
        )

    def test_na_values_become_none(self):
        for value in ["N/A", "[N/A]", "", "   ", None]:
            with self.subTest(value=value):
                self.assertIsNone(
                    HardwareMonitor._parse_gpu_metric(value)
                )

    def test_invalid_numeric_value_becomes_none(self):
        self.assertIsNone(
            HardwareMonitor._parse_gpu_metric("invalid")
        )


class TestHardwareMonitorGPU(unittest.TestCase):

    def setUp(self):
        # Avoid executing nvidia-smi during construction.
        self.monitor = HardwareMonitor.__new__(
            HardwareMonitor
        )
        self.monitor.gpu_available = False

    @patch("services.hardware_monitor.subprocess.run")
    def test_successful_gpu_query(self, mock_run):

        mock_run.return_value = SimpleNamespace(
            stdout=(
                "NVIDIA GeForce RTX 4070 Laptop GPU, "
                "65, 3000, 8188, 55, 75.5\n"
            )
        )

        result = self.monitor.get_gpu_info()

        self.assertTrue(result["available"])
        self.assertEqual(
            result["name"],
            "NVIDIA GeForce RTX 4070 Laptop GPU"
        )
        self.assertEqual(result["utilization_percent"], 65.0)
        self.assertEqual(result["vram_used_mb"], 3000.0)
        self.assertEqual(result["vram_total_mb"], 8188.0)
        self.assertEqual(result["temperature_c"], 55.0)
        self.assertEqual(result["power_watts"], 75.5)

        self.assertTrue(self.monitor.gpu_available)

    @patch("services.hardware_monitor.subprocess.run")
    def test_partial_na_metrics_do_not_disable_gpu(self, mock_run):

        mock_run.return_value = SimpleNamespace(
            stdout="NVIDIA GPU, 0, N/A, 8188, 45, N/A\n"
        )

        result = self.monitor.get_gpu_info()

        self.assertTrue(result["available"])
        self.assertEqual(result["utilization_percent"], 0.0)
        self.assertIsNone(result["vram_used_mb"])
        self.assertEqual(result["vram_total_mb"], 8188.0)
        self.assertEqual(result["temperature_c"], 45.0)
        self.assertIsNone(result["power_watts"])

        self.assertTrue(self.monitor.gpu_available)

    @patch("services.hardware_monitor.subprocess.run")
    def test_gpu_command_failure(self, mock_run):

        mock_run.side_effect = subprocess.CalledProcessError(
            1,
            "nvidia-smi",
            stderr="GPU query failed"
        )

        result = self.monitor.get_gpu_info()

        self.assertFalse(result["available"])
        self.assertIn("error", result)
        self.assertFalse(self.monitor.gpu_available)

    @patch("services.hardware_monitor.subprocess.run")
    def test_gpu_command_timeout(self, mock_run):

        mock_run.side_effect = subprocess.TimeoutExpired(
            "nvidia-smi",
            10
        )

        result = self.monitor.get_gpu_info()

        self.assertFalse(result["available"])
        self.assertIn("error", result)

    @patch("services.hardware_monitor.subprocess.run")
    def test_missing_nvidia_smi(self, mock_run):

        mock_run.side_effect = FileNotFoundError(
            "nvidia-smi not found"
        )

        result = self.monitor.get_gpu_info()

        self.assertFalse(result["available"])
        self.assertIn("error", result)

    @patch("services.hardware_monitor.subprocess.run")
    def test_invalid_gpu_response_format(self, mock_run):

        mock_run.return_value = SimpleNamespace(
            stdout="NVIDIA GPU, 65, 3000\n"
        )

        result = self.monitor.get_gpu_info()

        self.assertFalse(result["available"])
        self.assertIn("error", result)

    @patch("services.hardware_monitor.subprocess.run")
    def test_gpu_recovers_after_failed_query(self, mock_run):

        mock_run.side_effect = [
            subprocess.CalledProcessError(1, "nvidia-smi"),
            SimpleNamespace(
                stdout="NVIDIA GPU, 50, 2000, 8188, 48, 60\n"
            )
        ]

        first_result = self.monitor.get_gpu_info()

        self.assertFalse(first_result["available"])
        self.assertFalse(self.monitor.gpu_available)

        second_result = self.monitor.get_gpu_info()

        self.assertTrue(second_result["available"])
        self.assertEqual(
            second_result["utilization_percent"],
            50.0
        )
        self.assertTrue(self.monitor.gpu_available)

        self.assertEqual(mock_run.call_count, 2)


class TestHardwareMonitorSystem(unittest.TestCase):

    @patch("services.hardware_monitor.psutil.virtual_memory")
    @patch("services.hardware_monitor.psutil.cpu_percent")
    def test_system_information(self, mock_cpu, mock_memory):

        mock_cpu.return_value = 25.0

        mock_memory.return_value = SimpleNamespace(
            used=16 * (1024 ** 3),
            total=32 * (1024 ** 3),
            percent=50.0
        )

        monitor = HardwareMonitor.__new__(
            HardwareMonitor
        )

        result = monitor.get_system_info()

        self.assertEqual(result["cpu_percent"], 25.0)
        self.assertEqual(result["ram_used_gb"], 16.0)
        self.assertEqual(result["ram_total_gb"], 32.0)
        self.assertEqual(result["ram_percent"], 50.0)

        mock_memory.assert_called_once()
        mock_cpu.assert_called_once_with(interval=0.5)

    @patch("services.hardware_monitor.psutil.virtual_memory")
    @patch("services.hardware_monitor.psutil.cpu_percent")
    def test_hardware_report_combines_gpu_and_system(
        self,
        mock_cpu,
        mock_memory
    ):

        mock_cpu.return_value = 10.0

        mock_memory.return_value = SimpleNamespace(
            used=8 * (1024 ** 3),
            total=32 * (1024 ** 3),
            percent=25.0
        )

        monitor = HardwareMonitor.__new__(
            HardwareMonitor
        )

        monitor.get_gpu_info = Mock(
            return_value={
                "available": False,
                "error": "GPU unavailable"
            }
        )

        report = monitor.get_hardware_report()

        self.assertIn("gpu", report)
        self.assertIn("system", report)

        self.assertFalse(report["gpu"]["available"])
        self.assertEqual(
            report["system"]["cpu_percent"],
            10.0
        )
        self.assertEqual(
            report["system"]["ram_percent"],
            25.0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
