
import csv
import subprocess
from io import StringIO

import psutil


class HardwareMonitor:

    def __init__(self):
        # Keep the existing attribute for compatibility.
        # get_gpu_info() will retry the query on every call.
        self.gpu_available = self.check_gpu_availability()

    @staticmethod
    def _parse_gpu_metric(value):
        """
        Convert a GPU metric to float.

        NVIDIA may return N/A or an empty value for some metrics.
        Those values are represented as None.
        """
        if value is None:
            return None

        value = value.strip()

        if not value or value.upper() in ("N/A", "[N/A]"):
            return None

        try:
            return float(value)
        except ValueError:
            return None

    def check_gpu_availability(self):
        try:
            subprocess.run(
                ["nvidia-smi"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10
            )
            return True

        except (
            FileNotFoundError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired
        ):
            return False

    def get_gpu_info(self):
        command = [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,"
            "memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits"
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
                timeout=10
            )

            reader = csv.reader(
                StringIO(result.stdout),
                skipinitialspace=True
            )

            rows = list(reader)

            if not rows or len(rows[0]) != 6:
                raise ValueError(
                    "Unexpected NVIDIA response format."
                )

            name, utilization, memory_used, memory_total, temperature, power = (
                value.strip() for value in rows[0]
            )

            # The query succeeded, even if individual metrics are unavailable.
            self.gpu_available = True

            return {
                "available": True,
                "name": name,
                "utilization_percent": self._parse_gpu_metric(
                    utilization
                ),
                "vram_used_mb": self._parse_gpu_metric(
                    memory_used
                ),
                "vram_total_mb": self._parse_gpu_metric(
                    memory_total
                ),
                "temperature_c": self._parse_gpu_metric(
                    temperature
                ),
                "power_watts": self._parse_gpu_metric(
                    power
                )
            }

        except (
            FileNotFoundError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            ValueError,
            OSError,
            csv.Error
        ) as error:

            self.gpu_available = False

            return {
                "available": False,
                "error": str(error)
            }

    def get_system_info(self):
        # Capture virtual memory once so all RAM values
        # describe the same measurement.
        memory = psutil.virtual_memory()

        return {
            "cpu_percent": psutil.cpu_percent(interval=0.5),
            "ram_used_gb": round(
                memory.used / (1024 ** 3), 2
            ),
            "ram_total_gb": round(
                memory.total / (1024 ** 3), 2
            ),
            "ram_percent": memory.percent
        }

    def get_hardware_report(self):
        return {
            "gpu": self.get_gpu_info(),
            "system": self.get_system_info()
        }

    def display_report(self):
        report = self.get_hardware_report()
        gpu = report["gpu"]
        system = report["system"]

        print("\n========== JARVIS HARDWARE REPORT ==========")

        print("\nCPU AND SYSTEM MEMORY")
        print(
            f"CPU utilization: "
            f"{system['cpu_percent']:.1f}%"
        )
        print(
            f"RAM usage: {system['ram_used_gb']:.2f} / "
            f"{system['ram_total_gb']:.2f} GB"
        )
        print(
            f"RAM utilization: {system['ram_percent']:.1f}%"
        )

        print("\nGPU INFORMATION")

        if gpu["available"]:
            print(f"GPU: {gpu['name']}")

            metrics = [
                ("GPU utilization", "utilization_percent", "%"),
                ("VRAM used", "vram_used_mb", " MB"),
                ("VRAM total", "vram_total_mb", " MB"),
                ("GPU temperature", "temperature_c", " °C"),
                ("GPU power", "power_watts", " W")
            ]

            for label, key, unit in metrics:
                value = gpu[key]

                if value is not None:
                    print(f"{label}: {value:.1f}{unit}")
                else:
                    print(f"{label}: Not available")

        else:
            print(gpu["error"])

        print("\n============================================")
