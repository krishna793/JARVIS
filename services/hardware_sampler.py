
import threading
import time
from statistics import mean
from math import isfinite

from services.hardware_monitor import HardwareMonitor


class HardwareSampler:

    def __init__(self, interval=1.0, tracker=None):

        self.monitor = HardwareMonitor()
        self.interval = interval
        self.tracker = tracker

        self.samples = []
        self.stop_event = threading.Event()
        self.sampling_thread = None

        self.run_id = None
        self.started_at = None
        self.last_error = None

    # Collect measurements repeatedly in the background.
    def _sampling_loop(self):

        while not self.stop_event.is_set():

            try:
                sample_started = time.monotonic()

                sample_started_elapsed = (
                    sample_started - self.started_at
                )

                report = self.monitor.get_hardware_report()

                sample_completed = time.monotonic()

                sample_completed_elapsed = (
                    sample_completed - self.started_at
                )

                elapsed = sample_completed_elapsed

                sample = {
                    "sample_started_elapsed_seconds": (
                        sample_started_elapsed
                    ),
                    "sample_completed_elapsed_seconds": (
                        sample_completed_elapsed
                    ),
                    "elapsed_seconds": elapsed,
                    "report": report
                }

                self.samples.append(sample)

                self.tracker.record_hardware_sample(
                    run_id=self.run_id,
                    report=report,
                    elapsed_seconds=elapsed,
                    sample_started_elapsed_seconds=(
                        sample_started_elapsed
                    ),
                    sample_completed_elapsed_seconds=(
                        sample_completed_elapsed
                    )
                )

            except Exception as error:
                self.last_error = str(error)

            # Wait after each sample.
            self.stop_event.wait(self.interval)

    # Start background monitoring.
    def start(self, run_id):

        if self.tracker is None:
            raise ValueError(
                "HardwareSampler requires a PerformanceTracker."
            )

        if not run_id:
            raise ValueError("A valid run_id is required.")

        if (
            self.sampling_thread is not None
            and self.sampling_thread.is_alive()
        ):
            raise RuntimeError(
                "Hardware sampling is already running."
            )

        self.samples = []
        self.last_error = None
        self.run_id = run_id

        self.stop_event.clear()
        self.started_at = time.monotonic()

        self.sampling_thread = threading.Thread(
            target=self._sampling_loop,
            daemon=True
        )

        self.sampling_thread.start()

    # Stop monitoring and wait for the thread.
    def stop(self):

        self.stop_event.set()

        if self.sampling_thread is not None:
            self.sampling_thread.join(timeout=10)

            if self.sampling_thread.is_alive():
                self.last_error = (
                    "Sampling thread did not stop within 10 seconds."
                )

    # Return only valid numeric measurements.
    @staticmethod
    def _valid_values(samples, metric):

        values = []

        for sample in samples:

            value = sample.get(metric)

            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and isfinite(value)
            ):
                values.append(value)

        return values

    # Calculate statistics from collected samples.
    def get_summary(self):

        if not self.samples:
            return {
                "sample_count": 0,
                "message": "No hardware samples collected."
            }

        reports = [
            sample["report"]
            for sample in self.samples
        ]

        gpu_samples = [
            report.get("gpu", {})
            for report in reports
            if report.get("gpu", {}).get("available", False)
        ]

        system_samples = [
            report.get("system", {})
            for report in reports
        ]

        summary = {
            "sample_count": len(self.samples)
        }

        # Calculate CPU and RAM independently.
        system_metrics = {
            "cpu_percent": "average_cpu_percent",
            "ram_percent": "average_ram_percent"
        }

        for metric, summary_key in system_metrics.items():

            values = self._valid_values(
                system_samples,
                metric
            )

            if values:
                summary[summary_key] = mean(values)

        # Count reports where the GPU itself was available.
        if gpu_samples:

            summary["gpu_samples"] = len(gpu_samples)

            # Each metric is processed independently.
            gpu_metrics = {
                "utilization_percent": (
                    "average_gpu_utilization",
                    "peak_gpu_utilization"
                ),
                "vram_used_mb": (
                    "average_vram_used_mb",
                    "peak_vram_used_mb"
                ),
                "temperature_c": (
                    "average_gpu_temperature",
                    None
                ),
                "power_watts": (
                    "average_gpu_power_watts",
                    None
                )
            }

            metric_counts = {}

            for metric, summary_keys in gpu_metrics.items():

                values = self._valid_values(
                    gpu_samples,
                    metric
                )

                metric_counts[metric] = len(values)

                if not values:
                    continue

                average_key, peak_key = summary_keys

                summary[average_key] = mean(values)

                if peak_key is not None:
                    summary[peak_key] = max(values)

            summary["gpu_metric_sample_counts"] = metric_counts

        return summary

    # Print the monitoring results.
    def display_summary(self):

        summary = self.get_summary()

        print("\n========== LIVE HARDWARE ANALYSIS ==========")

        if summary["sample_count"] == 0:
            print(summary["message"])
            print("============================================")
            return

        print(
            f"Hardware samples: "
            f"{summary['sample_count']}"
        )

        if "average_cpu_percent" in summary:
            print(
                f"Average CPU utilization: "
                f"{summary['average_cpu_percent']:.1f}%"
            )

        if "average_ram_percent" in summary:
            print(
                f"Average RAM utilization: "
                f"{summary['average_ram_percent']:.1f}%"
            )

        if "gpu_samples" in summary:

            print(
                f"GPU reports available: "
                f"{summary['gpu_samples']}"
            )

            gpu_display_metrics = [
                (
                    "Average GPU utilization",
                    "average_gpu_utilization",
                    "%"
                ),
                (
                    "Peak GPU utilization",
                    "peak_gpu_utilization",
                    "%"
                ),
                (
                    "Average VRAM usage",
                    "average_vram_used_mb",
                    " MB"
                ),
                (
                    "Peak VRAM usage",
                    "peak_vram_used_mb",
                    " MB"
                ),
                (
                    "Average GPU temperature",
                    "average_gpu_temperature",
                    " °C"
                ),
                (
                    "Average GPU power",
                    "average_gpu_power_watts",
                    " W"
                )
            ]

            for label, key, unit in gpu_display_metrics:

                if key in summary:
                    print(
                        f"{label}: "
                        f"{summary[key]:.1f}{unit}"
                    )

            print("\nGPU metric sample counts:")

            for metric, count in summary.get(
                "gpu_metric_sample_counts", {}
            ).items():

                print(f"{metric}: {count}")

        print("============================================")
