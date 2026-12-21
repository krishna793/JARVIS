
import matplotlib.pyplot as plt

from services.performance_tracker import PerformanceTracker


def plot_metric(samples, key, title, ylabel, filename):

    # Extract valid measurements.
    data = [
        sample for sample in samples
        if sample[key] is not None
        and sample["elapsed_seconds"] is not None
    ]

    if not data:
        print(f"No valid measurements for {title}")
        return

    elapsed = [s["elapsed_seconds"] for s in data]
    values = [s[key] for s in data]

    plt.figure(figsize=(10, 5))

    plt.plot(elapsed, values, marker="o")

    plt.title(title)
    plt.xlabel("Elapsed time (seconds)")
    plt.ylabel(ylabel)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(filename, dpi=150)
    plt.show()

    print(f"Saved: {filename}")


def main():

    tracker = PerformanceTracker()

    run_id = input("Enter experiment ID: ").strip()

    samples = tracker.get_hardware_samples(run_id)

    if not samples:
        print("No hardware samples found.")
        return

    plot_metric(
        samples,
        "gpu_percent",
        "GPU Utilization During Inference",
        "GPU Utilization (%)",
        "gpu_utilization.png"
    )

    plot_metric(
        samples,
        "vram_used_mb",
        "VRAM Usage During Inference",
        "VRAM Usage (MB)",
        "vram_usage.png"
    )

    plot_metric(
        samples,
        "cpu_percent",
        "CPU Utilization During Inference",
        "CPU Utilization (%)",
        "cpu_utilization.png"
    )


if __name__ == "__main__":
    main()
