
import csv
import sqlite3
import statistics
from collections import defaultdict

DB_PATH = "data/performance.db"
CSV_PATH = "cold_warm_results.csv"

with open(CSV_PATH, newline="", encoding="utf-8") as file:
    trials = list(csv.DictReader(file))

connection = sqlite3.connect(DB_PATH)
connection.row_factory = sqlite3.Row

groups = defaultdict(dict)

metrics = {
    "gpu_percent": "GPU utilization (%)",
    "vram_used_mb": "VRAM usage (MB)",
    "cpu_percent": "CPU utilization (%)",
    "ram_percent": "RAM utilization (%)",
    "temperature_c": "GPU temperature (C)",
    "power_watts": "GPU power (W)"
}

print("\n========== HARDWARE COMPARISON ==========")

for trial in trials:

    if trial.get("status") != "completed":
        continue

    run_id = trial["run_id"]
    condition = trial["condition"]
    pair = int(trial["pair_number"])

    samples = connection.execute("""
        SELECT *
        FROM hardware_samples
        WHERE run_id = ?
        ORDER BY elapsed_seconds
    """, (run_id,)).fetchall()

    if not samples:
        print(f"WARNING: No hardware samples for {run_id}")
        continue

    result = {}

    for key, label in metrics.items():

        values = [
            sample[key]
            for sample in samples
            if sample[key] is not None
        ]

        result[key] = {
            "average": statistics.mean(values) if values else None,
            "peak": max(values) if values else None,
            "valid_samples": len(values)
        }

    result["sample_count"] = len(samples)
    groups[pair][condition] = result

connection.close()


for key, label in metrics.items():

    cold_averages = []
    warm_averages = []
    cold_peaks = []
    warm_peaks = []

    for pair in groups.values():

        if "cold" not in pair or "warm" not in pair:
            continue

        cold = pair["cold"][key]
        warm = pair["warm"][key]

        if cold["average"] is not None and warm["average"] is not None:
            cold_averages.append(cold["average"])
            warm_averages.append(warm["average"])

        if cold["peak"] is not None and warm["peak"] is not None:
            cold_peaks.append(cold["peak"])
            warm_peaks.append(warm["peak"])

    print(f"\n{label}")
    print("-" * 45)

    if cold_averages and warm_averages:

        print(
            "Cold average:",
            round(statistics.mean(cold_averages), 2)
        )

        print(
            "Warm average:",
            round(statistics.mean(warm_averages), 2)
        )

        print(
            "Mean paired difference (warm - cold):",
            round(
                statistics.mean([
                    warm - cold
                    for cold, warm in zip(cold_averages, warm_averages)
                ]),
                2
            )
        )

    else:
        print("Insufficient valid average measurements.")

    if cold_peaks and warm_peaks:

        print("Cold mean peak:", round(statistics.mean(cold_peaks), 2))
        print("Warm mean peak:", round(statistics.mean(warm_peaks), 2))


print("\n========== SAMPLE COUNTS ==========")

for number in sorted(groups):

    pair = groups[number]

    for condition in ("cold", "warm"):

        if condition in pair:
            print(
                f"Pair {number} {condition}: "
                f"{pair[condition]['sample_count']} samples"
            )

print("\n===================================")
