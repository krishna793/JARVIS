
import csv
import statistics
from collections import defaultdict

FILE = "cold_warm_results.csv"

with open(FILE, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

# Exclude failed and incomplete trials.
completed = [
    row for row in rows
    if row.get("status") == "completed"
]

groups = defaultdict(dict)

for row in completed:
    pair = int(row["pair_number"])
    condition = row["condition"]

    groups[pair][condition] = row


def get_values(condition, metric):
    return [
        float(pair[condition][metric])
        for pair in groups.values()
        if condition in pair and metric in pair[condition]
        and pair[condition][metric] not in ("", None)
    ]


metrics = [
    ("load_seconds", "Model loading"),
    ("ttft_seconds", "First content latency"),
    ("total_seconds", "Total streaming time"),
    ("generation_seconds", "Generation time"),
]

print("\n========== COLD VS WARM ANALYSIS ==========")

print("Completed trials:", len(completed))
print("Valid paired experiments:", sum(
    "cold" in pair and "warm" in pair
    for pair in groups.values()
))

for metric, label in metrics:

    cold = get_values("cold", metric)
    warm = get_values("warm", metric)

    if not cold or not warm:
        continue

    print(f"\n{label}")
    print("-" * 40)

    print(f"Cold mean:   {statistics.mean(cold):.3f} s")
    print(f"Warm mean:   {statistics.mean(warm):.3f} s")

    print(f"Cold median: {statistics.median(cold):.3f} s")
    print(f"Warm median: {statistics.median(warm):.3f} s")

    paired_differences = [
        float(pair["cold"][metric])
        - float(pair["warm"][metric])
        for pair in groups.values()
        if "cold" in pair and "warm" in pair
        and pair["cold"].get(metric)
        and pair["warm"].get(metric)
    ]

    if paired_differences:
        print(
            "Mean paired difference:",
            f"{statistics.mean(paired_differences):.3f} s"
        )

        cold_mean = statistics.mean(cold)
        warm_mean = statistics.mean(warm)

        if cold_mean > 0:
            improvement = (
                (cold_mean - warm_mean) / cold_mean
            ) * 100

            print(f"Warm improvement: {improvement:.2f}%")


print("\n========== PAIR-BY-PAIR RESULTS ==========")

for number in sorted(groups):

    pair = groups[number]

    if "cold" not in pair or "warm" not in pair:
        continue

    cold_time = float(pair["cold"]["total_seconds"])
    warm_time = float(pair["warm"]["total_seconds"])

    print(
        f"Pair {number}: "
        f"Cold {cold_time:.3f}s | "
        f"Warm {warm_time:.3f}s | "
        f"Difference {cold_time - warm_time:.3f}s"
    )

print("\n==========================================")
