
import csv
import statistics
from collections import defaultdict

FILE = "cold_warm_results.csv"

with open(FILE, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

groups = defaultdict(dict)

for row in rows:
    if row.get("status") != "completed":
        continue

    condition = row["condition"]
    pair = int(row["pair_number"])

    tokens = int(row["generated_tokens"])
    generation_time = float(row["generation_seconds"])

    if generation_time <= 0:
        continue

    throughput = tokens / generation_time

    groups[pair][condition] = {
        "tokens": tokens,
        "generation_time": generation_time,
        "throughput": throughput
    }

print("\n========== GENERATION THROUGHPUT ==========")

for condition in ("cold", "warm"):

    values = [
        pair[condition]["throughput"]
        for pair in groups.values()
        if condition in pair
    ]

    print(f"\n{condition.upper()}")
    print("Mean tokens/sec:", round(statistics.mean(values), 2))
    print("Median tokens/sec:", round(statistics.median(values), 2))

print("\n========== PAIRED COMPARISON ==========")

differences = []

for number in sorted(groups):

    pair = groups[number]

    if "cold" not in pair or "warm" not in pair:
        continue

    cold = pair["cold"]["throughput"]
    warm = pair["warm"]["throughput"]

    difference = warm - cold
    differences.append(difference)

    print(
        f"Pair {number}: "
        f"Cold {cold:.2f} tok/s | "
        f"Warm {warm:.2f} tok/s | "
        f"Difference {difference:+.2f}"
    )

if differences:
    print(
        "\nMean paired throughput difference:",
        round(statistics.mean(differences), 2),
        "tokens/sec"
    )

print("\n============================================")
