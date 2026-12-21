
import csv
import sqlite3
from datetime import datetime, timezone

DB_PATH = "data/performance.db"
CSV_PATH = "cold_warm_results.csv"

completed_trials = [
    {
        "pair_number": 1,
        "condition": "cold",
        "run_id": "8c845a01-c13b-4828-abee-945e51ffd3cb"
    },
    {
        "pair_number": 1,
        "condition": "warm",
        "run_id": "a595e705-54a1-4391-b9ae-36dd440225bc"
    },
    {
        "pair_number": 2,
        "condition": "cold",
        "run_id": "2fb67a11-1a68-4778-ac9f-c27a55a43ad6"
    },
    {
        "pair_number": 2,
        "condition": "warm",
        "run_id": "ba51676d-3916-4ab8-87c9-c28300f7f5b3"
    }
]

interrupted_trial = {
    "pair_number": 3,
    "condition": "cold",
    "run_id": "a1bb7e7c-4aa2-4c9e-b208-282935d5c5e9",
    "status": "failed"
}

connection = sqlite3.connect(DB_PATH)
connection.row_factory = sqlite3.Row

fieldnames = [
    "benchmark_timestamp",
    "pair_number",
    "condition",
    "status",
    "run_id",
    "model",
    "ttft_seconds",
    "total_seconds",
    "load_seconds",
    "prompt_tokens",
    "generated_tokens",
    "prompt_seconds",
    "generation_seconds",
    "sample_count",
    "error"
]

rows = []

for trial in completed_trials:

    result = connection.execute("""
        SELECT *
        FROM performance_runs
        WHERE run_id = ?
    """, (trial["run_id"],)).fetchone()

    if result is None:
        raise RuntimeError(
            f"Missing completed run: {trial['run_id']}"
        )

    sample_count = connection.execute("""
        SELECT COUNT(*)
        FROM hardware_samples
        WHERE run_id = ?
    """, (trial["run_id"],)).fetchone()[0]

    rows.append({
        "benchmark_timestamp": result["timestamp"],
        **trial,
        "status": "completed",
        "model": result["model"],
        "ttft_seconds": result["ttft_seconds"],
        "total_seconds": result["total_seconds"],
        "load_seconds": result["load_seconds"],
        "prompt_tokens": result["prompt_tokens"],
        "generated_tokens": result["generated_tokens"],
        "prompt_seconds": result["prompt_seconds"],
        "generation_seconds": result["generation_seconds"],
        "sample_count": sample_count,
        "error": ""
    })

connection.close()

rows.append({
    "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
    **interrupted_trial,
    "model": "qwen3.5:4b",
    "sample_count": 17,
    "error": "ConnectionResetError: WinError 10054"
})

with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("Benchmark progress recovered.")
print("Completed trials:", len(completed_trials))
print("Failed trials: 1")
print("Saved to:", CSV_PATH)
