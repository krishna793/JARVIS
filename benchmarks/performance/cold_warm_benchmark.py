
import csv
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from services.ollama_service import OllamaService
from services.hardware_sampler import HardwareSampler


PROMPT = """
Explain how a large language model generates text.
Cover tokenization, embeddings, self-attention,
and autoregressive generation. Use approximately 300 words.
"""

PAIRS = 5
OUTPUT_FILE = Path("cold_warm_results.csv")

FIELDS = [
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


def load_progress():
    """Load existing benchmark checkpoints."""

    if not OUTPUT_FILE.exists():
        return []

    with OUTPUT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def save_trial(result):
    """Append each trial immediately to the CSV checkpoint."""

    file_exists = OUTPUT_FILE.exists()

    with OUTPUT_FILE.open(
        "a", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            field: result.get(field, "")
            for field in FIELDS
        })


def is_model_loaded(ollama):
    """Check whether the configured model is loaded."""

    models = ollama.get_running_models()

    if models is None:
        raise RuntimeError(
            "Could not inspect Ollama running models."
        )

    for model in models:
        name = model.get("name") or model.get("model")

        if name == ollama.model:
            return True

    return False


def unload_and_verify(ollama):
    """Unload model and verify its absence."""

    print("\nRequesting model unload...")

    if not ollama.unload_model():
        raise RuntimeError("Model unload request failed.")

    for _ in range(15):
        if not is_model_loaded(ollama):
            print("Verified: model is unloaded.")
            return

        time.sleep(1)

    raise RuntimeError(
        "Model remained loaded after 15 seconds."
    )


def get_run_metrics(tracker, run_id):
    """Retrieve the completed inference record."""

    connection = sqlite3.connect(tracker.database_path)
    connection.row_factory = sqlite3.Row

    try:
        result = connection.execute("""
            SELECT
                model,
                ttft_seconds,
                total_seconds,
                generated_tokens,
                prompt_tokens,
                prompt_seconds,
                generation_seconds,
                load_seconds
            FROM performance_runs
            WHERE run_id = ?
        """, (run_id,)).fetchone()

        return dict(result) if result else None

    finally:
        connection.close()


def run_trial(ollama, condition, pair_number):
    """Execute one inference and collect its measurements."""

    run_id = str(uuid.uuid4())

    sampler = HardwareSampler(
        interval=1.0,
        tracker=ollama.performance_tracker
    )

    messages = [
        {
            "role": "user",
            "content": PROMPT
        }
    ]

    print(f"\n{'=' * 50}")
    print(f"PAIR {pair_number} | {condition.upper()} TRIAL")
    print("Run ID:", run_id)
    print("=" * 50)

    try:
        sampler.start(run_id)

        for _ in ollama.generate_response_stream(
            messages,
            run_id=run_id
        ):
            pass

    finally:
        sampler.stop()

    metrics = get_run_metrics(
        ollama.performance_tracker,
        run_id
    )

    if metrics is None:
        raise RuntimeError(
            "Inference ended without a performance record."
        )

    result = {
        "benchmark_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "pair_number": pair_number,
        "condition": condition,
        "status": "completed",
        "run_id": run_id,
        **metrics,
        "sample_count": len(sampler.samples),
        "error": ""
    }

    print("\nTrial completed.")
    print("Condition:", condition)
    print("Model load time:", metrics["load_seconds"])
    print("Total time:", metrics["total_seconds"])
    print("Hardware samples:", len(sampler.samples))

    if sampler.last_error:
        print("Sampler warning:", sampler.last_error)

    return result


def save_failure(pair_number, condition, run_id, error, sampler=None):
    """Record an incomplete trial without treating it as valid."""

    sample_count = (
        len(sampler.samples) if sampler is not None else 0
    )

    save_trial({
        "benchmark_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "pair_number": pair_number,
        "condition": condition,
        "status": "failed",
        "run_id": run_id,
        "model": "qwen3.5:4b",
        "sample_count": sample_count,
        "error": str(error)
    })


def main():

    ollama = OllamaService()
    progress = load_progress()

    # Only completed trials count as finished.
    completed = {
        (int(row["pair_number"]), row["condition"])
        for row in progress
        if row.get("status") == "completed"
    }

    print("\nJARVIS RESUMABLE COLD/WARM BENCHMARK")
    print("Model:", ollama.model)
    print("Pairs:", PAIRS)
    print("Completed trials:", len(completed))
    print("Checkpoint:", OUTPUT_FILE)

    for pair in range(1, PAIRS + 1):

        for condition in ("cold", "warm"):

            key = (pair, condition)

            if key in completed:
                print(
                    f"\nSkipping completed Pair {pair} "
                    f"{condition} trial."
                )
                continue

            # A warm trial must have a completed cold
            # trial from the same pair.
            if condition == "warm":
                if (pair, "cold") not in completed:
                    raise RuntimeError(
                        f"Pair {pair} has no completed cold trial. "
                        "Warm trial cannot proceed."
                    )

                if not is_model_loaded(ollama):
                    raise RuntimeError(
                        "The model is not loaded for the warm trial. "
                        "Do not run a cold trial here. "
                        "Restore the warm model state first."
                    )

            if condition == "cold":
                unload_and_verify(ollama)

            run_id = str(uuid.uuid4())
            sampler = HardwareSampler(
                interval=1.0,
                tracker=ollama.performance_tracker
            )

            print(f"\nPAIR {pair} | {condition.upper()}")
            print("Run ID:", run_id)

            messages = [
                {
                    "role": "user",
                    "content": PROMPT
                }
            ]

            try:
                sampler.start(run_id)

                for _ in ollama.generate_response_stream(
                    messages,
                    run_id=run_id
                ):
                    pass

                metrics = get_run_metrics(
                    ollama.performance_tracker,
                    run_id
                )

                if metrics is None:
                    raise RuntimeError(
                        "No completed performance record found."
                    )

                result = {
                    "benchmark_timestamp": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "pair_number": pair,
                    "condition": condition,
                    "status": "completed",
                    "run_id": run_id,
                    **metrics,
                    "sample_count": len(sampler.samples),
                    "error": ""
                }

                save_trial(result)
                completed.add(key)

                print("\nTrial saved successfully.")
                print("Total time:", metrics["total_seconds"])
                print("Model load:", metrics["load_seconds"])
                print("Hardware samples:", len(sampler.samples))

                if sampler.last_error:
                    print("Sampler warning:", sampler.last_error)

            except Exception as error:

                save_failure(
                    pair,
                    condition,
                    run_id,
                    error,
                    sampler
                )

                print("\nTRIAL FAILED")
                print("Error:", error)
                print("Failure saved to checkpoint.")
                print("Completed trials have been preserved.")
                print("Fix the issue and run this script again.")

                return

            finally:
                sampler.stop()

    print("\n========== BENCHMARK COMPLETED ==========")
    print("Completed trials:", len(completed))
    print("Expected trials:", PAIRS * 2)
    print("Results:", OUTPUT_FILE)
    print("=========================================")


if __name__ == "__main__":
    main()
