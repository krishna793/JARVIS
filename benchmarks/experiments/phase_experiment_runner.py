
import time
import uuid

from services.ollama_service import OllamaService
from services.hardware_sampler import HardwareSampler


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

NUM_RUNS = 5
SAMPLING_INTERVAL = 1.0

PROMPT = (
    "Explain how a large language model generates text, "
    "including tokenization, attention, and autoregressive "
    "generation. Use approximately 300 words."
)

MESSAGES = [
    {
        "role": "user",
        "content": PROMPT
    }
]


# --------------------------------------------------
# SINGLE EXPERIMENT
# --------------------------------------------------

def run_experiment(ollama, experiment_number):

    run_id = str(uuid.uuid4())

    print("\n" + "=" * 65)
    print(f"EXPERIMENT {experiment_number}/{NUM_RUNS}")
    print("=" * 65)

    print("Experiment ID:", run_id)

    sampler = HardwareSampler(
        interval=SAMPLING_INTERVAL,
        tracker=ollama.performance_tracker
    )

    inference_successful = False

    try:

        # Start hardware monitoring before inference.
        print("\nStarting hardware monitoring...")

        sampler.start(run_id)

        print("Generating response...\n")

        # Generate streaming response.
        for chunk in ollama.generate_response_stream(
            MESSAGES,
            run_id=run_id,
            experiment_start_monotonic=sampler.started_at
        ):
            print(chunk, end="", flush=True)

        inference_successful = True

    except Exception as error:

        print("\n\nEXPERIMENT FAILED")
        print("Error:", error)

    finally:

        # Always stop the hardware sampler.
        sampler.stop()

    print("\n\n" + "-" * 50)
    print(f"EXPERIMENT {experiment_number} SUMMARY")
    print("-" * 50)

    sampler.display_summary()

    if sampler.last_error:
        print("Hardware sampler warning:", sampler.last_error)

    print("Experiment ID:", run_id)
    print("Inference successful:", inference_successful)

    return inference_successful, run_id


# --------------------------------------------------
# EXPERIMENT SERIES
# --------------------------------------------------

def main():

    print("\n==============================================")
    print("JARVIS PHASE-AWARE EXPERIMENT RUNNER")
    print("==============================================")

    print("Model: qwen3.5:4b")
    print("Number of experiments:", NUM_RUNS)
    print("Sampling interval:", SAMPLING_INTERVAL, "seconds")
    print("Prompt: Fixed across all experiments")

    print("\nInitializing Ollama service...")

    ollama = OllamaService()

    successful_runs = []
    failed_runs = []

    overall_start = time.perf_counter()

    for experiment_number in range(1, NUM_RUNS + 1):

        success, run_id = run_experiment(
            ollama,
            experiment_number
        )

        if success:
            successful_runs.append(run_id)
        else:
            failed_runs.append(run_id)

        # Short pause between experiments.
        if experiment_number < NUM_RUNS:
            print("\nWaiting 5 seconds before the next experiment...")
            time.sleep(5)

    overall_duration = time.perf_counter() - overall_start

    # Final report.
    print("\n\n==============================================")
    print("EXPERIMENT SERIES COMPLETED")
    print("==============================================")

    print("Total experiments:", NUM_RUNS)
    print("Successful experiments:", len(successful_runs))
    print("Failed experiments:", len(failed_runs))

    print(f"Total elapsed time: {overall_duration:.2f} seconds")

    print("\nSUCCESSFUL EXPERIMENT IDs:")

    for run_id in successful_runs:
        print(run_id)

    if failed_runs:

        print("\nFAILED EXPERIMENT IDs:")

        for run_id in failed_runs:
            print(run_id)

    print("\nAll successfully recorded runs remain in performance.db.")
    print("==============================================")


if __name__ == "__main__":
    main()
