
import uuid

from services.ollama_service import OllamaService
from services.hardware_sampler import HardwareSampler


def main():

    # STEP 1: Initialize Ollama service.
    ollama = OllamaService()

    # STEP 2: Generate a unique experiment ID.
    run_id = str(uuid.uuid4())

    print(f"\nExperiment ID: {run_id}")

    # STEP 3: Initialize hardware sampler using the
    # same performance tracker as Ollama.
    sampler = HardwareSampler(
        interval=1.0,
        tracker=ollama.performance_tracker
    )

    # STEP 4: Prepare the inference prompt.
    messages = [
        {
            "role": "user",
            "content": (
                "Explain how a large language model generates text, "
                "including tokenization, attention, and autoregressive "
                "generation. Use approximately 300 words."
            )
        }
    ]

    print("\nJARVIS: Starting hardware monitoring...")

    try:

        # STEP 5: Start hardware monitoring.
        sampler.start(run_id)

        print("\nJARVIS: Generating response...\n")

        # STEP 6: Run inference with the same experiment ID
        # and the sampler's monotonic clock origin.
        for chunk in ollama.generate_response_stream(
            messages,
            run_id=run_id,
            experiment_start_monotonic=sampler.started_at
        ):
            print(chunk, end="", flush=True)

    except Exception as error:

        print("\n\nJARVIS: Inference failed.")
        print("Error:", error)

        raise

    finally:

        # STEP 7: Always stop hardware monitoring.
        sampler.stop()

    # STEP 8: Display hardware summary.
    print("\n\nJARVIS: Inference completed.")

    sampler.display_summary()

    if sampler.last_error:
        print("\nHardware sampler warning:", sampler.last_error)

    # STEP 9: Display experiment ID for database verification.
    print("\nExperiment ID:", run_id)


if __name__ == "__main__":
    main()
