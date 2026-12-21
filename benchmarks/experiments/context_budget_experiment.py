
import sqlite3
import time
import uuid
from pathlib import Path

from services.performance_tracker import PerformanceTracker
from services.context_budget import ContextBudgetManager
from services.ollama_service import OllamaService


# ==========================================================
# EXPERIMENT CONFIGURATION
# ==========================================================

MODEL = "qwen3.5:4b"

MAX_TOKENS = 1800
CHARS_PER_TOKEN = 4


# ==========================================================
# EXPERIMENT DATABASE
# ==========================================================

def create_experiment_tracker():

    project_root = Path(__file__).resolve().parent

    database_path = (
        project_root
        / "data"
        / "context_experiments.db"
    )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Bypass the normal constructor to avoid selecting
    # the production performance.db database.
    tracker = PerformanceTracker.__new__(
        PerformanceTracker
    )

    tracker.database_path = database_path

    tracker.initialize_database()
    tracker.initialize_telemetry_schema()

    return tracker


# ==========================================================
# SYNTHETIC CONVERSATION HISTORY
# ==========================================================

def build_synthetic_history():

    messages = [
        {
            "role": "system",
            "content": (
                "You are JARVIS, a reliable personal AI assistant. "
                "Answer accurately and use conversation history "
                "when relevant."
            )
        }
    ]

    # Older information used to examine whether
    # context trimming removes relevant facts.
    messages.extend([
        {
            "role": "user",
            "content": (
                "For this project, remember that the internal "
                "prototype codename is Project Falcon and its "
                "initial target platform is Windows."
            )
        },
        {
            "role": "assistant",
            "content": (
                "Understood. The prototype codename is Project Falcon, "
                "and its initial target platform is Windows."
            )
        }
    ])

    # Add realistic but mostly unrelated historical exchanges.
    for number in range(1, 16):

        messages.append({
            "role": "user",
            "content": (
                f"Let's discuss development topic {number}. "
                "Explain how a software project can be organized, "
                "how modules should communicate, how developers "
                "can debug failures, and how documentation helps "
                "maintain a reliable application. "
            ) * 3
        })

        messages.append({
            "role": "assistant",
            "content": (
                f"Development topic {number} should be handled "
                "with clear module boundaries, predictable interfaces, "
                "meaningful error handling, and repeatable tests. "
                "Keep implementation decisions documented and "
                "validate changes before integrating them. "
            ) * 3
        })

    # Identical current question for both A and B.
    messages.append({
        "role": "user",
        "content": (
            "What is the prototype codename and its initial "
            "target platform?"
        )
    })

    return messages


# ==========================================================
# BUILD A/B INPUTS
# ==========================================================

def build_ab_inputs():

    history = build_synthetic_history()

    budget_manager = ContextBudgetManager(
        max_tokens=MAX_TOKENS,
        chars_per_token=CHARS_PER_TOKEN
    )

    # Condition A: no context trimming.
    unbudgeted_messages = history

    # Condition B: apply the context budget.
    budgeted_messages = budget_manager.fit_messages(
        history
    )

    return (
        unbudgeted_messages,
        budgeted_messages,
        budget_manager
    )


# ==========================================================
# DISPLAY INPUT COMPARISON
# ==========================================================

def display_input_comparison(
    unbudgeted_messages,
    budgeted_messages,
    budget_manager
):

    unbudgeted_tokens = (
        budget_manager.estimate_messages_tokens(
            unbudgeted_messages
        )
    )

    budgeted_tokens = (
        budget_manager.estimate_messages_tokens(
            budgeted_messages
        )
    )

    print("\n========== CONTEXT INPUT COMPARISON ==========")

    print(f"Model: {MODEL}")
    print(f"Configured budget: {MAX_TOKENS} estimated tokens")

    print("\nCondition A - Unbudgeted")
    print(f"Messages: {len(unbudgeted_messages)}")
    print(f"Estimated tokens: {unbudgeted_tokens}")

    print("\nCondition B - Budgeted")
    print(f"Messages: {len(budgeted_messages)}")
    print(f"Estimated tokens: {budgeted_tokens}")

    removed_tokens = unbudgeted_tokens - budgeted_tokens

    print("\nReduction")
    print(f"Estimated tokens removed: {removed_tokens}")

    if unbudgeted_tokens > 0:

        reduction_percent = (
            removed_tokens / unbudgeted_tokens
        ) * 100

        print(
            f"Estimated reduction: "
            f"{reduction_percent:.2f}%"
        )

    print("\nOldest retained message in Condition B:")

    if len(budgeted_messages) > 1:
        print(budgeted_messages[1]["content"][:200])
    else:
        print("No historical message retained.")

    print("\n==============================================")


# ==========================================================
# EXPERIMENTAL OLLAMA SERVICE
# ==========================================================

def create_experiment_ollama_service(tracker):

    # Bypass normal initialization because it creates
    # a tracker connected to production performance.db.
    service = OllamaService.__new__(OllamaService)

    service.model = MODEL
    service.url = "http://localhost:11434/api/chat"
    service.timeout = 180
    service.keep_alive = "30m"

    # Route all inference measurements to the experiment DB.
    service.performance_tracker = tracker

    return service


# ==========================================================
# RUN ONE INFERENCE
# ==========================================================

def run_inference(service, condition, messages):

    run_id = str(uuid.uuid4())

    print(f"\n========== {condition} ==========")
    print(f"Run ID: {run_id}")
    print(f"Sending {len(messages)} messages to Ollama...")

    response_parts = []

    for chunk in service.generate_response_stream(
        messages,
        run_id=run_id
    ):
        response_parts.append(chunk)

    response_text = "".join(response_parts)

    print("\nModel response:")
    print(response_text)

    return run_id, response_text


# ==========================================================
# RETRIEVE ACTUAL OLLAMA METRICS
# ==========================================================

def display_actual_metrics(run_id, database_path):

    with sqlite3.connect(database_path) as connection:

        row = connection.execute("""
            SELECT
                prompt_tokens,
                generated_tokens,
                ttft_seconds,
                total_seconds,
                prompt_seconds,
                generation_seconds,
                load_seconds
            FROM performance_runs
            WHERE run_id = ?
        """, (run_id,)).fetchone()

    if row is None:
        raise RuntimeError(
            f"No performance record found for run {run_id}"
        )

    (
        prompt_tokens,
        generated_tokens,
        ttfc,
        total,
        prompt_time,
        generation_time,
        load_time
    ) = row

    print("\nActual Ollama metrics:")

    print(f"Prompt tokens: {prompt_tokens}")
    print(f"Generated tokens: {generated_tokens}")
    print(f"Time to first content: {ttfc:.3f}s")
    print(f"Total streaming time: {total:.3f}s")
    print(f"Prompt processing: {prompt_time:.3f}s")
    print(f"Generation: {generation_time:.3f}s")
    print(f"Model loading: {load_time:.3f}s")


# ==========================================================
# A/B EXPERIMENT - THREE PAIRED TRIALS
# ==========================================================

def run_ab_experiment(
    tracker,
    unbudgeted_messages,
    budgeted_messages
):

    service = create_experiment_ollama_service(tracker)

    # Warm-up is excluded from the measured A/B trials.
    print("\nWarming up the model...")

    warmup_messages = [
        {
            "role": "user",
            "content": "Reply with the single word READY."
        }
    ]

    warmup_response = service.generate_response(
        warmup_messages
    )

    if not warmup_response:
        raise RuntimeError("Ollama warm-up failed.")

    print("Warm-up completed.")

    # Three paired trials with alternating execution order.
    # This helps reduce the effect of order and thermal variation.
    trials = [
        [
            ("CONDITION A - UNBUDGETED", unbudgeted_messages),
            ("CONDITION B - BUDGETED", budgeted_messages)
        ],
        [
            ("CONDITION B - BUDGETED", budgeted_messages),
            ("CONDITION A - UNBUDGETED", unbudgeted_messages)
        ],
        [
            ("CONDITION A - UNBUDGETED", unbudgeted_messages),
            ("CONDITION B - BUDGETED", budgeted_messages)
        ]
    ]

    for trial_number, conditions in enumerate(trials, start=1):

        print(f"\n\n========== TRIAL {trial_number} ==========")

        for condition, messages in conditions:

            run_id, response = run_inference(
                service,
                condition,
                messages
            )

            display_actual_metrics(
                run_id,
                tracker.database_path
            )

            if not response:
                raise RuntimeError(
                    f"{condition} returned an empty response."
                )

            print("\n----------------------------------------------")

            # Short pause between measured runs.
            time.sleep(3)

        print(
            f"\n========== TRIAL {trial_number} COMPLETE =========="
        )

    print("\nAll three A/B trials completed.")


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    tracker = create_experiment_tracker()

    (
        unbudgeted_messages,
        budgeted_messages,
        budget_manager
    ) = build_ab_inputs()

    display_input_comparison(
        unbudgeted_messages,
        budgeted_messages,
        budget_manager
    )

    run_ab_experiment(
        tracker,
        unbudgeted_messages,
        budgeted_messages
    )
