
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

from services.performance_tracker import PerformanceTracker
from services.context_budget import ContextBudgetManager
from services.ollama_service import OllamaService

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


# ==========================================================
# EXPERIMENT CONFIGURATION
# ==========================================================

MODEL = "qwen3.5:4b"

MAX_TOKENS = 1800
CHARS_PER_TOKEN = 4

QUERY = (
    "What was the original connectivity requirement for JARVIS?"
)

EXPECTED_FACT = "completely offline"

PROJECT_ROOT = Path(__file__).resolve().parent

MEMORY_DATABASE = (
    PROJECT_ROOT / "data" / "retrieval_context_memory.db"
)

PERFORMANCE_DATABASE = (
    PROJECT_ROOT / "data" / "retrieval_context_inference.db"
)


# ==========================================================
# ISOLATED EXPERIMENT MEMORY
# ==========================================================

def create_experiment_memory():

    MEMORY_DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    memory = MemoryManager.__new__(MemoryManager)

    memory.database_path = MEMORY_DATABASE

    memory.initialize_database()

    # Clear only this experiment's database.
    with memory._database_connection() as connection:

        connection.execute("DELETE FROM conversation_messages")
        connection.execute("DELETE FROM conversations")
        connection.execute("DELETE FROM memories")

    return memory


# ==========================================================
# SEED ARCHIVED CONVERSATION
# ==========================================================

def seed_archived_conversation(memory):

    conversation_id = memory.create_conversation(
        "Original JARVIS Connectivity Requirement"
    )

    # The old information we want retrieval to recover.
    memory.save_conversation_turn(
        conversation_id,
        (
            "Remember the original connectivity requirement "
            "for JARVIS: it must operate completely offline "
            "without depending on internet connectivity."
        ),
        (
            "Understood. JARVIS must operate completely offline "
            "and must not depend on internet connectivity."
        )
    )

    # Add unrelated exchanges after the important old fact.
    for number in range(1, 26):

        memory.save_conversation_turn(
            conversation_id,
            (
                f"Discuss software engineering topic {number}. "
                + (
                    "Explain modular architecture, debugging, "
                    "testing, documentation, interface design, "
                    "and maintainability. "
                ) * 3
            ),
            (
                (
                    "Good software engineering requires "
                    "modularity, clear interfaces, meaningful "
                    "error handling, repeatable tests, and "
                    "maintainable documentation. "
                ) * 3
            )
        )

    print("Synthetic archived conversations created.")

    return conversation_id


# ==========================================================
# BUILD SYNTHETIC CURRENT HISTORY
# ==========================================================

def build_synthetic_history():

    messages = [
        {
            "role": "system",
            "content": (
                "You are JARVIS, a reliable personal AI assistant. "
                "Use the supplied conversation context to answer. "
                "If the required information is absent, explicitly "
                "say that you cannot determine it. Do not guess."
            )
        },
        {
            "role": "user",
            "content": (
                "Remember the original connectivity requirement "
                "for JARVIS: it must operate completely offline "
                "without depending on internet connectivity."
            )
        },
        {
            "role": "assistant",
            "content": (
                "Understood. JARVIS must operate completely offline "
                "and must not depend on internet connectivity."
            )
        }
    ]

    for number in range(1, 26):

        messages.append({
            "role": "user",
            "content": (
                f"Discuss software engineering topic {number}. "
                + (
                    "Explain modular architecture, debugging, "
                    "testing, documentation, interface design, "
                    "and maintainability. "
                ) * 3
            )
        })

        messages.append({
            "role": "assistant",
            "content": (
                (
                    "Good software engineering requires "
                    "modularity, clear interfaces, meaningful "
                    "error handling, repeatable tests, and "
                    "maintainable documentation. "
                ) * 3
            )
        })

    messages.append({
        "role": "user",
        "content": (
            QUERY
            + " Answer in one concise sentence."
        )
    })

    return messages


# ==========================================================
# BUILD A, B AND C
# ==========================================================

def build_conditions(memory):

    history = build_synthetic_history()

    budget_manager = ContextBudgetManager(
        max_tokens=MAX_TOKENS,
        chars_per_token=CHARS_PER_TOKEN
    )

    retriever = ConversationRetriever(memory)

    # A: Full history, without context trimming.
    condition_a = history

    # B: Context budgeting, without archived retrieval.
    condition_b = budget_manager.fit_messages(history)

    # Retrieve the old archived exchange.
    retrieved_turns = retriever.retrieve_turns(
        QUERY,
        limit=3
    )

    if not retrieved_turns:
        raise RuntimeError(
            "Retriever failed to find the original archived fact."
        )

    retrieved_context = "\n\n".join(
        (
            "Relevant archived conversation:\n"
            f"User asked: {turn['user_content']}\n"
            f"Assistant answered: {turn['assistant_content']}"
        )
        for turn in retrieved_turns
    )

    # C: Add retrieved information as a separate system message.
    history_with_retrieval = [
        history[0],
        {
            "role": "system",
            "content": retrieved_context
        },
        *history[1:]
    ]

    condition_c = budget_manager.fit_messages(
        history_with_retrieval
    )

    return (
        condition_a,
        condition_b,
        condition_c,
        budget_manager
    )


# ==========================================================
# VALIDATE EXPERIMENT INPUTS BEFORE INFERENCE
# ==========================================================

def contains_expected_fact(messages):

    combined = " ".join(
        message.get("content", "").lower()
        for message in messages
    )

    return EXPECTED_FACT in combined


def validate_conditions(a, b, c, budget_manager):

    print("\n========== EXPERIMENT INPUT VALIDATION ==========")

    conditions = [
        ("A - FULL HISTORY", a),
        ("B - CONTEXT BUDGET ONLY", b),
        ("C - RETRIEVAL + CONTEXT BUDGET", c)
    ]

    for name, messages in conditions:

        estimated_tokens = (
            budget_manager.estimate_messages_tokens(messages)
        )

        print(f"\n{name}")
        print(f"Messages: {len(messages)}")
        print(f"Estimated tokens: {estimated_tokens}")
        print(
            "Original fact retained:",
            contains_expected_fact(messages)
        )

    if not contains_expected_fact(a):
        raise AssertionError("Condition A lost the original fact.")

    if contains_expected_fact(b):
        raise AssertionError("Condition B still contains the original fact.")

    if not contains_expected_fact(c):
        raise AssertionError("Condition C failed to restore the fact.")

    print("\nAll three input conditions validated.")


# ==========================================================
# EXPERIMENT PERFORMANCE DATABASE
# ==========================================================

def create_experiment_tracker():

    PERFORMANCE_DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tracker = PerformanceTracker.__new__(
        PerformanceTracker
    )

    tracker.database_path = PERFORMANCE_DATABASE

    tracker.initialize_database()
    tracker.initialize_telemetry_schema()

    return tracker


# ==========================================================
# EXPERIMENTAL OLLAMA SERVICE
# ==========================================================

def create_experiment_ollama_service(tracker):

    service = OllamaService.__new__(OllamaService)

    service.model = MODEL
    service.url = "http://localhost:11434/api/chat"
    service.timeout = 180
    service.keep_alive = "30m"

    service.performance_tracker = tracker

    return service


# ==========================================================
# MODEL WARM-UP
# ==========================================================

def warm_up_model(service):

    print("\nWarming up Ollama model...")

    response = service.generate_response([
        {
            "role": "user",
            "content": "Reply with the single word READY."
        }
    ])

    if not response:
        raise RuntimeError("Ollama warm-up failed.")

    print("Warm-up completed.")


# ==========================================================
# RUN ONE INFERENCE
# ==========================================================

def run_inference(service, condition, messages):

    run_id = str(uuid.uuid4())

    print(f"\n========== {condition} ==========")
    print(f"Run ID: {run_id}")
    print(f"Messages sent: {len(messages)}")

    response_parts = []

    for chunk in service.generate_response_stream(
        messages,
        run_id=run_id
    ):
        response_parts.append(chunk)

    response_text = "".join(response_parts)

    if not response_text.strip():
        raise RuntimeError(
            f"{condition} returned an empty response."
        )

    print("\nModel response:")
    print(response_text)

    return run_id, response_text


# ==========================================================
# DISPLAY ACTUAL OLLAMA METRICS
# ==========================================================

def display_actual_metrics(run_id):

    with closing(
        sqlite3.connect(PERFORMANCE_DATABASE)
    ) as connection:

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
# RUN THE 15-TRIAL A/B/C RELIABILITY EXPERIMENT
# ==========================================================

TRIAL_ORDERS = [
    ["A", "B", "C"],
    ["B", "C", "A"],
    ["C", "A", "B"],
    ["A", "C", "B"],
    ["B", "A", "C"]
]

CONDITION_DETAILS = {
    "A": "CONDITION A - FULL HISTORY",
    "B": "CONDITION B - CONTEXT BUDGET ONLY",
    "C": "CONDITION C - RETRIEVAL + CONTEXT BUDGET"
}


def assess_response_for_manual_review(response):
    """
    A preliminary keyword screen only.

    It is not an authoritative correctness evaluator. Review every response
    manually before calculating or reporting accuracy.
    """

    text = response.lower()

    mentions_offline = (
        "offline" in text
        or "without internet" in text
        or "no internet" in text
        or "without network" in text
    )

    mentions_connectivity = (
        "internet" in text
        or "connectivity" in text
        or "network" in text
    )

    if mentions_offline and mentions_connectivity:
        return "LIKELY SUPPORTS EXPECTED FACT - MANUAL REVIEW"

    return "REQUIRES MANUAL REVIEW"


def run_experiment(tracker, a, b, c):

    service = create_experiment_ollama_service(tracker)

    # One warm-up is excluded from the 15 measured trials.
    warm_up_model(service)

    condition_messages = {
        "A": a,
        "B": b,
        "C": c
    }

    results = []

    print("\n" + "=" * 65)
    print("STARTING 15 MEASURED INFERENCE TRIALS")
    print("Five trials per condition; order is balanced across rounds.")
    print("=" * 65)

    for round_number, order in enumerate(TRIAL_ORDERS, start=1):

        print("\n" + "#" * 65)
        print(f"ROUND {round_number} - ORDER: {' -> '.join(order)}")
        print("#" * 65)

        for condition_key in order:

            condition_name = CONDITION_DETAILS[condition_key]
            messages = condition_messages[condition_key]

            run_id, response = run_inference(
                service,
                condition_name,
                messages
            )

            display_actual_metrics(run_id)

            screening_label = assess_response_for_manual_review(response)

            results.append({
                "round": round_number,
                "condition": condition_key,
                "condition_name": condition_name,
                "run_id": run_id,
                "response": response,
                "screening_label": screening_label
            })

            print("\nPreliminary response screening:")
            print(screening_label)
            print("This is not a final correctness judgement.")
            print("\n" + "-" * 65)

            # A short pause separates requests; it does not guarantee
            # identical operating-system or hardware conditions.
            time.sleep(2)

    print("\n" + "=" * 65)
    print("15-TRIAL EXPERIMENT COMPLETE")
    print("=" * 65)

    for condition_key in ("A", "B", "C"):

        condition_results = [
            result for result in results
            if result["condition"] == condition_key
        ]

        flagged = sum(
            "LIKELY SUPPORTS EXPECTED FACT" in result["screening_label"]
            for result in condition_results
        )

        print(
            f"Condition {condition_key}: {len(condition_results)} trials; "
            f"{flagged} preliminarily flagged for manual review"
        )

    print("\nINDIVIDUAL RESPONSE REVIEW")
    print("-" * 65)

    for result in results:
        print(
            f"Round {result['round']} | Condition {result['condition']} | "
            f"Run ID: {result['run_id']}"
        )
        print(f"Screening: {result['screening_label']}")
        print(f"Response: {result['response']}")
        print("-" * 65)

    print(
        "\nIMPORTANT: Manually judge all 15 responses before calculating "
        "accuracy. The keyword screen is not measured accuracy."
    )

    return results


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    print("=" * 55)
    print("JARVIS RETRIEVAL + CONTEXT BUDGET INFERENCE EXPERIMENT")
    print("=" * 55)

    memory = create_experiment_memory()

    seed_archived_conversation(memory)

    (
        condition_a,
        condition_b,
        condition_c,
        budget_manager
    ) = build_conditions(memory)

    validate_conditions(
        condition_a,
        condition_b,
        condition_c,
        budget_manager
    )

    tracker = create_experiment_tracker()

    run_experiment(
        tracker,
        condition_a,
        condition_b,
        condition_c
    )

    print("\nExperiment completed.")
