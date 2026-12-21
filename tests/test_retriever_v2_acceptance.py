"""
JARVIS Retrieval V2 Acceptance Benchmark — Stage 1

Purpose:
    Establish measurable acceptance criteria for improved lexical retrieval.
    This file does NOT modify the production retriever.

Run from the JARVIS project root:
    .\.venv\Scripts\python.exe test_retriever_v2_acceptance.py

The script prints BASELINE versus TARGET for each scenario. It intentionally
does not fail the process when the current retriever misses a target.
"""

import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


def add_turn(memory, title, user_text, assistant_text):
    conversation_id = memory.create_conversation(title)
    memory.save_conversation_turn(
        conversation_id, user_text, assistant_text
    )
    return conversation_id


def run_case(retriever, label, query, expected_id, expected_behavior):
    results = retriever.retrieve_turns(query, limit=10)
    result_ids = [item["conversation_id"] for item in results]
    found = expected_id in result_ids

    print(f"\n{label}")
    print(f"Query: {query}")
    print(f"Expected behavior: {expected_behavior}")
    print(f"Expected conversation: {expected_id}")
    print(f"Returned IDs: {result_ids}")
    print(f"Expected conversation found: {found}")

    if results:
        print("Ranking:")
        for rank, item in enumerate(results, start=1):
            print(
                f"  {rank}. {item['title']} "
                f"(score={item['score']}, id={item['conversation_id']})"
            )

    return found, results


def main():
    with tempfile.TemporaryDirectory(
        prefix="jarvis_retriever_v2_acceptance_"
    ) as temp_dir:
        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = Path(temp_dir) / "acceptance.db"
        memory.initialize_database()

        retriever = ConversationRetriever(memory)

        # Target 1: A query with partial but meaningful lexical overlap.
        local_id = add_turn(
            memory,
            "JARVIS Local Runtime",
            "How should JARVIS behave when the network is unavailable?",
            "The assistant should continue running locally on the computer."
        )

        # Target 2: A high-overlap but unrelated exchange.
        payment_id = add_turn(
            memory,
            "Payment Gateway Resilience",
            "Explain how the payment gateway handles an offline network.",
            "Its architecture queues payment transactions during outages "
            "and synchronizes them later."
        )

        # Target 3: Correct result should outrank a weaker distractor.
        offline_id = add_turn(
            memory,
            "JARVIS Offline Requirement",
            "What is the connectivity requirement for JARVIS?",
            "JARVIS must operate completely offline without internet access."
        )

        add_turn(
            memory,
            "Network Monitoring",
            "How do we monitor network outages?",
            "A monitoring service records network availability and latency."
        )

        print("=" * 72)
        print("JARVIS RETRIEVER V2 ACCEPTANCE BENCHMARK")
        print("=" * 72)
        print("Stage: lexical retrieval improvement")
        print("Production code: unchanged")
        print("Database: isolated temporary SQLite database")
        print("\nTARGET DESIGN:")
        print("1. Partial overlap should retrieve a useful candidate.")
        print("2. Weak keyword overlap should not outrank a relevant result.")
        print("3. A clearly unrelated domain should not be accepted solely")
        print("   because several generic words overlap.")
        print("4. Existing exact-match retrieval must remain functional.")

        outcomes = []

        outcomes.append(run_case(
            retriever,
            "CASE 1 - PARTIAL LEXICAL MATCH",
            "JARVIS local computer without network",
            local_id,
            "Retrieve the local-runtime exchange despite incomplete token overlap."
        )[0])

        found, results = run_case(
            retriever,
            "CASE 2 - DOMAIN DISTRACTOR",
            "Explain offline network architecture",
            payment_id,
            "This is a diagnostic of the payment exchange's current eligibility."
        )
        outcomes.append(found)

        exact_found, exact_results = run_case(
            retriever,
            "CASE 3 - RELEVANT RESULT RANKING",
            "What is the connectivity requirement for JARVIS?",
            offline_id,
            "Retrieve the exact JARVIS offline requirement."
        )
        outcomes.append(exact_found)

        # Check whether the exact relevant result is ranked first.
        exact_ranked_first = bool(
            exact_results
            and exact_results[0]["conversation_id"] == offline_id
        )
        print("\nCASE 3 RANKING CHECK")
        print("Expected relevant conversation ranked first:", exact_ranked_first)
        outcomes.append(exact_ranked_first)

        print("\n" + "=" * 72)
        print("BASELINE SUMMARY")
        print("=" * 72)
        print("Case 1 partial-match retrieval:", outcomes[0])
        print("Case 2 payment exchange eligible:", outcomes[1])
        print("Case 3 exact recall:", outcomes[2])
        print("Case 3 correct result ranked first:", outcomes[3])
        print(
            "\nThese results describe the CURRENT implementation. "
            "They are not a pass/fail score for the future algorithm."
        )


if __name__ == "__main__":
    main()
