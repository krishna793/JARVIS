"""
JARVIS Retrieval Robustness Diagnostic

This is a diagnostic, not a pass/fail unit-test suite.
It demonstrates how the current keyword retriever behaves with:
1. Paraphrased questions.
2. Information distributed across separate turns.
3. Semantically unrelated content with overlapping keywords.

It uses a temporary SQLite database and does not modify data/jarvis.db.

Run from the JARVIS project root:
    .\.venv\Scripts\python.exe test_retrieval_robustness.py
"""

import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


def add_conversation(memory, title, turns):
    conversation_id = memory.create_conversation(title)

    for user_content, assistant_content in turns:
        memory.save_conversation_turn(
            conversation_id,
            user_content,
            assistant_content
        )

    return conversation_id


def show_result(label, query, results, expected_id):
    retrieved_ids = [
        result["conversation_id"]
        for result in results
    ]

    found_expected = expected_id in retrieved_ids

    print(f"\n{label}")
    print(f"Query: {query}")
    print(f"Expected conversation ID: {expected_id}")
    print(f"Retrieved conversation IDs: {retrieved_ids}")
    print(f"Expected conversation retrieved: {found_expected}")

    if results:
        print("Top result title:", results[0]["title"])
        print("Top result score:", results[0]["score"])
        print("Top result user message:", results[0]["user_content"])
        print("Top result assistant message:", results[0]["assistant_content"])
    else:
        print("No results returned.")

    return found_expected


def main():

    with tempfile.TemporaryDirectory(
        prefix="jarvis_retrieval_robustness_"
    ) as temporary_directory:

        database_path = Path(temporary_directory) / "robustness.db"

        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = database_path
        memory.initialize_database()

        retriever = ConversationRetriever(memory)

        # --------------------------------------------------
        # Seed 1: Original wording about offline operation.
        # --------------------------------------------------
        offline_id = add_conversation(
            memory,
            "JARVIS Offline Architecture",
            [
                (
                    "What was the original connectivity requirement for JARVIS?",
                    "JARVIS must operate completely offline without depending "
                    "on internet connectivity."
                )
            ]
        )

        # --------------------------------------------------
        # Seed 2: Information deliberately split across turns.
        # --------------------------------------------------
        distributed_id = add_conversation(
            memory,
            "JARVIS Device and Runtime Decisions",
            [
                (
                    "Where should the core assistant run?",
                    "The core assistant should run locally on the Windows PC."
                ),
                (
                    "What is the mobile companion platform?",
                    "An Android application will act as the mobile companion."
                ),
                (
                    "What is the network dependency?",
                    "Core assistant functionality should not require internet access."
                )
            ]
        )

        # --------------------------------------------------
        # Seed 3: Semantically unrelated but keyword-overlapping
        # content. This is a deliberate distractor.
        # --------------------------------------------------
        distractor_id = add_conversation(
            memory,
            "Offline Payment Gateway Network Architecture",
            [
                (
                    "How does the payment gateway handle an offline network?",
                    "The payment gateway stores transactions locally when "
                    "the network is unavailable and synchronizes them later."
                )
            ]
        )

        print("=" * 68)
        print("JARVIS RETRIEVAL ROBUSTNESS DIAGNOSTIC")
        print("=" * 68)
        print("Production retriever: unchanged")
        print("Database: temporary isolated SQLite database")

        # Test 1: Paraphrase.
        paraphrase_query = (
            "Can JARVIS function without an external network connection?"
        )
        paraphrase_results = retriever.retrieve_turns(
            paraphrase_query,
            limit=5
        )
        paraphrase_found = show_result(
            "TEST 1 - PARAPHRASED QUESTION",
            paraphrase_query,
            paraphrase_results,
            offline_id
        )

        # Test 2: Distributed facts.
        # No single archived turn contains all the meaningful terms:
        # Android, Windows PC, and offline.
        distributed_query = (
            "Does the Android companion work with the offline Windows PC?"
        )
        distributed_results = retriever.retrieve_turns(
            distributed_query,
            limit=5
        )
        distributed_found = show_result(
            "TEST 2 - INFORMATION DISTRIBUTED ACROSS TURNS",
            distributed_query,
            distributed_results,
            distributed_id
        )

        # Test 3: Keyword overlap.
        # This query is about JARVIS, but the distractor is about payments.
        # It intentionally shares terms such as offline, network, and architecture.
        overlap_query = (
            "What is JARVIS's offline network architecture?"
        )
        overlap_results = retriever.retrieve_turns(
            overlap_query,
            limit=5
        )
        distractor_returned = distractor_id in [
            result["conversation_id"]
            for result in overlap_results
        ]

        print("\nTEST 3 - KEYWORD OVERLAP / IRRELEVANT RESULT")
        print(f"Query: {overlap_query}")
        print(f"Payment distractor ID: {distractor_id}")
        print(
            "Payment distractor retrieved:",
            distractor_returned
        )

        if overlap_results:
            print("Returned results:")
            for result in overlap_results:
                print(
                    f"- {result['title']} "
                    f"(score={result['score']}, "
                    f"conversation_id={result['conversation_id']})"
                )
        else:
            print("No results returned.")

        # --------------------------------------------------
        # Summary: these are observations, not test failures.
        # --------------------------------------------------
        print("\n" + "=" * 68)
        print("DIAGNOSTIC SUMMARY")
        print("=" * 68)
        print(
            "Paraphrase target retrieved:",
            paraphrase_found
        )
        print(
            "Distributed-information conversation retrieved:",
            distributed_found
        )
        print(
            "Unrelated payment distractor retrieved:",
            distractor_returned
        )

        print(
            "\nInterpretation:\n"
            "- A missed paraphrase suggests dependence on exact vocabulary.\n"
            "- A missed distributed query suggests the retriever cannot "
            "combine evidence across turns.\n"
            "- A returned payment distractor demonstrates keyword overlap "
            "can surface semantically unrelated material.\n"
            "\nThese observations do not automatically mean the retriever "
            "is defective in every use case. We will inspect the output "
            "before deciding whether to change its algorithm."
        )


if __name__ == "__main__":
    main()
