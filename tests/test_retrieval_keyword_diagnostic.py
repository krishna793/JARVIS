"""
JARVIS Keyword Matching and Ranking Diagnostic

Uses a temporary SQLite database; does not modify data/jarvis.db
or production source files.

Run from the JARVIS project root:
    .\\.venv\\Scripts\\python.exe test_retrieval_keyword_diagnostic.py
"""
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


def add_conversation(memory, title, user_content, assistant_content):
    conversation_id = memory.create_conversation(title)
    memory.save_conversation_turn(
        conversation_id, user_content, assistant_content
    )
    return conversation_id


def print_results(label, query, results):
    print("\\n" + "-" * 68)
    print(label)
    print("Query:", query)
    if not results:
        print("Results: NONE")
        return
    print(f"Results returned: {len(results)}")
    for rank, result in enumerate(results, start=1):
        print(f"\\nRank: {rank}")
        print(f"Title: {result['title']}")
        print(f"Score: {result['score']}")
        print(f"Conversation ID: {result['conversation_id']}")
        print(f"User: {result['user_content']}")
        print(f"Assistant: {result['assistant_content']}")


def main():
    with tempfile.TemporaryDirectory(
        prefix="jarvis_keyword_diagnostic_"
    ) as temporary_directory:
        database_path = Path(temporary_directory) / "keyword_test.db"
        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = database_path
        memory.initialize_database()
        retriever = ConversationRetriever(memory)

        jarvis_id = add_conversation(
            memory,
            "JARVIS Offline Architecture",
            "How should JARVIS operate when internet access is unavailable?",
            "JARVIS should continue operating locally without requiring "
            "an internet connection."
        )

        payment_id = add_conversation(
            memory,
            "Payment Gateway Resilience",
            "Explain how the payment gateway handles an offline network.",
            "Its architecture queues payment transactions during outages "
            "and synchronizes them later."
        )

        partial_id = add_conversation(
            memory,
            "Local Device Connectivity",
            "How does a local device behave when the network is unavailable?",
            "The device stores its settings locally."
        )

        print("=" * 68)
        print("JARVIS KEYWORD MATCHING AND RANKING DIAGNOSTIC")
        print("=" * 68)
        print("Production retriever: unchanged")
        print("Database: temporary isolated SQLite database")
        print(f"JARVIS conversation ID: {jarvis_id}")
        print(f"Payment conversation ID: {payment_id}")
        print(f"Partial-overlap conversation ID: {partial_id}")

        query_1 = "JARVIS local device network connectivity"
        results_1 = retriever.retrieve_turns(query_1, limit=10)
        print_results("TEST 1 - PARTIAL KEYWORD OVERLAP", query_1, results_1)

        query_2 = "Explain offline network architecture"
        results_2 = retriever.retrieve_turns(query_2, limit=10)
        print_results(
            "TEST 2 - ALL TOKENS MATCH, BUT MEANING IS UNRELATED",
            query_2, results_2
        )
        payment_returned = any(
            result["conversation_id"] == payment_id for result in results_2
        )
        print(
            "\\nPayment conversation returned for architecture query:",
            payment_returned
        )

        query_3 = "JARVIS offline network architecture"
        results_3 = retriever.retrieve_turns(query_3, limit=10)
        print_results(
            "TEST 3 - ENTITY TERM RESTRICTS THE MATCH",
            query_3, results_3
        )
        jarvis_returned = any(
            result["conversation_id"] == jarvis_id for result in results_3
        )
        payment_returned_for_jarvis = any(
            result["conversation_id"] == payment_id for result in results_3
        )

        print("\\n" + "=" * 68)
        print("DIAGNOSTIC SUMMARY")
        print("=" * 68)
        print(
            "Test 1: Partial-overlap conversation returned:",
            any(result["conversation_id"] == partial_id for result in results_1)
        )
        print(
            "Test 2: Semantically unrelated payment conversation returned:",
            payment_returned
        )
        print("Test 3: JARVIS conversation returned:", jarvis_returned)
        print(
            "Test 3: Payment conversation returned:",
            payment_returned_for_jarvis
        )
        print(
            "\\nInterpretation:\\n"
            "- Test 1 demonstrates the strict all-token requirement.\\n"
            "- Test 2 checks whether token overlap across both sides of a "
            "turn can qualify an unrelated conversation.\\n"
            "- Test 3 checks whether a distinguishing entity term filters "
            "that unrelated conversation.\\n"
            "\\nThese are controlled examples, not a general accuracy score."
        )


if __name__ == "__main__":
    main()
