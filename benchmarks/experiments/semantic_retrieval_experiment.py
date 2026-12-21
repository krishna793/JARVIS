
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.semantic_conversation_retriever import (
    SemanticConversationRetriever
)
from services.embedding_service import EmbeddingService


def main():

    print("=" * 75)
    print("JARVIS - SEMANTIC RETRIEVAL STRESS TEST")
    print("=" * 75)

    with tempfile.TemporaryDirectory() as temp_directory:

        database_path = Path(temp_directory) / "semantic_stress_test.db"

        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = database_path
        memory.initialize_database()

        embedding_service = EmbeddingService(
            model="embeddinggemma:latest"
        )

        print(f"\nEmbedding model: {embedding_service.model}")

        # --------------------------------------------------
        # 1. TEST DATASET
        # --------------------------------------------------

        conversations = [
            {
                "title": "JARVIS Offline Architecture",
                "user": "JARVIS must operate completely offline.",
                "assistant": (
                    "JARVIS will run locally on Windows and "
                    "must not depend on external internet access."
                )
            },
            {
                "title": "JARVIS Memory Storage",
                "user": "How should JARVIS store conversation history?",
                "assistant": (
                    "SQLite persists conversations and allows "
                    "JARVIS to retrieve archived messages."
                )
            },
            {
                "title": "JARVIS Hardware Monitoring",
                "user": "How can JARVIS monitor computer hardware?",
                "assistant": (
                    "It can monitor CPU, RAM, GPU utilisation, "
                    "temperature and power consumption."
                )
            },
            {
                "title": "Student Finance Application",
                "user": "How should students track monthly expenses?",
                "assistant": (
                    "The application can categorise transactions, "
                    "track budgets and display spending summaries."
                )
            },
            {
                "title": "Football Training",
                "user": "How can a football player improve endurance?",
                "assistant": (
                    "Interval training, aerobic conditioning and "
                    "recovery sessions can improve endurance."
                )
            },
            {
                "title": "Python Error Logging",
                "user": "How should Python applications record errors?",
                "assistant": (
                    "The logging module can record errors, timestamps, "
                    "severity levels and diagnostic information."
                )
            },
            {
                "title": "Student Study Planning",
                "user": "How can students organise their study schedule?",
                "assistant": (
                    "A study timetable can allocate time to subjects, "
                    "revision sessions and practice exercises."
                )
            },
            {
                "title": "Application Security",
                "user": "How can an application protect user data?",
                "assistant": (
                    "Applications should use authentication, "
                    "authorisation, encryption and secure storage."
                )
            },
            {
                "title": "Database Performance",
                "user": "How can database queries be made faster?",
                "assistant": (
                    "Indexes, query optimisation and efficient "
                    "database access patterns improve performance."
                )
            },
            {
                "title": "Memory Foam Mattress",
                "user": "What makes memory foam mattresses comfortable?",
                "assistant": (
                    "Memory foam responds to body pressure and "
                    "temperature to provide cushioning and support."
                )
            },
            {
                "title": "Weather Forecasting",
                "user": "How are weather forecasts generated?",
                "assistant": (
                    "Meteorologists use atmospheric observations, "
                    "satellite data and numerical weather models."
                )
            }
        ]

        conversation_ids = {}

        print("\nCreating test conversations...")

        for conversation in conversations:

            conversation_id = memory.create_conversation(
                conversation["title"]
            )

            memory.save_conversation_turn(
                conversation_id,
                conversation["user"],
                conversation["assistant"]
            )

            conversation_ids[conversation["title"]] = conversation_id

        print(f"Created {len(conversations)} conversations.")

        # --------------------------------------------------
        # 2. GENERATE REAL EMBEDDINGS
        # --------------------------------------------------

        print("\nGenerating embeddings...")

        turns = memory.get_unembedded_conversation_turns(
            embedding_service.model
        )

        for turn in turns:

            complete_turn = (
                f"User: {turn['user_content']}\n"
                f"Assistant: {turn['assistant_content']}"
            )

            vector = embedding_service.embed(complete_turn)

            if vector is None:
                raise RuntimeError(
                    "Embedding generation failed."
                )

            memory.save_conversation_embedding(
                conversation_id=turn["conversation_id"],
                user_message_id=turn["user_message_id"],
                assistant_message_id=turn["assistant_message_id"],
                user_content=turn["user_content"],
                assistant_content=turn["assistant_content"],
                model=embedding_service.model,
                embedding=vector
            )

        stored = memory.get_conversation_embeddings(
            model=embedding_service.model
        )

        print(f"Stored embeddings: {len(stored)}")

        if len(stored) != len(conversations):
            raise RuntimeError("Embedding count mismatch.")

        titles_by_id = {
            conversation_ids[item["title"]]: item["title"]
            for item in conversations
        }

        # --------------------------------------------------
        # 3. STRESS TEST QUERIES
        # --------------------------------------------------

        tests = [

            # Paraphrases
            {
                "category": "PARAPHRASE",
                "query": "Can my assistant work when there is no internet?",
                "expected": ["JARVIS Offline Architecture"]
            },
            {
                "category": "PARAPHRASE",
                "query": "Where are previous chats saved?",
                "expected": ["JARVIS Memory Storage"]
            },
            {
                "category": "PARAPHRASE",
                "query": "How do I check my graphics card temperature?",
                "expected": ["JARVIS Hardware Monitoring"]
            },
            {
                "category": "PARAPHRASE",
                "query": "How can I control how much money I spend each month?",
                "expected": ["Student Finance Application"]
            },
            {
                "category": "PARAPHRASE",
                "query": "How can I build stamina for football matches?",
                "expected": ["Football Training"]
            },

            # Ambiguous queries: more than one result can be acceptable
            {
                "category": "AMBIGUOUS",
                "query": "How can I improve the performance of my computer?",
                "expected": [
                    "JARVIS Hardware Monitoring",
                    "Database Performance"
                ]
            },
            {
                "category": "AMBIGUOUS",
                "query": "How should I organise information for later use?",
                "expected": [
                    "JARVIS Memory Storage",
                    "Student Study Planning"
                ]
            },

            # Unrelated queries: ideally no results
            {
                "category": "UNRELATED",
                "query": "What causes earthquakes?",
                "expected": []
            },
            {
                "category": "UNRELATED",
                "query": "Explain the history of ancient Egypt.",
                "expected": []
            },
            {
                "category": "UNRELATED",
                "query": "How do I prepare a chocolate cake?",
                "expected": []
            },

            # Similar wording, different meaning
            {
                "category": "SEMANTIC CONFUSION",
                "query": "Which mattress material remembers body shape?",
                "expected": ["Memory Foam Mattress"]
            },
            {
                "category": "SEMANTIC CONFUSION",
                "query": "How do I record application errors in Python?",
                "expected": ["Python Error Logging"]
            }
        ]

        # --------------------------------------------------
        # 4. RUN EXPERIMENT
        # --------------------------------------------------

        threshold = 0.35

        retriever = SemanticConversationRetriever(
            memory_manager=memory,
            embedding_service=embedding_service,
            similarity_threshold=threshold
        )

        category_stats = {}

        total_correct = 0
        total_tests = len(tests)

        print("\n" + "=" * 75)
        print(f"RETRIEVAL RESULTS | THRESHOLD: {threshold}")
        print("=" * 75)

        for index, test in enumerate(tests, start=1):

            category = test["category"]
            expected_titles = test["expected"]

            print(f"\nTEST {index}: {category}")
            print(f"Query: {test['query']}")

            results = retriever.retrieve(
                test["query"],
                limit=len(conversations)
            )

            if results:

                for rank, result in enumerate(results, start=1):

                    title = titles_by_id.get(
                        result["conversation_id"],
                        "Unknown"
                    )

                    print(
                        f"  {rank}. {title} "
                        f"| Score: {result['similarity']:.4f}"
                    )

            else:
                print("  No results returned.")

            if expected_titles:

                actual_titles = [
                    titles_by_id.get(result["conversation_id"])
                    for result in results
                ]

                # For ambiguous queries, any acceptable result
                # in the returned ranking counts as a match.
                correct = any(
                    title in expected_titles
                    for title in actual_titles
                )

            else:

                # Unrelated queries should ideally return nothing.
                correct = len(results) == 0

            if correct:
                print("  PASS")
                total_correct += 1
            else:
                print("  FAIL")

            if category not in category_stats:
                category_stats[category] = {
                    "correct": 0,
                    "total": 0
                }

            category_stats[category]["total"] += 1

            if correct:
                category_stats[category]["correct"] += 1

        # --------------------------------------------------
        # 5. SUMMARY
        # --------------------------------------------------

        print("\n" + "=" * 75)
        print("STRESS TEST SUMMARY")
        print("=" * 75)

        print(f"Threshold: {threshold}")
        print(f"Total queries: {total_tests}")
        print(f"Passed: {total_correct}")
        print(f"Failed: {total_tests - total_correct}")

        print(
            f"Overall test pass rate: "
            f"{(total_correct / total_tests) * 100:.1f}%"
        )

        print("\nCategory breakdown:")

        for category, stats in category_stats.items():

            percentage = (
                stats["correct"] / stats["total"]
            ) * 100

            print(
                f"{category}: "
                f"{stats['correct']}/{stats['total']} "
                f"({percentage:.1f}%)"
            )

        print("\nExperiment completed.")


if __name__ == "__main__":
    main()
