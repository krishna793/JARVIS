
"""
JARVIS Semantic Retrieval - Corrected Threshold Calibration

Run from the JARVIS project root:
    python tests/benchmark_semantic_thresholds.py

Uses an isolated temporary SQLite database.
Does not modify production data or production threshold.
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from memory.memory_manager import MemoryManager
from memory.semantic_conversation_retriever import SemanticConversationRetriever
from services.embedding_service import EmbeddingService
from services.conversation_indexer import ConversationIndexer


THRESHOLDS = [
    0.20, 0.25, 0.30, 0.35, 0.375, 0.40, 0.425,
    0.45, 0.475, 0.50, 0.55, 0.60, 0.65
]

PRODUCTION_LIMIT = 5


CONVERSATIONS = [
    ("GPU Performance",
     "How can I improve local AI model speed?",
     "Use GPU acceleration, optimize model size, and monitor inference performance."),

    ("API Latency",
     "How can I reduce API response time?",
     "Optimize request handling, reduce overhead, and profile latency."),

    ("Streaming",
     "How can I stream generated text to users?",
     "Use streaming responses to display generated tokens as they arrive."),

    ("Security",
     "How can I protect sensitive information stored locally?",
     "Use encryption, access controls, and secure storage practices."),

    ("Network Security",
     "How can I secure network communication?",
     "Use TLS, authentication, firewalls, and secure network configurations."),

    ("File Backup",
     "How should I back up important files?",
     "Maintain regular backups and verify that restoration works."),

    ("Software Testing",
     "How can I improve Python code reliability?",
     "Use unit tests, integration tests, regression tests, and automated validation."),

    ("Persistent Database",
     "How should JARVIS store information permanently?",
     "Use a persistent database with reliable storage and retrieval."),

    ("Conversation Memory",
     "How can JARVIS remember previous conversations?",
     "Store conversation turns and retrieve relevant context when needed."),

    ("Task Scheduling",
     "How can JARVIS schedule tasks?",
     "Use a task scheduler to execute tasks at specified times."),

    ("Python Learning",
     "What Python concepts should I learn?",
     "Study Python fundamentals, functions, OOP, files, and libraries."),

    ("Java Learning",
     "What Java concepts should I learn?",
     "Study collections, multithreading, OOP, and data structures."),

    ("Teaching Preferences",
     "How should programming concepts be explained?",
     "Use detailed explanations, practical examples, and exercises."),

    ("Machine Learning",
     "How do machine learning models learn?",
     "Models learn patterns from training data through optimization."),

    ("Application Security",
     "How can I secure an application?",
     "Use authentication, authorization, input validation, and encryption."),

    ("Study Planning",
     "How should I organize my study schedule?",
     "Create a structured timetable with revision and practice sessions."),
]


QUERIES = [
    {
        "query": "How can I improve the speed of my local AI model?",
        "expected": ["GPU Performance"],
        "negative": False,
    },
    {
        "query": "How do I reduce the delay before users see generated text?",
        "expected": ["Streaming"],
        "negative": False,
    },
    {
        "query": "How can I protect information stored on my computer?",
        "expected": ["Security", "File Backup"],
        "negative": False,
    },
    {
        "query": "How can I improve the reliability of my Python code?",
        "expected": ["Software Testing"],
        "negative": False,
    },
    {
        "query": "How should JARVIS manage information?",
        "expected": [
            "Persistent Database",
            "Conversation Memory",
            "Security",
        ],
        "negative": False,
    },
    {
        "query": "What should I learn for software development?",
        "expected": ["Python Learning", "Java Learning"],
        "negative": False,
    },
    {
        "query": "How can I make my application more reliable?",
        "expected": [
            "Software Testing",
            "API Latency",
            "Network Security",
        ],
        "negative": False,
    },
    {
        "query": "Give me a recipe for chocolate cake.",
        "expected": [],
        "negative": True,
    },
    {
        "query": "What are the best tourist attractions in Paris?",
        "expected": [],
        "negative": True,
    },
    {
        "query": "Explain the history of ancient Egyptian civilization.",
        "expected": [],
        "negative": True,
    },
    {
        "query": "What is the capital of Australia?",
        "expected": [],
        "negative": True,
    },
]


def calculate_metrics(all_results, threshold):
    tp = 0
    fp = 0
    fn = 0

    top1_correct = 0
    recall_at_3_correct = 0
    reciprocal_rank_sum = 0

    positive_queries = 0
    negative_queries = 0
    negative_false_positives = 0

    for query_data, candidates in zip(QUERIES, all_results):

        # Apply threshold first, then production result limit.
        accepted = [
            result for result in candidates
            if result["similarity"] >= threshold
        ][:PRODUCTION_LIMIT]

        returned_titles = [result["title"] for result in accepted]

        if query_data["negative"]:
            negative_queries += 1

            if accepted:
                negative_false_positives += 1
                fp += len(accepted)

            continue

        positive_queries += 1

        expected = set(query_data["expected"])
        returned = set(returned_titles)

        relevant_returned = returned & expected
        irrelevant_returned = returned - expected
        missing_expected = expected - returned

        tp += len(relevant_returned)
        fp += len(irrelevant_returned)
        fn += len(missing_expected)

        # Top-1 accuracy.
        if returned_titles and returned_titles[0] in expected:
            top1_correct += 1

        # Recall@3: inspect only the first three accepted results.
        top_three = set(returned_titles[:3])

        if top_three & expected:
            recall_at_3_correct += 1

        # Mean Reciprocal Rank.
        for rank, title in enumerate(returned_titles, start=1):
            if title in expected:
                reciprocal_rank_sum += 1 / rank
                break

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negative_fpr": (
            negative_false_positives / negative_queries
            if negative_queries else 0.0
        ),
        "top1": (
            top1_correct / positive_queries
            if positive_queries else 0.0
        ),
        "recall_at_3": (
            recall_at_3_correct / positive_queries
            if positive_queries else 0.0
        ),
        "mrr": (
            reciprocal_rank_sum / positive_queries
            if positive_queries else 0.0
        ),
    }


def main():
    print("=" * 80)
    print("JARVIS SEMANTIC THRESHOLD CALIBRATION V2")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as temp_dir:

        database_path = Path(temp_dir) / "threshold_benchmark.db"

        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = database_path
        memory.initialize_database()

        title_by_id = {}

        print("\nCreating benchmark conversations...")

        for title, user_message, assistant_message in CONVERSATIONS:
            conversation_id = memory.create_conversation(title)

            memory.save_conversation_turn(
                conversation_id,
                user_message,
                assistant_message,
            )

            title_by_id[conversation_id] = title

        embedding_service = EmbeddingService()

        indexer = ConversationIndexer(
            memory,
            embedding_service,
        )

        print("Indexing conversations...")
        indexer.index_pending_conversations()

        print("Indexing status:", indexer.get_indexing_status())

        # Collect candidates at threshold 0.0.
        # Thresholds are evaluated offline afterward.
        retriever = SemanticConversationRetriever(
            memory,
            embedding_service,
            similarity_threshold=0.0,
        )

        all_results = []

        print("\nCollecting similarity scores...")

        for query_data in QUERIES:

            matches = retriever.retrieve(
                query_data["query"],
                limit=len(CONVERSATIONS),
            )

            normalized = []

            for match in matches:
                normalized.append({
                    "title": title_by_id.get(
                        match["conversation_id"],
                        "Unknown",
                    ),
                    "similarity": match["similarity"],
                })

            all_results.append(normalized)

            print(f"\nQuery: {query_data['query']}")

            for result in normalized:
                print(
                    f"  {result['title']:<25}"
                    f"{result['similarity']:.4f}"
                )

        print("\n" + "=" * 110)
        print("CORRECTED THRESHOLD CALIBRATION RESULTS")
        print("=" * 110)

        print(
            f"{'Threshold':<11}"
            f"{'TP':<6}"
            f"{'FP':<6}"
            f"{'FN':<6}"
            f"{'Precision':<11}"
            f"{'Recall':<9}"
            f"{'F1':<9}"
            f"{'Neg FPR':<10}"
            f"{'Top-1':<9}"
            f"{'Recall@3':<11}"
            f"{'MRR':<9}"
        )

        for threshold in THRESHOLDS:

            metrics = calculate_metrics(
                all_results,
                threshold,
            )

            print(
                f"{threshold:<11.3f}"
                f"{metrics['tp']:<6}"
                f"{metrics['fp']:<6}"
                f"{metrics['fn']:<6}"
                f"{metrics['precision']:<11.3f}"
                f"{metrics['recall']:<9.3f}"
                f"{metrics['f1']:<9.3f}"
                f"{metrics['negative_fpr']:<10.3f}"
                f"{metrics['top1']:<9.3f}"
                f"{metrics['recall_at_3']:<11.3f}"
                f"{metrics['mrr']:<9.3f}"
            )

        print("\n" + "=" * 80)
        print("BENCHMARK CONFIGURATION")
        print("=" * 80)
        print(f"Conversations: {len(CONVERSATIONS)}")
        print(f"Queries: {len(QUERIES)}")
        print(f"Production retrieval limit: {PRODUCTION_LIMIT}")
        print("Production threshold: 0.35 (unchanged)")
        print("Production database: untouched")
        print("=" * 80)


if __name__ == "__main__":
    main()
