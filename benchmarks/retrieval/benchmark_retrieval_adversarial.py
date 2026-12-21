
"""
JARVIS Adversarial Semantic Retrieval Benchmark V1

Run from the JARVIS project root:
    python tests/benchmark_retrieval_adversarial.py

Uses an isolated temporary SQLite database.
Does not modify production data or configuration.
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


THRESHOLDS = [0.35, 0.40, 0.425]
RETRIEVAL_LIMIT = 5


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


# expected contains all acceptable conversation topics.
# An empty expected list means the query should retrieve no memory.

QUERIES = [
    # ---------------------------------------------------------
    # CATEGORY 1: RELEVANT PARAPHRASES (12)
    # ---------------------------------------------------------
    {
        "category": "Paraphrase",
        "query": "My local language model takes too long to generate answers.",
        "expected": ["GPU Performance"],
    },
    {
        "category": "Paraphrase",
        "query": "How do I make inference faster on my computer?",
        "expected": ["GPU Performance"],
    },
    {
        "category": "Paraphrase",
        "query": "The server takes too much time to respond to requests.",
        "expected": ["API Latency"],
    },
    {
        "category": "Paraphrase",
        "query": "I want users to see the answer while it is being generated.",
        "expected": ["Streaming"],
    },
    {
        "category": "Paraphrase",
        "query": "How do I prevent someone from accessing my private files?",
        "expected": ["Security"],
    },
    {
        "category": "Paraphrase",
        "query": "What is a good way to preserve copies of important documents?",
        "expected": ["File Backup"],
    },
    {
        "category": "Paraphrase",
        "query": "How do I find bugs before releasing my Python application?",
        "expected": ["Software Testing"],
    },
    {
        "category": "Paraphrase",
        "query": "I need data to remain available even after restarting JARVIS.",
        "expected": ["Persistent Database"],
    },
    {
        "category": "Paraphrase",
        "query": "Can my assistant recall things we discussed last week?",
        "expected": ["Conversation Memory"],
    },
    {
        "category": "Paraphrase",
        "query": "I want certain operations to execute automatically at specific times.",
        "expected": ["Task Scheduling"],
    },
    {
        "category": "Paraphrase",
        "query": "I want to become better at writing programs using Python.",
        "expected": ["Python Learning"],
    },
    {
        "category": "Paraphrase",
        "query": "How can I understand how algorithms learn from examples?",
        "expected": ["Machine Learning"],
    },

    # ---------------------------------------------------------
    # CATEGORY 2: SIMILAR-TOPIC DISTRACTORS (10)
    # ---------------------------------------------------------
    {
        "category": "Similar-topic",
        "query": "How do I make an application respond faster by reducing network delays?",
        "expected": ["API Latency"],
    },
    {
        "category": "Similar-topic",
        "query": "How can I improve GPU performance in a machine learning application?",
        "expected": ["GPU Performance"],
    },
    {
        "category": "Similar-topic",
        "query": "How do I protect my application from unauthorised API requests?",
        "expected": ["Application Security"],
    },
    {
        "category": "Similar-topic",
        "query": "How can I encrypt communication between two computers?",
        "expected": ["Network Security"],
    },
    {
        "category": "Similar-topic",
        "query": "How do I test whether my backup system restores files correctly?",
        "expected": ["File Backup", "Software Testing"],
    },
    {
        "category": "Similar-topic",
        "query": "How do I write automated tests for a database-backed application?",
        "expected": ["Software Testing", "Persistent Database"],
    },
    {
        "category": "Similar-topic",
        "query": "How can I learn Java multithreading to build faster applications?",
        "expected": ["Java Learning"],
    },
    {
        "category": "Similar-topic",
        "query": "How should I schedule recurring database backups?",
        "expected": ["Task Scheduling", "File Backup"],
    },
    {
        "category": "Similar-topic",
        "query": "How can I teach programming through practical coding exercises?",
        "expected": ["Teaching Preferences"],
    },
    {
        "category": "Similar-topic",
        "query": "How can I organise my learning timetable for Python and Java?",
        "expected": ["Study Planning", "Python Learning", "Java Learning"],
    },

    # ---------------------------------------------------------
    # CATEGORY 3: UNRELATED QUERIES (10)
    # ---------------------------------------------------------
    {
        "category": "Unrelated",
        "query": "Give me a recipe for homemade chocolate brownies.",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "What are the best tourist attractions in Paris?",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "Explain the history of ancient Egyptian civilization.",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "What is the capital city of Australia?",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "Suggest some vegetarian dinner recipes.",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "Why does the Moon have different phases?",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "Who won the last FIFA World Cup?",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "How do I grow tomatoes in my garden?",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "Explain the difference between democracy and monarchy.",
        "expected": [],
    },
    {
        "category": "Unrelated",
        "query": "What are the rules of badminton doubles?",
        "expected": [],
    },

    # ---------------------------------------------------------
    # CATEGORY 4: AMBIGUOUS QUERIES (10)
    # ---------------------------------------------------------
    {
        "category": "Ambiguous",
        "query": "How should JARVIS manage its data?",
        "expected": ["Persistent Database", "Conversation Memory"],
    },
    {
        "category": "Ambiguous",
        "query": "How can I make my system safer?",
        "expected": ["Security", "Network Security", "Application Security"],
    },
    {
        "category": "Ambiguous",
        "query": "How can I improve application performance?",
        "expected": ["GPU Performance", "API Latency", "Software Testing"],
    },
    {
        "category": "Ambiguous",
        "query": "What should I study next?",
        "expected": ["Python Learning", "Java Learning", "Study Planning"],
    },
    {
        "category": "Ambiguous",
        "query": "How can I make JARVIS more useful?",
        "expected": ["Conversation Memory", "Task Scheduling", "Persistent Database"],
    },
    {
        "category": "Ambiguous",
        "query": "How can I make my program more reliable?",
        "expected": ["Software Testing", "Application Security"],
    },
    {
        "category": "Ambiguous",
        "query": "How should I handle information?",
        "expected": ["Persistent Database", "Conversation Memory", "Security"],
    },
    {
        "category": "Ambiguous",
        "query": "How can I improve the user experience?",
        "expected": ["Streaming", "API Latency"],
    },
    {
        "category": "Ambiguous",
        "query": "How can I learn more effectively?",
        "expected": ["Python Learning", "Java Learning", "Study Planning"],
    },
    {
        "category": "Ambiguous",
        "query": "How should I protect and preserve my data?",
        "expected": ["Security", "File Backup", "Persistent Database"],
    },

    # ---------------------------------------------------------
    # CATEGORY 5: SHORT QUERIES (8)
    # ---------------------------------------------------------
    {
        "category": "Short",
        "query": "Speed up inference.",
        "expected": ["GPU Performance"],
    },
    {
        "category": "Short",
        "query": "Reduce response delays.",
        "expected": ["API Latency"],
    },
    {
        "category": "Short",
        "query": "Show text progressively.",
        "expected": ["Streaming"],
    },
    {
        "category": "Short",
        "query": "Secure my files.",
        "expected": ["Security"],
    },
    {
        "category": "Short",
        "query": "Test my Python code.",
        "expected": ["Software Testing"],
    },
    {
        "category": "Short",
        "query": "Remember previous chats.",
        "expected": ["Conversation Memory"],
    },
    {
        "category": "Short",
        "query": "Learn Java.",
        "expected": ["Java Learning"],
    },
    {
        "category": "Short",
        "query": "Schedule my tasks.",
        "expected": ["Task Scheduling"],
    },
]


def evaluate_query(query_data, candidates, threshold):
    accepted = [
        item for item in candidates
        if item["similarity"] >= threshold
    ][:RETRIEVAL_LIMIT]

    returned_titles = [item["title"] for item in accepted]
    expected = set(query_data["expected"])
    returned = set(returned_titles)

    if query_data["category"] == "Unrelated":
        return {
            "tp": 0,
            "fp": len(accepted),
            "fn": 0,
            "top1": 0,
            "recall_at_3": 0,
            "rr": 0,
            "rejected": len(accepted) == 0,
        }

    tp = len(returned & expected)
    fp = len(returned - expected)
    fn = len(expected - returned)

    top1 = int(
        bool(returned_titles)
        and returned_titles[0] in expected
    )

    recall_at_3 = int(
        bool(set(returned_titles[:3]) & expected)
    )

    reciprocal_rank = 0

    for rank, title in enumerate(returned_titles, start=1):
        if title in expected:
            reciprocal_rank = 1 / rank
            break

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "top1": top1,
        "recall_at_3": recall_at_3,
        "rr": reciprocal_rank,
        "rejected": False,
    }


def calculate_metrics(results):
    tp = sum(item["tp"] for item in results)
    fp = sum(item["fp"] for item in results)
    fn = sum(item["fn"] for item in results)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top1": sum(item["top1"] for item in results) / len(results),
        "recall_at_3": (
            sum(item["recall_at_3"] for item in results) / len(results)
        ),
        "mrr": sum(item["rr"] for item in results) / len(results),
    }


def main():
    print("=" * 90)
    print("JARVIS ADVERSARIAL RETRIEVAL BENCHMARK V1")
    print("=" * 90)

    print(f"Conversations: {len(CONVERSATIONS)}")
    print(f"Queries: {len(QUERIES)}")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Retrieval limit: {RETRIEVAL_LIMIT}")

    with tempfile.TemporaryDirectory() as temp_dir:
        database_path = Path(temp_dir) / "adversarial_benchmark.db"

        memory = MemoryManager.__new__(MemoryManager)
        memory.database_path = database_path
        memory.initialize_database()

        title_by_id = {}

        print("\nCreating conversations...")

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

        retriever = SemanticConversationRetriever(
            memory,
            embedding_service,
            similarity_threshold=0.0,
        )

        print("\nCollecting candidate results...")

        all_candidates = []

        for query_data in QUERIES:
            matches = retriever.retrieve(
                query_data["query"],
                limit=len(CONVERSATIONS),
            )

            candidates = []

            for match in matches:
                candidates.append({
                    "title": title_by_id.get(
                        match["conversation_id"],
                        "Unknown",
                    ),
                    "similarity": match["similarity"],
                })

            all_candidates.append(candidates)

        print("\n" + "=" * 90)
        print("OVERALL RESULTS")
        print("=" * 90)

        print(
            f"{'Threshold':<12}"
            f"{'Precision':<12}"
            f"{'Recall':<12}"
            f"{'F1':<10}"
            f"{'Top-1':<10}"
            f"{'Recall@3':<12}"
            f"{'MRR':<10}"
            f"{'Neg FPR':<10}"
        )

        for threshold in THRESHOLDS:
            results = [
                evaluate_query(query_data, candidates, threshold)
                for query_data, candidates in zip(QUERIES, all_candidates)
            ]

            metrics = calculate_metrics(results)

            unrelated_results = [
                result
                for query_data, result in zip(QUERIES, results)
                if query_data["category"] == "Unrelated"
            ]

            negative_fpr = (
                sum(not result["rejected"] for result in unrelated_results)
                / len(unrelated_results)
            )

            print(
                f"{threshold:<12.3f}"
                f"{metrics['precision']:<12.3f}"
                f"{metrics['recall']:<12.3f}"
                f"{metrics['f1']:<10.3f}"
                f"{metrics['top1']:<10.3f}"
                f"{metrics['recall_at_3']:<12.3f}"
                f"{metrics['mrr']:<10.3f}"
                f"{negative_fpr:<10.3f}"
            )

        print("\n" + "=" * 90)
        print("CATEGORY-WISE RESULTS")
        print("=" * 90)

        for threshold in THRESHOLDS:
            print(f"\nTHRESHOLD: {threshold:.3f}")

            for category in [
                "Paraphrase",
                "Similar-topic",
                "Unrelated",
                "Ambiguous",
                "Short",
            ]:
                category_results = [
                    evaluate_query(query_data, candidates, threshold)
                    for query_data, candidates in zip(QUERIES, all_candidates)
                    if query_data["category"] == category
                ]

                if category == "Unrelated":
                    rejected = sum(
                        result["rejected"]
                        for result in category_results
                    )

                    print(
                        f"  {category:<16} "
                        f"Rejected {rejected}/{len(category_results)}"
                    )
                else:
                    metrics = calculate_metrics(category_results)

                    print(
                        f"  {category:<16} "
                        f"Top-1={metrics['top1']:.3f} "
                        f"Recall={metrics['recall']:.3f} "
                        f"F1={metrics['f1']:.3f}"
                    )

        print("\n" + "=" * 90)
        print("QUERY-LEVEL DIAGNOSTICS AT THRESHOLD 0.400")
        print("=" * 90)

        diagnostic_threshold = 0.40

        for query_data, candidates in zip(QUERIES, all_candidates):
            result = evaluate_query(
                query_data,
                candidates,
                diagnostic_threshold,
            )

            accepted = [
                item for item in candidates
                if item["similarity"] >= diagnostic_threshold
            ][:RETRIEVAL_LIMIT]

            returned_titles = [item["title"] for item in accepted]

            print(f"\n[{query_data['category']}] {query_data['query']}")
            print("Expected:", query_data["expected"])
            print("Returned:", returned_titles)

            if query_data["category"] == "Unrelated":
                print(
                    "Status:",
                    "REJECTED" if result["rejected"] else "FALSE POSITIVE",
                )
            else:
                print(
                    "Status:",
                    "RELEVANT MATCH FOUND"
                    if result["tp"] > 0
                    else "RELEVANT MATCH MISSED",
                )

        print("\n" + "=" * 90)
        print("BENCHMARK FINISHED")
        print("=" * 90)
        print("Production threshold remains unchanged at 0.35.")
        print("Production database was not modified.")
        print("No production configuration was changed.")


if __name__ == "__main__":
    main()
