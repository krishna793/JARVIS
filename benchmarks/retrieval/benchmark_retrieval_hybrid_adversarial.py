
import sys
import tempfile
from pathlib import Path
from collections import defaultdict

# Ensure the project root is importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory.memory_manager import MemoryManager
from memory.semantic_conversation_retriever import (
    SemanticConversationRetriever
)
from memory.conversation_retriever import ConversationRetriever
from memory.hybrid_conversation_retriever import HybridConversationRetriever
from services.embedding_service import EmbeddingService
from services.conversation_indexer import ConversationIndexer


# ============================================================
# 1. DATASET — SAME 16 CONVERSATIONS AS V1
# ============================================================

DATASET = [
    {
        "title": "GPU Performance",
        "user": "How can I measure GPU acceleration during Ollama inference?",
        "assistant": "Monitor GPU utilization, VRAM usage and token generation speed."
    },
    {
        "title": "Streaming",
        "user": "Why does JARVIS stream responses instead of waiting?",
        "assistant": "Streaming displays generated chunks immediately and reduces perceived latency."
    },
    {
        "title": "API Latency",
        "user": "How can I reduce latency in API requests?",
        "assistant": "Measure network delays, optimize request handling and reduce unnecessary processing."
    },
    {
        "title": "Software Testing",
        "user": "Why do we need automated tests?",
        "assistant": "Automated tests detect regressions and verify expected behaviour."
    },
    {
        "title": "File Backup",
        "user": "How should important project files be backed up?",
        "assistant": "Maintain versioned backups and verify that restoration works."
    },
    {
        "title": "Security",
        "user": "How should JARVIS protect sensitive local information?",
        "assistant": "Apply access controls, secure storage and explicit permissions."
    },
    {
        "title": "Persistent Database",
        "user": "Why did we choose SQLite for persistent memory?",
        "assistant": "SQLite provides structured queries and reliable transactions."
    },
    {
        "title": "Conversation Memory",
        "user": "How should JARVIS remember previous conversations?",
        "assistant": "Archive complete exchanges and retrieve relevant information when needed."
    },
    {
        "title": "Python Learning",
        "user": "I am learning Python for AI engineering and automation.",
        "assistant": "Python will be used to build JARVIS services and AI components."
    },
    {
        "title": "Java Learning",
        "user": "I am learning Java object-oriented programming and multithreading.",
        "assistant": "Java concepts include classes, objects, inheritance and thread synchronization."
    },
    {
        "title": "JARVIS Connectivity",
        "user": "JARVIS must operate completely offline without internet.",
        "assistant": "The architecture requires fully local operation."
    },
    {
        "title": "Android Integration",
        "user": "I want JARVIS to work on Windows and Android.",
        "assistant": "The system should eventually support a Windows PC and Android companion."
    },
    {
        "title": "Teaching Preferences",
        "user": "Explain programming commands and code step by step.",
        "assistant": "The teaching approach should explain what code does and why."
    },
    {
        "title": "Task Scheduling",
        "user": "How can JARVIS manage scheduled tasks?",
        "assistant": "Use a scheduler to execute approved tasks at configured times."
    },
    {
        "title": "Network Security",
        "user": "How can network connections be protected against unauthorized access?",
        "assistant": "Use authentication, encryption and carefully configured network permissions."
    },
    {
        "title": "Machine Learning",
        "user": "How do machine learning models learn patterns from training data?",
        "assistant": "Models optimize parameters using training examples and a learning algorithm."
    },
]


# ============================================================
# 2. TEST CASES — SAME 50 QUERIES AS V1
# ============================================================

TEST_CASES = [
    # PARAPHRASE: 12
    {
        "category": "Paraphrase",
        "query": "My local language model takes too long to generate answers.",
        "expected": ["GPU Performance"]
    },
    {
        "category": "Paraphrase",
        "query": "How do I make inference faster on my computer?",
        "expected": ["GPU Performance"]
    },
    {
        "category": "Paraphrase",
        "query": "The server takes too much time to respond to requests.",
        "expected": ["API Latency"]
    },
    {
        "category": "Paraphrase",
        "query": "I want users to see the answer while it is being generated.",
        "expected": ["Streaming"]
    },
    {
        "category": "Paraphrase",
        "query": "How do I prevent someone from accessing my private files?",
        "expected": ["Security"]
    },
    {
        "category": "Paraphrase",
        "query": "What is a good way to preserve copies of important documents?",
        "expected": ["File Backup"]
    },
    {
        "category": "Paraphrase",
        "query": "How do I find bugs before releasing my Python application?",
        "expected": ["Software Testing"]
    },
    {
        "category": "Paraphrase",
        "query": "I need data to remain available even after restarting JARVIS.",
        "expected": ["Persistent Database"]
    },
    {
        "category": "Paraphrase",
        "query": "Can my assistant recall things we discussed last week?",
        "expected": ["Conversation Memory"]
    },
    {
        "category": "Paraphrase",
        "query": "I want certain operations to execute automatically at specific times.",
        "expected": ["Task Scheduling"]
    },
    {
        "category": "Paraphrase",
        "query": "I want to become better at writing programs using Python.",
        "expected": ["Python Learning"]
    },
    {
        "category": "Paraphrase",
        "query": "How can I understand how algorithms learn from examples?",
        "expected": ["Machine Learning"]
    },

    # SIMILAR TOPIC: 10
    {
        "category": "Similar-topic",
        "query": "How do I make an application respond faster by reducing network delays?",
        "expected": ["API Latency"]
    },
    {
        "category": "Similar-topic",
        "query": "How can I improve GPU performance in a machine learning application?",
        "expected": ["GPU Performance"]
    },
    {
        "category": "Similar-topic",
        "query": "How do I protect my application from unauthorised API requests?",
        "expected": ["Network Security"]
    },
    {
        "category": "Similar-topic",
        "query": "How can I encrypt communication between two computers?",
        "expected": ["Network Security"]
    },
    {
        "category": "Similar-topic",
        "query": "How do I test whether my backup system restores files correctly?",
        "expected": ["File Backup", "Software Testing"]
    },
    {
        "category": "Similar-topic",
        "query": "How do I write automated tests for a database-backed application?",
        "expected": ["Software Testing", "Persistent Database"]
    },
    {
        "category": "Similar-topic",
        "query": "How can I learn Java multithreading to build faster applications?",
        "expected": ["Java Learning"]
    },
    {
        "category": "Similar-topic",
        "query": "How should I schedule recurring database backups?",
        "expected": ["Task Scheduling", "File Backup"]
    },
    {
        "category": "Similar-topic",
        "query": "How can I teach programming through practical coding exercises?",
        "expected": ["Teaching Preferences"]
    },
    {
        "category": "Similar-topic",
        "query": "How can I organise my learning timetable for Python and Java?",
        "expected": ["Python Learning", "Java Learning"]
    },

    # UNRELATED: 10
    {
        "category": "Unrelated",
        "query": "Give me a recipe for homemade chocolate brownies.",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "What are the best tourist attractions in Paris?",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "Explain the history of ancient Egyptian civilization.",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "What is the capital city of Australia?",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "Suggest some vegetarian dinner recipes.",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "Why does the Moon have different phases?",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "Who won the last FIFA World Cup?",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "How do I grow tomatoes in my garden?",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "Explain the difference between democracy and monarchy.",
        "expected": []
    },
    {
        "category": "Unrelated",
        "query": "What are the rules of badminton doubles?",
        "expected": []
    },

    # AMBIGUOUS: 10
    {
        "category": "Ambiguous",
        "query": "How should JARVIS manage its data?",
        "expected": ["Persistent Database", "Conversation Memory"]
    },
    {
        "category": "Ambiguous",
        "query": "How can I make my system safer?",
        "expected": ["Security", "Network Security"]
    },
    {
        "category": "Ambiguous",
        "query": "How can I improve application performance?",
        "expected": ["GPU Performance", "API Latency", "Software Testing"]
    },
    {
        "category": "Ambiguous",
        "query": "What should I study next?",
        "expected": ["Python Learning", "Java Learning"]
    },
    {
        "category": "Ambiguous",
        "query": "How can I make JARVIS more useful?",
        "expected": ["Conversation Memory", "Task Scheduling", "Persistent Database"]
    },
    {
        "category": "Ambiguous",
        "query": "How can I make my program more reliable?",
        "expected": ["Software Testing"]
    },
    {
        "category": "Ambiguous",
        "query": "How should I handle information?",
        "expected": ["Persistent Database", "Conversation Memory", "Security"]
    },
    {
        "category": "Ambiguous",
        "query": "How can I improve the user experience?",
        "expected": ["Streaming", "API Latency"]
    },
    {
        "category": "Ambiguous",
        "query": "How can I learn more effectively?",
        "expected": ["Python Learning", "Java Learning"]
    },
    {
        "category": "Ambiguous",
        "query": "How should I protect and preserve my data?",
        "expected": ["Security", "File Backup", "Persistent Database"]
    },

    # SHORT: 8
    {
        "category": "Short",
        "query": "Speed up inference.",
        "expected": ["GPU Performance"]
    },
    {
        "category": "Short",
        "query": "Reduce response delays.",
        "expected": ["API Latency"]
    },
    {
        "category": "Short",
        "query": "Show text progressively.",
        "expected": ["Streaming"]
    },
    {
        "category": "Short",
        "query": "Secure my files.",
        "expected": ["Security"]
    },
    {
        "category": "Short",
        "query": "Test my Python code.",
        "expected": ["Software Testing"]
    },
    {
        "category": "Short",
        "query": "Remember previous chats.",
        "expected": ["Conversation Memory"]
    },
    {
        "category": "Short",
        "query": "Learn Java.",
        "expected": ["Java Learning"]
    },
    {
        "category": "Short",
        "query": "Schedule my tasks.",
        "expected": ["Task Scheduling"]
    },
]


THRESHOLDS = [0.35, 0.40, 0.425]
RETRIEVAL_LIMIT = 5
DIAGNOSTIC_THRESHOLD = 0.40


# ============================================================
# 3. DATABASE SETUP
# ============================================================

def create_test_memory(database_path):
    memory = MemoryManager.__new__(MemoryManager)

    memory.database_path = Path(database_path)
    memory.database_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    memory.initialize_database()

    return memory


def seed_dataset(memory):
    title_to_id = {}

    for item in DATASET:
        conversation_id = memory.create_conversation(
            item["title"]
        )

        memory.save_conversation_turn(
            conversation_id,
            item["user"],
            item["assistant"]
        )

        title_to_id[item["title"]] = conversation_id

    return title_to_id


# ============================================================
# 4. METRICS
# ============================================================

def calculate_query_metrics(results, expected_ids):
    returned_ids = [
        result["conversation_id"]
        for result in results
    ]

    if not expected_ids:
        return {
            "tp": 0,
            "fp": len(returned_ids),
            "fn": 0,
            "top1": 0,
            "recall3": 0,
            "mrr": 0,
            "rejected": int(len(returned_ids) == 0)
        }

    returned_set = set(returned_ids)

    true_positives = len(returned_set & expected_ids)
    false_positives = len(returned_set - expected_ids)
    false_negatives = len(expected_ids - returned_set)

    relevant_ranks = [
        rank
        for rank, conversation_id in enumerate(
            returned_ids,
            start=1
        )
        if conversation_id in expected_ids
    ]

    top1 = int(
        bool(returned_ids)
        and returned_ids[0] in expected_ids
    )

    recall3 = int(
        any(
            conversation_id in expected_ids
            for conversation_id in returned_ids[:3]
        )
    )

    mrr = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0
    )

    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "top1": top1,
        "recall3": recall3,
        "mrr": mrr,
        "rejected": 0
    }


def calculate_summary(results_by_query):
    tp = sum(item["tp"] for item in results_by_query)
    fp = sum(item["fp"] for item in results_by_query)
    fn = sum(item["fn"] for item in results_by_query)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }


# ============================================================
# ============================================================
# 5. EVALUATE ALL THREE RETRIEVAL METHODS
# ============================================================

def evaluate_method(name, retriever, title_to_id, method):
    records = []
    category_records = defaultdict(list)

    for case in TEST_CASES:
        expected_ids = {title_to_id[title] for title in case["expected"]}

        if method == "lexical":
            results = retriever.retrieve_turns(
                case["query"], limit=RETRIEVAL_LIMIT
            )
        else:
            results = retriever.retrieve(
                case["query"], limit=RETRIEVAL_LIMIT
            )

        normalized_results = []
        for item in results:
            normalized = dict(item)
            normalized.setdefault(
                "title",
                next(
                    (title for title, cid in title_to_id.items()
                     if cid == item["conversation_id"]),
                    "Unknown"
                )
            )
            normalized_results.append(normalized)

        metrics = calculate_query_metrics(normalized_results, expected_ids)
        record = {
            "category": case["category"],
            "query": case["query"],
            "expected": case["expected"],
            "results": normalized_results,
            "metrics": metrics
        }
        records.append(record)
        category_records[case["category"]].append(record)

    positives = [r for r in records if r["expected"]]
    negatives = [r for r in records if not r["expected"]]
    summary = calculate_summary([r["metrics"] for r in records])

    return {
        "name": name,
        "records": records,
        "categories": category_records,
        "top1": sum(r["metrics"]["top1"] for r in positives) / len(positives),
        "recall3": sum(r["metrics"]["recall3"] for r in positives) / len(positives),
        "mrr": sum(r["metrics"]["mrr"] for r in positives) / len(positives),
        "negative_rejection": sum(
            r["metrics"]["rejected"] for r in negatives
        ) / len(negatives),
        **summary
    }


# ============================================================
# 6. REPORTING
# ============================================================

def print_overall_results(results):
    print("\n" + "=" * 112)
    print("LEXICAL vs SEMANTIC vs HYBRID — OVERALL RESULTS")
    print("=" * 112)
    print(
        f"{'Method':<12}{'Precision':<12}{'Recall':<12}{'F1':<10}"
        f"{'Top-1':<10}{'Recall@3':<12}{'MRR':<10}"
        f"{'Neg Reject':<12}{'TP/FP/FN'}"
    )

    for result in results:
        print(
            f"{result['name']:<12}{result['precision']:<12.3f}"
            f"{result['recall']:<12.3f}{result['f1']:<10.3f}"
            f"{result['top1']:<10.3f}{result['recall3']:<12.3f}"
            f"{result['mrr']:<10.3f}{result['negative_rejection']:<12.3f}"
            f"{result['tp']}/{result['fp']}/{result['fn']}"
        )

    print("\nRanking metrics use positive queries only.")
    print("Negative rejection uses unrelated queries only.")
    print("Precision, recall and F1 use conversation-level matches.")


def print_category_results(results):
    print("\n" + "=" * 112)
    print("CATEGORY-WISE RESULTS")
    print("=" * 112)

    for category in results[0]["categories"]:
        print(f"\n{category}")
        for result in results:
            records = result["categories"][category]
            positives = [r for r in records if r["expected"]]
            negatives = [r for r in records if not r["expected"]]

            if positives:
                top1 = sum(r["metrics"]["top1"] for r in positives) / len(positives)
                recall3 = sum(r["metrics"]["recall3"] for r in positives) / len(positives)
                mrr = sum(r["metrics"]["mrr"] for r in positives) / len(positives)
                print(
                    f"  {result['name']:<10} Top-1={top1:.3f} "
                    f"Recall@3={recall3:.3f} MRR={mrr:.3f}"
                )

            if negatives:
                rejected = sum(r["metrics"]["rejected"] for r in negatives)
                print(f"  {result['name']:<10} Rejected={rejected}/{len(negatives)}")


def print_diagnostics(results, id_to_title):
    print("\n" + "=" * 112)
    print("QUERY-LEVEL DIAGNOSTICS")
    print("=" * 112)

    for index, case in enumerate(TEST_CASES):
        print(f"\n[{case['category']}] {case['query']}")
        print(f"Expected: {case['expected']}")

        for result in results:
            record = result["records"][index]
            returned = []

            for item in record["results"]:
                title = id_to_title.get(
                    item["conversation_id"], item.get("title", "Unknown")
                )
                if "similarity" in item:
                    score = f"{item['similarity']:.4f}"
                elif "rrf_score" in item:
                    score = f"RRF={item['rrf_score']:.5f}"
                else:
                    score = f"score={item.get('score', 0)}"
                returned.append(f"{title} ({score})")

            print(
                f"  {result['name']:<10}: "
                + (", ".join(returned) if returned else "NONE")
            )


# ============================================================
# 7. VALIDATION AND MAIN
# ============================================================

def validate_test_cases():
    available_titles = {item["title"] for item in DATASET}
    unknown_titles = sorted({
        title
        for case in TEST_CASES
        for title in case["expected"]
        if title not in available_titles
    })

    if unknown_titles:
        raise ValueError(
            "Unknown expected labels: " + ", ".join(unknown_titles)
        )
    if len(TEST_CASES) != 50:
        raise ValueError(f"Expected 50 test cases, found {len(TEST_CASES)}.")


def main():
    validate_test_cases()

    print("=" * 112)
    print("JARVIS ADVERSARIAL HYBRID RETRIEVAL BENCHMARK")
    print("=" * 112)
    print(f"Conversations: {len(DATASET)}")
    print(f"Queries: {len(TEST_CASES)}")
    print(f"Retrieval limit: {RETRIEVAL_LIMIT}")
    print("Semantic threshold: 0.350")
    print("Production threshold and database will not be changed.")

    with tempfile.TemporaryDirectory() as temp_dir:
        database_path = Path(temp_dir) / "hybrid_adversarial_benchmark.db"
        memory = create_test_memory(database_path)
        title_to_id = seed_dataset(memory)
        id_to_title = {cid: title for title, cid in title_to_id.items()}

        embedding_service = EmbeddingService()
        indexer = ConversationIndexer(memory, embedding_service)

        print("\nIndexing benchmark conversations...")
        print(indexer.get_indexing_status())
        print(indexer.index_pending_conversations())
        print(indexer.get_indexing_status())

        lexical = ConversationRetriever(memory)
        semantic = SemanticConversationRetriever(
            memory, embedding_service, similarity_threshold=0.35
        )
        hybrid = HybridConversationRetriever(lexical, semantic)

        results = [
            evaluate_method("LEXICAL", lexical, title_to_id, "lexical"),
            evaluate_method("SEMANTIC", semantic, title_to_id, "semantic"),
            evaluate_method("HYBRID", hybrid, title_to_id, "hybrid")
        ]

        print_overall_results(results)
        print_category_results(results)
        print_diagnostics(results, id_to_title)

        print("\n" + "=" * 112)
        print("BENCHMARK FINISHED")
        print("=" * 112)
        print("Production threshold was not changed.")
        print("Production database was not modified.")
        print("All benchmark data was stored in a temporary database.")


if __name__ == "__main__":
    main()
