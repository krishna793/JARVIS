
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


def validate_dataset_labels():
    """Fail early if a test case references a conversation absent from DATASET."""
    available_titles = {item["title"] for item in DATASET}
    missing_titles = sorted({
        title
        for case in TEST_CASES
        for title in case["expected"]
        if title not in available_titles
    })
    if missing_titles:
        raise ValueError(
            "Benchmark label error: expected conversation title(s) not present "
            f"in DATASET: {missing_titles}"
        )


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
# 5. RELEVANCE-GATE CALIBRATION
# ============================================================

BASE_THRESHOLD = 0.35
ABSOLUTE_THRESHOLDS = [0.35, 0.375, 0.40, 0.425, 0.45, 0.475, 0.50]
MARGIN_VALUES = [0.00, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]


def evaluate_gate(raw_results, title_to_id, mode, threshold, margin):
    records = []
    category_records = defaultdict(list)

    for case, candidates in zip(TEST_CASES, raw_results):
        expected_ids = {title_to_id[name] for name in case["expected"]}
        ordered = sorted(candidates, key=lambda item: item["similarity"], reverse=True)
        top_score = ordered[0]["similarity"] if ordered else float("-inf")

        if mode == "absolute":
            accepted = [item for item in ordered if item["similarity"] >= threshold]
        elif mode == "margin":
            accepted = ordered if top_score >= BASE_THRESHOLD + margin else []
            accepted = [item for item in accepted if item["similarity"] >= BASE_THRESHOLD]
        elif mode == "combined":
            accepted = ordered if top_score >= threshold + margin else []
            accepted = [item for item in accepted if item["similarity"] >= threshold]
        else:
            raise ValueError(f"Unknown gate mode: {mode}")

        accepted = accepted[:RETRIEVAL_LIMIT]
        metrics = calculate_query_metrics(accepted, expected_ids)
        record = {"category": case["category"], "query": case["query"],
                  "expected": case["expected"], "results": accepted, "metrics": metrics}
        records.append(record)
        category_records[case["category"]].append(record)

    summary = calculate_summary([r["metrics"] for r in records])
    positives = [r for r in records if r["expected"]]
    negatives = [r for r in records if not r["expected"]]
    summary.update({
        "top1": sum(r["metrics"]["top1"] for r in positives) / len(positives),
        "recall3": sum(r["metrics"]["recall3"] for r in positives) / len(positives),
        "mrr": sum(r["metrics"]["mrr"] for r in positives) / len(positives),
        "negative_rejection": sum(r["metrics"]["rejected"] for r in negatives) / len(negatives),
        "records": records,
        "categories": category_records,
        "mode": mode, "threshold": threshold, "margin": margin
    })
    return summary


def print_table(title, results):
    print("\\n" + "=" * 118)
    print(title)
    print("=" * 118)
    print(f"{'Gate':<12}{'Threshold':<12}{'Margin':<10}{'Precision':<12}{'Recall':<10}{'F1':<10}"
          f"{'Top-1':<10}{'Recall@3':<12}{'MRR':<10}{'Neg Reject':<12}{'TP/FP/FN'}")
    for r in results:
        print(f"{r['mode']:<12}{r['threshold']:<12.3f}{r['margin']:<10.3f}"
              f"{r['precision']:<12.3f}{r['recall']:<10.3f}{r['f1']:<10.3f}"
              f"{r['top1']:<10.3f}{r['recall3']:<12.3f}{r['mrr']:<10.3f}"
              f"{r['negative_rejection']:<12.3f}{r['tp']}/{r['fp']}/{r['fn']}")


def print_diagnostics(result, id_to_title):
    print("\\n" + "=" * 118)
    print(f"DIAGNOSTICS: {result['mode']} threshold={result['threshold']:.3f}, margin={result['margin']:.3f}")
    print("=" * 118)
    for r in result["records"]:
        if (not r["expected"] and r["results"]) or (r["expected"] and not r["results"]):
            names = [id_to_title.get(x["conversation_id"], "Unknown") + f" ({x['similarity']:.3f})" for x in r["results"]]
            print(f"\\n[{r['category']}] {r['query']}\\nExpected: {r['expected']}\\nReturned: {names or 'NONE'}")


def main():
    validate_dataset_labels()

    print("=" * 118)
    print("JARVIS RELEVANCE-GATE CALIBRATION BENCHMARK")
    print("=" * 118)
    print(f"Conversations: {len(DATASET)} | Queries: {len(TEST_CASES)} | Candidate pool: 16")
    print("This benchmark does not modify production memory or retrieval settings.")

    with tempfile.TemporaryDirectory() as temp_dir:
        memory = create_test_memory(Path(temp_dir) / "relevance_gate.db")
        title_to_id = seed_dataset(memory)
        id_to_title = {value: key for key, value in title_to_id.items()}
        embedding_service = EmbeddingService()
        indexer = ConversationIndexer(memory, embedding_service)
        print("\\nIndexing benchmark conversations...")
        print(indexer.index_pending_conversations())

        retriever = SemanticConversationRetriever(memory, embedding_service, similarity_threshold=0.0)
        raw_results = []
        for case in TEST_CASES:
            raw_results.append(retriever.retrieve(case["query"], limit=len(DATASET)))

        absolute = [evaluate_gate(raw_results, title_to_id, "absolute", t, 0.0)
                    for t in ABSOLUTE_THRESHOLDS]
        margins = [evaluate_gate(raw_results, title_to_id, "margin", BASE_THRESHOLD, m)
                   for m in MARGIN_VALUES]
        combined = [evaluate_gate(raw_results, title_to_id, "combined", t, m)
                    for t in ABSOLUTE_THRESHOLDS for m in MARGIN_VALUES]

        print_table("ABSOLUTE SIMILARITY GATE", absolute)
        print_table("TOP-SCORE CONFIDENCE-MARGIN GATE", margins)
        print_table("COMBINED GATE — ALL CONFIGURATIONS", combined)

        # Select the combined configuration with highest F1; tie-break on Recall@3, then precision.
        best = max(combined, key=lambda r: (r["f1"], r["recall3"], r["precision"]))
        print_diagnostics(best, id_to_title)
        print("\\n" + "=" * 118)
        print("BEST COMBINED CONFIGURATION")
        print(f"Threshold={best['threshold']:.3f}, margin={best['margin']:.3f}, "
              f"F1={best['f1']:.3f}, precision={best['precision']:.3f}, "
              f"recall={best['recall']:.3f}, negative rejection={best['negative_rejection']:.3f}")
        print("Note: best-on-this-dataset is exploratory, not a production setting.")
        print("Production database and threshold were not changed.")


if __name__ == "__main__":
    main()
