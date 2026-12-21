
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever
from memory.semantic_conversation_retriever import (
    SemanticConversationRetriever
)
from memory.hybrid_conversation_retriever import (
    HybridConversationRetriever
)
from services.embedding_service import EmbeddingService
from services.conversation_indexer import ConversationIndexer


# ============================================================
# 1. DATASET: RELEVANT CONVERSATIONS AND DISTRACTORS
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
# 2. ROBUSTNESS TEST CASES
#
# expected_titles:
#   One or more acceptable conversations.
#   An empty list means no conversation should be returned.
# ============================================================

TEST_CASES = [
    {
        "category": "SIMILAR-SOUNDING",
        "query": "How can I improve the speed of my local AI model?",
        "expected_titles": ["GPU Performance"]
    },
    {
        "category": "SIMILAR-SOUNDING",
        "query": "How do I reduce the delay before users see generated text?",
        "expected_titles": ["Streaming"]
    },
    {
        "category": "SIMILAR-SOUNDING",
        "query": "How can I protect information stored on my computer?",
        "expected_titles": ["Security", "File Backup"]
    },
    {
        "category": "SIMILAR-SOUNDING",
        "query": "How can I improve the reliability of my Python code?",
        "expected_titles": ["Software Testing"]
    },
    {
        "category": "AMBIGUOUS",
        "query": "How should JARVIS manage information?",
        "expected_titles": [
            "Persistent Database",
            "Conversation Memory",
            "Security"
        ]
    },
    {
        "category": "AMBIGUOUS",
        "query": "What should I learn for software development?",
        "expected_titles": [
            "Python Learning",
            "Java Learning"
        ]
    },
    {
        "category": "AMBIGUOUS",
        "query": "How can I make my application more reliable?",
        "expected_titles": [
            "Software Testing",
            "API Latency",
            "Network Security"
        ]
    },
    {
        "category": "NEGATIVE",
        "query": "Give me a recipe for chocolate cake.",
        "expected_titles": []
    },
    {
        "category": "NEGATIVE",
        "query": "What are the best tourist attractions in Paris?",
        "expected_titles": []
    },
    {
        "category": "NEGATIVE",
        "query": "Explain the history of ancient Egyptian civilization.",
        "expected_titles": []
    },
    {
        "category": "NEGATIVE",
        "query": "What is the capital of Australia?",
        "expected_titles": []
    },
]


# ============================================================
# 3. CREATE ISOLATED DATABASE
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


# ============================================================
# 4. SEED DATABASE
# ============================================================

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
# 5. METRICS
# ============================================================

def evaluate(results, expected_ids):
    retrieved_ids = [
        result["conversation_id"]
        for result in results
    ]

    # Negative query: no result should be returned.
    if not expected_ids:
        correct_rejection = len(results) == 0

        return {
            "top1": 0,
            "recall3": 0,
            "mrr": 0,
            "negative_correct": int(correct_rejection),
            "false_positive": int(not correct_rejection)
        }

    relevant_ranks = [
        rank
        for rank, conversation_id in enumerate(
            retrieved_ids,
            start=1
        )
        if conversation_id in expected_ids
    ]

    top1 = int(
        bool(relevant_ranks)
        and relevant_ranks[0] == 1
    )

    recall3 = int(
        any(
            conversation_id in expected_ids
            for conversation_id in retrieved_ids[:3]
        )
    )

    mrr = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0
    )

    return {
        "top1": top1,
        "recall3": recall3,
        "mrr": mrr,
        "negative_correct": 0,
        "false_positive": 0
    }


# ============================================================
# 6. RUN BENCHMARK
# ============================================================

def run_benchmark(retrievers, title_to_id, id_to_title):
    metrics = {
        name: {
            "top1": 0,
            "recall3": 0,
            "mrr": 0,
            "negative_correct": 0,
            "false_positive": 0
        }
        for name in retrievers
    }

    category_metrics = {}

    for case in TEST_CASES:
        category = case["category"]

        if category not in category_metrics:
            category_metrics[category] = {
                name: {
                    "correct": 0,
                    "total": 0
                }
                for name in retrievers
            }

        query = case["query"]

        expected_ids = {
            title_to_id[title]
            for title in case["expected_titles"]
        }

        print("\n" + "-" * 85)
        print(f"CATEGORY: {category}")
        print(f"QUERY: {query}")

        expected_display = (
            case["expected_titles"]
            if case["expected_titles"]
            else ["NO RELEVANT CONVERSATION"]
        )

        print(f"EXPECTED: {expected_display}")

        for name, retrieve in retrievers.items():
            results = retrieve(query, limit=3)

            result_metrics = evaluate(
                results,
                expected_ids
            )

            for key in metrics[name]:
                metrics[name][key] += result_metrics[key]

            if expected_ids:
                correct = result_metrics["top1"]
            else:
                correct = result_metrics["negative_correct"]

            category_metrics[category][name]["correct"] += correct
            category_metrics[category][name]["total"] += 1

            titles = [
                id_to_title.get(
                    result["conversation_id"],
                    "Unknown"
                )
                for result in results
            ]

            print(
                f"{name:8} | "
                f"Results: {titles if titles else 'NONE'} | "
                f"Correct: {'YES' if correct else 'NO'}"
            )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    total_positive = sum(
        1
        for case in TEST_CASES
        if case["expected_titles"]
    )

    total_negative = sum(
        1
        for case in TEST_CASES
        if not case["expected_titles"]
    )

    print("\n" + "=" * 85)
    print("OVERALL ROBUSTNESS RESULTS")
    print("=" * 85)

    print(
        f"{'METHOD':<12}"
        f"{'TOP-1':<12}"
        f"{'RECALL@3':<12}"
        f"{'MRR':<12}"
        f"{'NEG. REJECT':<14}"
        f"{'FALSE POS.':<12}"
    )

    for name, values in metrics.items():
        top1 = values["top1"] / total_positive
        recall3 = values["recall3"] / total_positive
        mrr = values["mrr"] / total_positive

        negative_rejection = (
            values["negative_correct"] / total_negative
            if total_negative
            else 0
        )

        false_positive = (
            values["false_positive"] / total_negative
            if total_negative
            else 0
        )

        print(
            f"{name:<12}"
            f"{top1:<12.2%}"
            f"{recall3:<12.2%}"
            f"{mrr:<12.3f}"
            f"{negative_rejection:<14.2%}"
            f"{false_positive:<12.2%}"
        )

    # --------------------------------------------------------
    # Category-level results
    # --------------------------------------------------------

    print("\n" + "=" * 85)
    print("CATEGORY ACCURACY")
    print("=" * 85)

    for category, methods in category_metrics.items():
        print(f"\n{category}")

        for name, values in methods.items():
            accuracy = (
                values["correct"] / values["total"]
                if values["total"]
                else 0
            )

            print(f"  {name:<10}: {accuracy:.2%}")


# ============================================================
# 7. MAIN
# ============================================================

def main():
    with tempfile.TemporaryDirectory() as temp_dir:
        database_path = (
            Path(temp_dir) / "robustness_benchmark.db"
        )

        memory = create_test_memory(database_path)

        title_to_id = seed_dataset(memory)

        id_to_title = {
            conversation_id: title
            for title, conversation_id in title_to_id.items()
        }

        embedding_service = EmbeddingService()

        indexer = ConversationIndexer(
            memory,
            embedding_service
        )

        print("\nINDEXING ROBUSTNESS DATASET")
        print(indexer.get_indexing_status())
        print(indexer.index_pending_conversations())
        print(indexer.get_indexing_status())

        lexical = ConversationRetriever(memory)

        semantic = SemanticConversationRetriever(
            memory,
            embedding_service
        )

        hybrid = HybridConversationRetriever(
            lexical,
            semantic
        )

        retrievers = {
            "LEXICAL": lexical.retrieve_turns,
            "SEMANTIC": semantic.retrieve,
            "HYBRID": hybrid.retrieve
        }

        run_benchmark(
            retrievers,
            title_to_id,
            id_to_title
        )

        print("\nRobustness benchmark completed.")


if __name__ == "__main__":
    main()
