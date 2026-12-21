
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
# 1. CONTROLLED DATASET
# ============================================================

DATASET = [
    {
        "title": "JARVIS Connectivity",
        "user": "JARVIS must operate completely offline without internet.",
        "assistant": "The architecture requires fully local operation."
    },
    {
        "title": "Persistent Database",
        "user": "Why did we choose SQLite for persistent memory?",
        "assistant": "SQLite provides structured queries and reliable transactions."
    },
    {
        "title": "Python Learning",
        "user": "I am learning Python for AI engineering and automation.",
        "assistant": "Python will be used to build JARVIS services and AI components."
    },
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
        "title": "Teaching Preferences",
        "user": "Explain programming commands and code step by step.",
        "assistant": "The teaching approach should explain what code does and why."
    },
    {
        "title": "Android Integration",
        "user": "I want JARVIS to work on Windows and Android.",
        "assistant": "The system should eventually support a Windows PC and Android companion."
    },
    {
        "title": "Conversation Memory",
        "user": "How should JARVIS remember previous conversations?",
        "assistant": "Archive complete exchanges and retrieve relevant information when needed."
    },
    {
        "title": "File Backup",
        "user": "How should important project files be backed up?",
        "assistant": "Maintain versioned backups and verify that restoration works."
    },
    {
        "title": "Task Scheduling",
        "user": "How can JARVIS manage scheduled tasks?",
        "assistant": "Use a scheduler to execute approved tasks at configured times."
    },
    {
        "title": "Security",
        "user": "How should JARVIS protect sensitive local information?",
        "assistant": "Apply access controls, secure storage and explicit permissions."
    },
    {
        "title": "Software Testing",
        "user": "Why do we need automated tests?",
        "assistant": "Automated tests detect regressions and verify expected behaviour."
    }
]


# ============================================================
# 2. PARAPHRASED QUERIES
# ============================================================

PARAPHRASED_QUERIES = [
    ("What was the offline requirement?", "JARVIS Connectivity"),
    ("Why is SQLite used for storing information?", "Persistent Database"),
    ("What language am I studying for artificial intelligence?", "Python Learning"),
    ("How do we evaluate graphics processor performance?", "GPU Performance"),
    ("Why does the assistant display text while generating it?", "Streaming"),
    ("How should programming concepts be explained to me?", "Teaching Preferences"),
    ("Which devices should the assistant eventually run on?", "Android Integration"),
    ("How can the assistant recall earlier discussions?", "Conversation Memory"),
]


# ============================================================
# 3. KEYWORD QUERIES
# ============================================================

KEYWORD_QUERIES = [
    ("offline internet JARVIS", "JARVIS Connectivity"),
    ("SQLite persistent memory", "Persistent Database"),
    ("Python AI engineering automation", "Python Learning"),
    ("GPU acceleration Ollama inference", "GPU Performance"),
    ("stream responses generated chunks latency", "Streaming"),
    ("programming commands code step by step", "Teaching Preferences"),
    ("Windows Android companion", "Android Integration"),
    ("remember previous conversations", "Conversation Memory"),
]


# ============================================================
# 4. CREATE ISOLATED DATABASE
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
# 5. SEED DATASET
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
# 6. EVALUATION METRICS
# ============================================================

def evaluate(results, expected_id):
    ranks = [
        rank
        for rank, result in enumerate(results, start=1)
        if result["conversation_id"] == expected_id
    ]

    top1 = 1 if ranks and ranks[0] == 1 else 0
    recall_at_3 = 1 if ranks and ranks[0] <= 3 else 0
    reciprocal_rank = 1 / ranks[0] if ranks else 0

    return top1, recall_at_3, reciprocal_rank


# ============================================================
# 7. RUN RETRIEVAL TESTS
# ============================================================

def run_category(
    category_name,
    queries,
    retrievers,
    title_to_id,
    id_to_title
):
    metrics = {
        name: {
            "top1": 0,
            "recall3": 0,
            "mrr": 0
        }
        for name in retrievers
    }

    total = len(queries)

    print("\n" + "=" * 85)
    print(category_name)
    print("=" * 85)

    for query, expected_title in queries:
        expected_id = title_to_id[expected_title]

        print(f"\nQUERY: {query}")
        print(f"EXPECTED: {expected_title}")

        for name, retrieve in retrievers.items():
            results = retrieve(query, limit=3)

            top1, recall3, mrr = evaluate(
                results,
                expected_id
            )

            metrics[name]["top1"] += top1
            metrics[name]["recall3"] += recall3
            metrics[name]["mrr"] += mrr

            retrieved_titles = [
                id_to_title.get(
                    result["conversation_id"],
                    "Unknown"
                )
                for result in results
            ]

            top_result = (
                retrieved_titles[0]
                if retrieved_titles
                else "NONE"
            )

            print(
                f"{name:8} | "
                f"Top result: {top_result:25} | "
                f"Correct: {'YES' if top1 else 'NO'}"
            )

    print("\n" + "-" * 85)
    print(f"{'METHOD':<12}{'TOP-1':<12}{'RECALL@3':<12}{'MRR':<12}")
    print("-" * 85)

    for name, values in metrics.items():
        top1 = values["top1"] / total
        recall3 = values["recall3"] / total
        mrr = values["mrr"] / total

        print(
            f"{name:<12}"
            f"{top1:<12.2%}"
            f"{recall3:<12.2%}"
            f"{mrr:<12.3f}"
        )

    return metrics


# ============================================================
# 8. MAIN
# ============================================================

def main():
    with tempfile.TemporaryDirectory() as temp_dir:

        database_path = (
            Path(temp_dir) / "hybrid_benchmark.db"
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

        print("\nINDEXING DATASET")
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

        paraphrased_metrics = run_category(
            "PARAPHRASED QUERY BENCHMARK",
            PARAPHRASED_QUERIES,
            retrievers,
            title_to_id,
            id_to_title
        )

        keyword_metrics = run_category(
            "KEYWORD QUERY BENCHMARK",
            KEYWORD_QUERIES,
            retrievers,
            title_to_id,
            id_to_title
        )

        print("\n" + "=" * 85)
        print("BENCHMARK COMPLETED")
        print("=" * 85)

        print("\nInterpretation:")
        print("- Paraphrased queries test semantic understanding.")
        print("- Keyword queries test exact terminology matching.")
        print("- Hybrid combines both retrieval strategies.")
        print("- Compare results across both categories before tuning retrieval.")


if __name__ == "__main__":
    main()
