import math
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory.memory_manager import MemoryManager
from memory.semantic_conversation_retriever import SemanticConversationRetriever
from services.embedding_service import EmbeddingService
from services.conversation_indexer import ConversationIndexer

DATASET = [{'title': 'GPU Performance', 'user': 'How can I measure GPU acceleration during Ollama inference?', 'assistant': 'Monitor GPU utilization, VRAM usage and token generation speed.'}, {'title': 'Streaming', 'user': 'Why does JARVIS stream responses instead of waiting?', 'assistant': 'Streaming displays generated chunks immediately and reduces perceived latency.'}, {'title': 'API Latency', 'user': 'How can I reduce latency in API requests?', 'assistant': 'Measure network delays, optimize request handling and reduce unnecessary processing.'}, {'title': 'Software Testing', 'user': 'Why do we need automated tests?', 'assistant': 'Automated tests detect regressions and verify expected behaviour.'}, {'title': 'File Backup', 'user': 'How should important project files be backed up?', 'assistant': 'Maintain versioned backups and verify that restoration works.'}, {'title': 'Security', 'user': 'How should JARVIS protect sensitive local information?', 'assistant': 'Apply access controls, secure storage and explicit permissions.'}, {'title': 'Persistent Database', 'user': 'Why did we choose SQLite for persistent memory?', 'assistant': 'SQLite provides structured queries and reliable transactions.'}, {'title': 'Conversation Memory', 'user': 'How should JARVIS remember previous conversations?', 'assistant': 'Archive complete exchanges and retrieve relevant information when needed.'}, {'title': 'Python Learning', 'user': 'I am learning Python for AI engineering and automation.', 'assistant': 'Python will be used to build JARVIS services and AI components.'}, {'title': 'Java Learning', 'user': 'I am learning Java object-oriented programming and multithreading.', 'assistant': 'Java concepts include classes, objects, inheritance and thread synchronization.'}, {'title': 'JARVIS Connectivity', 'user': 'JARVIS must operate completely offline without internet.', 'assistant': 'The architecture requires fully local operation.'}, {'title': 'Android Integration', 'user': 'I want JARVIS to work on Windows and Android.', 'assistant': 'The system should eventually support a Windows PC and Android companion.'}, {'title': 'Teaching Preferences', 'user': 'Explain programming commands and code step by step.', 'assistant': 'The teaching approach should explain what code does and why.'}, {'title': 'Task Scheduling', 'user': 'How can JARVIS manage scheduled tasks?', 'assistant': 'Use a scheduler to execute approved tasks at configured times.'}, {'title': 'Network Security', 'user': 'How can network connections be protected against unauthorized access?', 'assistant': 'Use authentication, encryption and carefully configured network permissions.'}, {'title': 'Machine Learning', 'user': 'How do machine learning models learn patterns from training data?', 'assistant': 'Models optimize parameters using training examples and a learning algorithm.'}]

TEST_CASES = [{'category': 'Paraphrase', 'query': 'My local language model takes too long to generate answers.', 'expected': ['GPU Performance']}, {'category': 'Paraphrase', 'query': 'How do I make inference faster on my computer?', 'expected': ['GPU Performance']}, {'category': 'Paraphrase', 'query': 'The server takes too much time to respond to requests.', 'expected': ['API Latency']}, {'category': 'Paraphrase', 'query': 'I want users to see the answer while it is being generated.', 'expected': ['Streaming']}, {'category': 'Paraphrase', 'query': 'How do I prevent someone from accessing my private files?', 'expected': ['Security']}, {'category': 'Paraphrase', 'query': 'What is a good way to preserve copies of important documents?', 'expected': ['File Backup']}, {'category': 'Paraphrase', 'query': 'How do I find bugs before releasing my Python application?', 'expected': ['Software Testing']}, {'category': 'Paraphrase', 'query': 'I need data to remain available even after restarting JARVIS.', 'expected': ['Persistent Database']}, {'category': 'Paraphrase', 'query': 'Can my assistant recall things we discussed last week?', 'expected': ['Conversation Memory']}, {'category': 'Paraphrase', 'query': 'I want certain operations to execute automatically at specific times.', 'expected': ['Task Scheduling']}, {'category': 'Paraphrase', 'query': 'I want to become better at writing programs using Python.', 'expected': ['Python Learning']}, {'category': 'Paraphrase', 'query': 'How can I understand how algorithms learn from examples?', 'expected': ['Machine Learning']}, {'category': 'Similar-topic', 'query': 'How do I make an application respond faster by reducing network delays?', 'expected': ['API Latency']}, {'category': 'Similar-topic', 'query': 'How can I improve GPU performance in a machine learning application?', 'expected': ['GPU Performance']}, {'category': 'Similar-topic', 'query': 'How do I protect my application from unauthorised API requests?', 'expected': ['Network Security']}, {'category': 'Similar-topic', 'query': 'How can I encrypt communication between two computers?', 'expected': ['Network Security']}, {'category': 'Similar-topic', 'query': 'How do I test whether my backup system restores files correctly?', 'expected': ['File Backup', 'Software Testing']}, {'category': 'Similar-topic', 'query': 'How do I write automated tests for a database-backed application?', 'expected': ['Software Testing', 'Persistent Database']}, {'category': 'Similar-topic', 'query': 'How can I learn Java multithreading to build faster applications?', 'expected': ['Java Learning']}, {'category': 'Similar-topic', 'query': 'How should I schedule recurring database backups?', 'expected': ['Task Scheduling', 'File Backup']}, {'category': 'Similar-topic', 'query': 'How can I teach programming through practical coding exercises?', 'expected': ['Teaching Preferences']}, {'category': 'Similar-topic', 'query': 'How can I organise my learning timetable for Python and Java?', 'expected': ['Python Learning', 'Java Learning']}, {'category': 'Unrelated', 'query': 'Give me a recipe for homemade chocolate brownies.', 'expected': []}, {'category': 'Unrelated', 'query': 'What are the best tourist attractions in Paris?', 'expected': []}, {'category': 'Unrelated', 'query': 'Explain the history of ancient Egyptian civilization.', 'expected': []}, {'category': 'Unrelated', 'query': 'What is the capital city of Australia?', 'expected': []}, {'category': 'Unrelated', 'query': 'Suggest some vegetarian dinner recipes.', 'expected': []}, {'category': 'Unrelated', 'query': 'Why does the Moon have different phases?', 'expected': []}, {'category': 'Unrelated', 'query': 'Who won the last FIFA World Cup?', 'expected': []}, {'category': 'Unrelated', 'query': 'How do I grow tomatoes in my garden?', 'expected': []}, {'category': 'Unrelated', 'query': 'Explain the difference between democracy and monarchy.', 'expected': []}, {'category': 'Unrelated', 'query': 'What are the rules of badminton doubles?', 'expected': []}, {'category': 'Ambiguous', 'query': 'How should JARVIS manage its data?', 'expected': ['Persistent Database', 'Conversation Memory']}, {'category': 'Ambiguous', 'query': 'How can I make my system safer?', 'expected': ['Security', 'Network Security']}, {'category': 'Ambiguous', 'query': 'How can I improve application performance?', 'expected': ['GPU Performance', 'API Latency', 'Software Testing']}, {'category': 'Ambiguous', 'query': 'What should I study next?', 'expected': ['Python Learning', 'Java Learning']}, {'category': 'Ambiguous', 'query': 'How can I make JARVIS more useful?', 'expected': ['Conversation Memory', 'Task Scheduling', 'Persistent Database']}, {'category': 'Ambiguous', 'query': 'How can I make my program more reliable?', 'expected': ['Software Testing']}, {'category': 'Ambiguous', 'query': 'How should I handle information?', 'expected': ['Persistent Database', 'Conversation Memory', 'Security']}, {'category': 'Ambiguous', 'query': 'How can I improve the user experience?', 'expected': ['Streaming', 'API Latency']}, {'category': 'Ambiguous', 'query': 'How can I learn more effectively?', 'expected': ['Python Learning', 'Java Learning']}, {'category': 'Ambiguous', 'query': 'How should I protect and preserve my data?', 'expected': ['Security', 'File Backup', 'Persistent Database']}, {'category': 'Short', 'query': 'Speed up inference.', 'expected': ['GPU Performance']}, {'category': 'Short', 'query': 'Reduce response delays.', 'expected': ['API Latency']}, {'category': 'Short', 'query': 'Show text progressively.', 'expected': ['Streaming']}, {'category': 'Short', 'query': 'Secure my files.', 'expected': ['Security']}, {'category': 'Short', 'query': 'Test my Python code.', 'expected': ['Software Testing']}, {'category': 'Short', 'query': 'Remember previous chats.', 'expected': ['Conversation Memory']}, {'category': 'Short', 'query': 'Learn Java.', 'expected': ['Java Learning']}, {'category': 'Short', 'query': 'Schedule my tasks.', 'expected': ['Task Scheduling']}]

SEMANTIC_THRESHOLD = 0.35
CANDIDATE_LIMIT = len(DATASET)
RETRIEVAL_LIMIT = 5
LEXICAL_WEIGHTS = [0.10, 0.20, 0.30, 0.40, 0.50]
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "how", "i", "in", "into", "is", "it", "me", "my", "of",
    "on", "or", "should", "the", "their", "them", "there", "these",
    "this", "to", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your"
}


def tokenize(text):
    return [
        token for token in re.findall(r"[a-zA-Z0-9]+", str(text).lower())
        if token not in STOP_WORDS
    ]


def create_test_memory(database_path):
    memory = MemoryManager.__new__(MemoryManager)
    memory.database_path = Path(database_path)
    memory.database_path.parent.mkdir(parents=True, exist_ok=True)
    memory.initialize_database()
    return memory


def seed_dataset(memory):
    title_to_id = {}
    for item in DATASET:
        conversation_id = memory.create_conversation(item["title"])
        memory.save_conversation_turn(
            conversation_id, item["user"], item["assistant"]
        )
        title_to_id[item["title"]] = conversation_id
    return title_to_id


def build_idf():
    documents = []
    for item in DATASET:
        text = " ".join((item["title"], item["user"], item["assistant"]))
        documents.append(set(tokenize(text)))

    document_count = len(documents)
    frequencies = Counter(
        token for document in documents for token in document
    )
    return {
        token: math.log(1 + (document_count / (1 + frequency)))
        for token, frequency in frequencies.items()
    }


def lexical_coverage(query, candidate, idf):
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0

    candidate_text = " ".join((
        candidate.get("title") or "",
        candidate.get("user_content") or "",
        candidate.get("assistant_content") or ""
    ))
    candidate_tokens = set(tokenize(candidate_text))

    total_weight = sum(idf.get(token, 1.0) for token in query_tokens)
    matched_weight = sum(
        idf.get(token, 1.0)
        for token in query_tokens
        if token in candidate_tokens
    )
    return matched_weight / total_weight if total_weight else 0.0


def calculate_metrics(results, expected_ids):
    returned_ids = [item["conversation_id"] for item in results]
    returned_set = set(returned_ids)

    tp = len(returned_set & expected_ids)
    fp = len(returned_set - expected_ids)
    fn = len(expected_ids - returned_set)

    relevant_ranks = [
        rank for rank, conversation_id in enumerate(returned_ids, 1)
        if conversation_id in expected_ids
    ]

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "top1": int(bool(returned_ids) and returned_ids[0] in expected_ids)
        if expected_ids else 0,
        "recall3": int(any(x in expected_ids for x in returned_ids[:3]))
        if expected_ids else 0,
        "mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "rejected": int(not returned_ids)
    }


def summarize(records):
    tp = sum(row["metrics"]["tp"] for row in records)
    fp = sum(row["metrics"]["fp"] for row in records)
    fn = sum(row["metrics"]["fn"] for row in records)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    positives = [row for row in records if row["expected_ids"]]
    negatives = [row for row in records if not row["expected_ids"]]

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top1": sum(row["metrics"]["top1"] for row in positives) / len(positives),
        "recall3": sum(row["metrics"]["recall3"] for row in positives) / len(positives),
        "mrr": sum(row["metrics"]["mrr"] for row in positives) / len(positives),
        "negative_rejection": (
            sum(row["metrics"]["rejected"] for row in negatives) / len(negatives)
            if negatives else 0.0
        ),
        "tp": tp, "fp": fp, "fn": fn
    }


def rerank_candidates(query, candidates, idf, lexical_weight):
    ranked = []
    for candidate in candidates:
        semantic_score = float(candidate["similarity"])
        lexical_score = lexical_coverage(query, candidate, idf)
        combined_score = (
            (1.0 - lexical_weight) * semantic_score
            + lexical_weight * lexical_score
        )
        item = dict(candidate)
        item["lexical_coverage"] = lexical_score
        item["rerank_score"] = combined_score
        ranked.append(item)

    ranked.sort(
        key=lambda item: (item["rerank_score"], item["similarity"]),
        reverse=True
    )
    return ranked[:RETRIEVAL_LIMIT]


def evaluate_method(test_cases, title_to_id, raw_results, idf, weight=None):
    records = []
    for case, candidates in zip(test_cases, raw_results):
        expected_ids = {title_to_id[name] for name in case["expected"]}

        if weight is None:
            results = sorted(
                candidates,
                key=lambda item: item["similarity"],
                reverse=True
            )[:RETRIEVAL_LIMIT]
        else:
            results = rerank_candidates(
                case["query"], candidates, idf, weight
            )

        records.append({
            "category": case["category"],
            "query": case["query"],
            "expected": case["expected"],
            "expected_ids": expected_ids,
            "results": results,
            "metrics": calculate_metrics(results, expected_ids)
        })
    return records


def print_summary(name, records):
    summary = summarize(records)
    print(
        f"{name:<19}"
        f"{summary['precision']:<11.3f}"
        f"{summary['recall']:<10.3f}"
        f"{summary['f1']:<10.3f}"
        f"{summary['top1']:<10.3f}"
        f"{summary['recall3']:<12.3f}"
        f"{summary['mrr']:<10.3f}"
        f"{summary['negative_rejection']:<12.3f}"
        f"{summary['tp']}/{summary['fp']}/{summary['fn']}"
    )
    return summary


def print_diagnostics(records, id_to_title, weight):
    print(f"\nDIAGNOSTICS: lexical weight={weight:.2f}")
    print("-" * 110)
    for row in records:
        returned = [
            f"{id_to_title.get(item['conversation_id'], '?')} "
            f"(sem={item['similarity']:.3f}, lex={item['lexical_coverage']:.2f}, "
            f"final={item['rerank_score']:.3f})"
            for item in row["results"]
        ]
        expected_ids = row["expected_ids"]
        top1_correct = bool(row["results"]) and (
            row["results"][0]["conversation_id"] in expected_ids
        )
        if not expected_ids and row["results"]:
            status = "FALSE POSITIVE"
        elif not expected_ids:
            status = "CORRECT REJECTION"
        elif top1_correct:
            status = "TOP-1 CORRECT"
        elif row["metrics"]["recall3"]:
            status = "RELEVANT IN TOP-3"
        else:
            status = "MISS"

        if status != "TOP-1 CORRECT":
            print(f"\n[{row['category']}] {row['query']}")
            print(f"Expected: {row['expected']}")
            print("Returned: " + (", ".join(returned) if returned else "NONE"))
            print(f"Status: {status}")


def main():
    print("=" * 110)
    print("JARVIS TWO-STAGE RETRIEVAL / RERANKING BENCHMARK")
    print("=" * 110)
    print(f"Conversations: {len(DATASET)} | Queries: {len(TEST_CASES)}")
    print(f"Candidate generation threshold: {SEMANTIC_THRESHOLD:.2f}")
    print(f"Candidate pool limit: {CANDIDATE_LIMIT} | Final limit: {RETRIEVAL_LIMIT}")
    print("Only temporary benchmark data is used; production retrieval is untouched.")

    available_titles = {item["title"] for item in DATASET}
    missing = sorted({
        title
        for case in TEST_CASES
        for title in case["expected"]
        if title not in available_titles
    })
    if missing:
        raise ValueError(f"Benchmark labels missing from dataset: {missing}")

    with tempfile.TemporaryDirectory() as temp_dir:
        memory = create_test_memory(Path(temp_dir) / "reranking_benchmark.db")
        title_to_id = seed_dataset(memory)
        id_to_title = {value: key for key, value in title_to_id.items()}

        embedding_service = EmbeddingService()
        indexer = ConversationIndexer(memory, embedding_service)

        print("\nIndexing benchmark conversations...")
        print(indexer.index_pending_conversations())

        retriever = SemanticConversationRetriever(
            memory,
            embedding_service,
            similarity_threshold=SEMANTIC_THRESHOLD
        )

        print("\nGenerating semantic candidate pools...")
        raw_results = [
            retriever.retrieve(case["query"], limit=CANDIDATE_LIMIT)
            for case in TEST_CASES
        ]

        idf = build_idf()

        baseline_records = evaluate_method(
            TEST_CASES, title_to_id, raw_results, idf
        )

        print("\n" + "=" * 110)
        print("BASELINE SEMANTIC vs SEMANTIC + LEXICAL RERANKING")
        print("=" * 110)
        print(
            f"{'Method':<19}{'Precision':<11}{'Recall':<10}{'F1':<10}"
            f"{'Top-1':<10}{'Recall@3':<12}{'MRR':<10}"
            f"{'Neg Reject':<12}TP/FP/FN"
        )

        summaries = []
        summaries.append(("Semantic baseline", summarize(baseline_records)))
        print_summary("Semantic baseline", baseline_records)

        all_reranked = {}
        for weight in LEXICAL_WEIGHTS:
            records = evaluate_method(
                TEST_CASES, title_to_id, raw_results, idf, weight
            )
            all_reranked[weight] = records
            summaries.append((f"Lexical weight {weight:.2f}", summarize(records)))
            print_summary(f"Lexical weight {weight:.2f}", records)

        best_weight, best_records = max(
            all_reranked.items(),
            key=lambda pair: (
                summarize(pair[1])["f1"],
                summarize(pair[1])["mrr"],
                summarize(pair[1])["top1"]
            )
        )
        best_summary = summarize(best_records)

        print("\n" + "=" * 110)
        print("CATEGORY-WISE TOP-1 / MRR FOR BEST RERANKER")
        print("=" * 110)
        for category in dict.fromkeys(case["category"] for case in TEST_CASES):
            rows = [row for row in best_records if row["category"] == category]
            positives = [row for row in rows if row["expected_ids"]]
            negatives = [row for row in rows if not row["expected_ids"]]
            if positives:
                top1 = sum(row["metrics"]["top1"] for row in positives) / len(positives)
                mrr = sum(row["metrics"]["mrr"] for row in positives) / len(positives)
                print(f"{category:<15} Top-1={top1:.3f} MRR={mrr:.3f}")
            if negatives:
                rejected = sum(row["metrics"]["rejected"] for row in negatives)
                print(f"{category:<15} Rejected={rejected}/{len(negatives)}")

        print_diagnostics(best_records, id_to_title, best_weight)

        print("\n" + "=" * 110)
        print("BENCHMARK CONCLUSION")
        print("=" * 110)
        print(
            f"Best lexical weight on this dataset: {best_weight:.2f} | "
            f"F1={best_summary['f1']:.3f} | "
            f"MRR={best_summary['mrr']:.3f} | "
            f"Top-1={best_summary['top1']:.3f}"
        )
        print("This is an exploratory reranking result, not a production setting.")
        print("Candidate generation remains semantic at threshold 0.35.")
        print("Production database and retrieval settings were not changed.")


if __name__ == "__main__":
    main()
