
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.semantic_conversation_retriever import (
    SemanticConversationRetriever
)
from services.embedding_service import EmbeddingService


def main():

    print("=" * 70)
    print("JARVIS - SEMANTIC THRESHOLD DIAGNOSTICS")
    print("=" * 70)

    conversations = [
        (
            "JARVIS Offline Architecture",
            "JARVIS must operate completely offline.",
            "It runs locally without internet access."
        ),
        (
            "JARVIS Memory Storage",
            "How should JARVIS store conversation history?",
            "SQLite persists conversations and archived messages."
        ),
        (
            "JARVIS Hardware Monitoring",
            "How can JARVIS monitor computer hardware?",
            "Monitor CPU, RAM, GPU, temperature and power."
        ),
        (
            "Student Finance Application",
            "How should students track monthly expenses?",
            "Categorise transactions and track budgets."
        ),
        (
            "Football Training",
            "How can a football player improve endurance?",
            "Interval training improves football endurance."
        ),
        (
            "Python Error Logging",
            "How should Python applications record errors?",
            "Use logging to record errors and diagnostic details."
        ),
        (
            "Student Study Planning",
            "How can students organise their study schedule?",
            "Use a timetable for subjects and revision."
        ),
        (
            "Application Security",
            "How can an application protect user data?",
            "Use authentication, encryption and secure storage."
        ),
        (
            "Database Performance",
            "How can database queries be made faster?",
            "Use indexes and optimise database queries."
        ),
        (
            "Memory Foam Mattress",
            "What makes memory foam mattresses comfortable?",
            "Memory foam responds to body pressure."
        ),
        (
            "Weather Forecasting",
            "How are weather forecasts generated?",
            "Use atmospheric observations and weather models."
        )
    ]

    tests = [
        {
            "query": "Can my assistant work when there is no internet?",
            "expected": ["JARVIS Offline Architecture"]
        },
        {
            "query": "Where are previous chats saved?",
            "expected": ["JARVIS Memory Storage"]
        },
        {
            "query": "How do I check my graphics card temperature?",
            "expected": ["JARVIS Hardware Monitoring"]
        },
        {
            "query": "How can I control how much money I spend each month?",
            "expected": ["Student Finance Application"]
        },
        {
            "query": "How can I build stamina for football matches?",
            "expected": ["Football Training"]
        },
        {
            "query": "How can I improve the performance of my computer?",
            "expected": [
                "Database Performance",
                "JARVIS Hardware Monitoring"
            ]
        },
        {
            "query": "How should I organise information for later use?",
            "expected": [
                "JARVIS Memory Storage",
                "Student Study Planning"
            ]
        },
        {
            "query": "What causes earthquakes?",
            "expected": []
        },
        {
            "query": "Explain the history of ancient Egypt.",
            "expected": []
        },
        {
            "query": "How do I prepare a chocolate cake?",
            "expected": []
        },
        {
            "query": "Which mattress material remembers body shape?",
            "expected": ["Memory Foam Mattress"]
        },
        {
            "query": "How do I record application errors in Python?",
            "expected": ["Python Error Logging"]
        }
    ]

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]

    with tempfile.TemporaryDirectory() as temp_directory:

        memory = MemoryManager.__new__(MemoryManager)

        memory.database_path = (
            Path(temp_directory) / "threshold_diagnostics.db"
        )

        memory.initialize_database()

        embedding_service = EmbeddingService(
            model="embeddinggemma:latest"
        )

        titles_by_id = {}

        # 1. Create conversations.

        print("\nCreating conversations...")

        for title, user, assistant in conversations:

            conversation_id = memory.create_conversation(title)

            memory.save_conversation_turn(
                conversation_id,
                user,
                assistant
            )

            titles_by_id[conversation_id] = title

        # 2. Generate stored embeddings.

        print("\nGenerating stored embeddings...")

        for turn in memory.get_unembedded_conversation_turns(
            embedding_service.model
        ):

            complete_text = (
                f"User: {turn['user_content']}\n"
                f"Assistant: {turn['assistant_content']}"
            )

            vector = embedding_service.embed(complete_text)

            if vector is None:
                raise RuntimeError("Stored embedding failed.")

            memory.save_conversation_embedding(
                conversation_id=turn["conversation_id"],
                user_message_id=turn["user_message_id"],
                assistant_message_id=turn["assistant_message_id"],
                user_content=turn["user_content"],
                assistant_content=turn["assistant_content"],
                model=embedding_service.model,
                embedding=vector
            )

        records = memory.get_conversation_embeddings(
            model=embedding_service.model
        )

        if len(records) != len(conversations):
            raise RuntimeError("Embedding count mismatch.")

        # 3. Generate query embeddings once.

        print("\nGenerating query embeddings...")

        query_vectors = []

        for test in tests:

            vector = embedding_service.embed(test["query"])

            if vector is None:
                raise RuntimeError(
                    f"Query embedding failed: {test['query']}"
                )

            query_vectors.append(vector)

        # 4. Calculate all similarity scores once.

        score_matrix = []

        for query_vector in query_vectors:

            scores = {}

            for record in records:

                title = titles_by_id[record["conversation_id"]]

                similarity = (
                    SemanticConversationRetriever.cosine_similarity(
                        query_vector,
                        record["embedding"]
                    )
                )

                scores[title] = similarity

            score_matrix.append(scores)

        # 5. Compare thresholds.

        print("\n" + "=" * 70)
        print("THRESHOLD COMPARISON")
        print("=" * 70)

        for threshold in thresholds:

            tp = fp = fn = 0

            for test, scores in zip(tests, score_matrix):

                expected = set(test["expected"])

                retrieved = {
                    title
                    for title, score in scores.items()
                    if score >= threshold
                }

                tp += len(expected & retrieved)
                fp += len(retrieved - expected)
                fn += len(expected - retrieved)

            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0
            )

            print(f"\nThreshold: {threshold:.2f}")
            print(f"TP: {tp}")
            print(f"FP: {fp}")
            print(f"FN: {fn}")
            print(f"Precision: {precision:.3f}")
            print(f"Recall: {recall:.3f}")
            print(f"F1: {f1:.3f}")

        # 6. Diagnose both candidate thresholds.

        for threshold in [0.45, 0.50]:

            print("\n" + "=" * 70)
            print(f"DETAILED DIAGNOSTICS: {threshold:.2f}")
            print("=" * 70)

            total_fp = 0
            total_fn = 0

            for test, scores in zip(tests, score_matrix):

                expected = set(test["expected"])

                retrieved = {
                    title: score
                    for title, score in scores.items()
                    if score >= threshold
                }

                actual = set(retrieved)

                false_positives = actual - expected
                false_negatives = expected - actual

                print(f"\nQuery: {test['query']}")

                if false_positives:

                    print("FALSE POSITIVES:")

                    for title in sorted(false_positives):

                        print(
                            f"  {title}: {retrieved[title]:.4f}"
                        )

                        total_fp += 1

                if false_negatives:

                    print("FALSE NEGATIVES:")

                    for title in sorted(false_negatives):

                        print(
                            f"  {title}: {scores[title]:.4f}"
                        )

                        total_fn += 1

                if not false_positives and not false_negatives:
                    print("No classification errors.")

            print(f"\nTotal false positives: {total_fp}")
            print(f"Total false negatives: {total_fn}")

        # 7. Inspect scores close to the decision boundary.

        print("\n" + "=" * 70)
        print("SIMILARITY SCORES BETWEEN 0.40 AND 0.55")
        print("=" * 70)

        for test, scores in zip(tests, score_matrix):

            boundary_results = [
                (title, score)
                for title, score in scores.items()
                if 0.40 <= score <= 0.55
            ]

            if not boundary_results:
                continue

            print(f"\nQuery: {test['query']}")

            for title, score in sorted(
                boundary_results,
                key=lambda item: item[1],
                reverse=True
            ):

                marker = (
                    "EXPECTED"
                    if title in test["expected"]
                    else "NOT LABELLED RELEVANT"
                )

                print(
                    f"  {title}: {score:.4f} [{marker}]"
                )

        print("\nDiagnostics completed.")


if __name__ == "__main__":
    main()
