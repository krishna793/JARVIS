
from services.embedding_service import EmbeddingService
from services.vector_similarity import cosine_similarity


def main():

    service = EmbeddingService()

    statements = [
        "JARVIS must operate completely offline.",
        "Can my assistant function without an internet connection?",
        "Python is a popular programming language."
    ]

    print("Generating embeddings...")

    vectors = service.embed_many(statements)

    print("All embeddings generated.")
    print("Vector dimensions:", len(vectors[0]))

    print("\nCalculating cosine similarities...")

    similarity_1 = cosine_similarity(
        vectors[0],
        vectors[1]
    )

    similarity_2 = cosine_similarity(
        vectors[0],
        vectors[2]
    )

    print("\nComparison 1: Related statements")
    print(f"Similarity: {similarity_1:.4f}")

    print("\nComparison 2: Unrelated statements")
    print(f"Similarity: {similarity_2:.4f}")


if __name__ == "__main__":
    main()
