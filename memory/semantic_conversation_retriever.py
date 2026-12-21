
import math


class SemanticConversationRetriever:
    """
    Semantic retrieval over complete archived conversation turns.

    Uses EmbeddingService to embed the query and compares it
    against persisted conversation embeddings using cosine similarity.
    """

    DEFAULT_SIMILARITY_THRESHOLD = 0.35

    def __init__(
        self,
        memory_manager,
        embedding_service,
        similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD
    ):

        if (
            not isinstance(similarity_threshold, (int, float))
            or isinstance(similarity_threshold, bool)
            or not math.isfinite(similarity_threshold)
            or not 0 <= similarity_threshold <= 1
        ):
            raise ValueError(
                "Similarity threshold must be between 0 and 1."
            )

        self.memory = memory_manager
        self.embedding_service = embedding_service
        self.similarity_threshold = float(similarity_threshold)

    # ==================================================
    # COSINE SIMILARITY
    # ==================================================

    @staticmethod
    def cosine_similarity(vector_a, vector_b):

        """
        Calculate cosine similarity between two vectors.

        Formula:

        similarity = (A . B) / (||A|| * ||B||)

        Returns a value between -1 and 1.
        """

        if not isinstance(vector_a, (list, tuple)):
            raise ValueError("First vector must be a list or tuple.")

        if not isinstance(vector_b, (list, tuple)):
            raise ValueError("Second vector must be a list or tuple.")

        if not vector_a or not vector_b:
            raise ValueError("Vectors cannot be empty.")

        if len(vector_a) != len(vector_b):
            raise ValueError("Vector dimensions must match.")

        for value in vector_a + vector_b:

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError("Vectors must contain finite numbers.")

        dot_product = sum(
            a * b for a, b in zip(vector_a, vector_b)
        )

        magnitude_a = math.sqrt(
            sum(a * a for a in vector_a)
        )

        magnitude_b = math.sqrt(
            sum(b * b for b in vector_b)
        )

        if magnitude_a == 0 or magnitude_b == 0:
            raise ValueError("Zero vectors cannot be compared.")

        return dot_product / (magnitude_a * magnitude_b)

    # ==================================================
    # SEMANTIC RETRIEVAL
    # ==================================================

    def retrieve(self, query, limit=5):

        """
        Retrieve semantically relevant archived conversation turns.

        Returns complete user-assistant turns ranked by similarity.
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            return []

        model = self.embedding_service.model

        # Step 1: Generate query embedding.
        query_vector = self.embedding_service.embed(query)

        if query_vector is None:
            raise RuntimeError("Query embedding generation failed.")

        # Step 2: Load stored conversation embeddings.
        stored_records = self.memory.get_conversation_embeddings(
            model=model
        )

        results = []

        # Step 3: Compare query with each stored turn.
        for record in stored_records:

            try:

                stored_vector = record["embedding"]

                similarity = self.cosine_similarity(
                    query_vector,
                    stored_vector
                )

            except (KeyError, TypeError, ValueError):
                # Skip malformed records rather than stopping
                # retrieval of all other valid records.
                continue

            # Step 4: Apply the relevance threshold.
            if similarity < self.similarity_threshold:
                continue

            # Step 5: Preserve the complete conversation turn.
            results.append({
                "conversation_id": record["conversation_id"],
                "user_content": record["user_content"],
                "assistant_content": record["assistant_content"],
                "similarity": similarity,
                "model": record["model"]
            })

        # Step 6: Highest similarity first.
        results.sort(
            key=lambda result: result["similarity"],
            reverse=True
        )

        return results[:limit]
