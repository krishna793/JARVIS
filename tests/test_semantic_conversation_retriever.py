
import unittest
from unittest.mock import Mock

from memory.semantic_conversation_retriever import (
    SemanticConversationRetriever
)


class TestSemanticConversationRetriever(unittest.TestCase):

    def setUp(self):

        self.memory = Mock()
        self.embedding_service = Mock()

        self.embedding_service.model = "embeddinggemma:latest"

        self.retriever = SemanticConversationRetriever(
            memory_manager=self.memory,
            embedding_service=self.embedding_service,
            similarity_threshold=0.35
        )

    # ==========================================
    # COSINE SIMILARITY TESTS
    # ==========================================

    def test_01_identical_vectors(self):

        similarity = self.retriever.cosine_similarity(
            [1, 2, 3],
            [1, 2, 3]
        )

        self.assertAlmostEqual(similarity, 1.0)

    def test_02_orthogonal_vectors(self):

        similarity = self.retriever.cosine_similarity(
            [1, 0],
            [0, 1]
        )

        self.assertAlmostEqual(similarity, 0.0)

    def test_03_opposite_vectors(self):

        similarity = self.retriever.cosine_similarity(
            [1, 0],
            [-1, 0]
        )

        self.assertAlmostEqual(similarity, -1.0)

    def test_04_different_magnitudes_same_direction(self):

        similarity = self.retriever.cosine_similarity(
            [1, 2],
            [10, 20]
        )

        self.assertAlmostEqual(similarity, 1.0)

    def test_05_zero_vector_rejected(self):

        with self.assertRaises(ValueError):

            self.retriever.cosine_similarity(
                [0, 0],
                [1, 2]
            )

    def test_06_dimension_mismatch_rejected(self):

        with self.assertRaises(ValueError):

            self.retriever.cosine_similarity(
                [1, 2],
                [1, 2, 3]
            )

    def test_07_nan_vector_rejected(self):

        with self.assertRaises(ValueError):

            self.retriever.cosine_similarity(
                [1, float("nan")],
                [1, 2]
            )

    def test_08_boolean_vector_rejected(self):

        with self.assertRaises(ValueError):

            self.retriever.cosine_similarity(
                [True, 1],
                [1, 2]
            )

    # ==========================================
    # RETRIEVAL TESTS
    # ==========================================

    def test_09_results_ranked_by_similarity(self):

        self.embedding_service.embed.return_value = [1, 0]

        self.memory.get_conversation_embeddings.return_value = [

            {
                "conversation_id": 1,
                "user_content": "Question A",
                "assistant_content": "Answer A",
                "embedding": [0.6, 0.8],
                "model": "embeddinggemma:latest"
            },

            {
                "conversation_id": 2,
                "user_content": "Question B",
                "assistant_content": "Answer B",
                "embedding": [1, 0],
                "model": "embeddinggemma:latest"
            },

            {
                "conversation_id": 3,
                "user_content": "Question C",
                "assistant_content": "Answer C",
                "embedding": [0, 1],
                "model": "embeddinggemma:latest"
            }
        ]

        results = self.retriever.retrieve("test query", limit=3)

        self.assertEqual(len(results), 2)

        self.assertEqual(results[0]["conversation_id"], 2)
        self.assertEqual(results[1]["conversation_id"], 1)

        self.assertGreater(
            results[0]["similarity"],
            results[1]["similarity"]
        )

    def test_10_similarity_threshold_filters_results(self):

        self.embedding_service.embed.return_value = [1, 0]

        self.memory.get_conversation_embeddings.return_value = [

            {
                "conversation_id": 1,
                "user_content": "Question",
                "assistant_content": "Answer",
                "embedding": [0.1, 0.995],
                "model": "embeddinggemma:latest"
            }
        ]

        results = self.retriever.retrieve("test query")

        self.assertEqual(results, [])

    def test_11_complete_turn_preserved(self):

        self.embedding_service.embed.return_value = [1, 0]

        self.memory.get_conversation_embeddings.return_value = [

            {
                "conversation_id": 7,
                "user_content": "Can JARVIS work offline?",
                "assistant_content": "Yes, it works locally.",
                "embedding": [1, 0],
                "model": "embeddinggemma:latest"
            }
        ]

        results = self.retriever.retrieve("offline JARVIS")

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["user_content"],
            "Can JARVIS work offline?"
        )

        self.assertEqual(
            results[0]["assistant_content"],
            "Yes, it works locally."
        )

    def test_12_empty_query_does_not_call_embedding(self):

        results = self.retriever.retrieve("   ")

        self.assertEqual(results, [])

        self.embedding_service.embed.assert_not_called()

    def test_13_invalid_limit_rejected(self):

        self.assertEqual(
            self.retriever.retrieve("query", limit=0),
            []
        )

        self.assertEqual(
            self.retriever.retrieve("query", limit=-1),
            []
        )

        self.assertEqual(
            self.retriever.retrieve("query", limit=True),
            []
        )

        self.embedding_service.embed.assert_not_called()

    def test_14_embedding_failure_raises_error(self):

        self.embedding_service.embed.return_value = None

        with self.assertRaises(RuntimeError):

            self.retriever.retrieve("test query")

    def test_15_invalid_threshold_rejected(self):

        with self.assertRaises(ValueError):

            SemanticConversationRetriever(
                self.memory,
                self.embedding_service,
                similarity_threshold=1.5
            )

    def test_16_malformed_stored_record_skipped(self):

        self.embedding_service.embed.return_value = [1, 0]

        self.memory.get_conversation_embeddings.return_value = [

            {
                "conversation_id": 1,
                "user_content": "Malformed",
                "assistant_content": "Record",
                "embedding": [1, 0, 0],
                "model": "embeddinggemma:latest"
            },

            {
                "conversation_id": 2,
                "user_content": "Valid question",
                "assistant_content": "Valid answer",
                "embedding": [1, 0],
                "model": "embeddinggemma:latest"
            }
        ]

        results = self.retriever.retrieve("test query")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["conversation_id"], 2)


if __name__ == "__main__":
    unittest.main()
