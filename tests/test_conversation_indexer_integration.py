
import tempfile
import unittest

from pathlib import Path

from memory.memory_manager import MemoryManager
from services.embedding_service import EmbeddingService
from services.conversation_indexer import ConversationIndexer


class TestConversationIndexerIntegration(unittest.TestCase):

    def setUp(self):

        self.temp_directory = tempfile.TemporaryDirectory()

        self.memory = MemoryManager.__new__(MemoryManager)

        self.memory.database_path = (
            Path(self.temp_directory.name) / "integration_test.db"
        )

        self.memory.initialize_database()

        self.conversation_id = self.memory.create_conversation(
            "JARVIS Offline Architecture"
        )

        self.memory.save_conversation_turn(
            self.conversation_id,
            "Can JARVIS operate without internet?",
            "Yes. JARVIS is designed to operate completely offline."
        )

        self.memory.save_conversation_turn(
            self.conversation_id,
            "Where is conversation history stored?",
            "Conversation history is stored locally in SQLite."
        )

        self.embedding_service = EmbeddingService()

        self.indexer = ConversationIndexer(
            memory_manager=self.memory,
            embedding_service=self.embedding_service,
            batch_size=2
        )

    def tearDown(self):

        self.temp_directory.cleanup()

    def test_real_embedding_indexing_pipeline(self):

        print("\nStarting real embedding indexing...")

        # First indexing run.
        result = self.indexer.index_pending_conversations()

        print("\nIndexing result:", result)

        self.assertEqual(result["pending"], 2)
        self.assertEqual(result["indexed"], 2)
        self.assertEqual(result["failed"], 0)

        # Verify persistent database records.
        stored = self.memory.get_conversation_embeddings(
            model=self.embedding_service.model
        )

        self.assertEqual(len(stored), 2)

        for record in stored:

            self.assertEqual(record["dimensions"], 768)

            self.assertEqual(len(record["embedding"]), 768)

            self.assertEqual(
                record["conversation_id"],
                self.conversation_id
            )

        print("Both real embeddings stored successfully.")

        # Verify indexing status.
        status = self.indexer.get_indexing_status()

        print("\nIndexing status:", status)

        self.assertEqual(status["total_turns"], 2)
        self.assertEqual(status["indexed_turns"], 2)
        self.assertEqual(status["pending_turns"], 0)

        # Second run should not generate duplicate embeddings.
        second_result = self.indexer.index_pending_conversations()

        self.assertEqual(second_result["pending"], 0)
        self.assertEqual(second_result["indexed"], 0)

        print("Second run correctly skipped already indexed turns.")


if __name__ == "__main__":
    unittest.main()
