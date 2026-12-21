
import unittest
import tempfile

from pathlib import Path

from memory.memory_manager import MemoryManager


class TestConversationEmbeddingStorage(unittest.TestCase):

    def setUp(self):

        self.temp_directory = tempfile.TemporaryDirectory()

        self.memory = MemoryManager.__new__(MemoryManager)

        self.memory.database_path = (
            Path(self.temp_directory.name) / "test_memory.db"
        )

        self.memory.initialize_database()

        self.model = "embeddinggemma:latest"

        self.conversation_id = self.memory.create_conversation(
            "JARVIS Connectivity Architecture"
        )

        self.memory.save_conversation_turn(
            self.conversation_id,
            "Can JARVIS function without internet?",
            "Yes. JARVIS is designed to operate completely offline."
        )

        self.turn = (
            self.memory.get_conversation_turns_for_embedding()[0]
        )

        self.embedding = [0.1, 0.2, 0.3, 0.4]

    def tearDown(self):

        self.temp_directory.cleanup()

    def save_embedding(self, embedding=None):

        if embedding is None:
            embedding = self.embedding

        self.memory.save_conversation_embedding(
            conversation_id=self.turn["conversation_id"],
            user_message_id=self.turn["user_message_id"],
            assistant_message_id=self.turn["assistant_message_id"],
            user_content=self.turn["user_content"],
            assistant_content=self.turn["assistant_content"],
            model=self.model,
            embedding=embedding
        )

    def test_01_complete_turn_retrieval(self):

        turns = self.memory.get_conversation_turns_for_embedding()

        self.assertEqual(len(turns), 1)

        self.assertEqual(
            turns[0]["user_content"],
            "Can JARVIS function without internet?"
        )

        self.assertIn(
            "completely offline",
            turns[0]["assistant_content"]
        )

    def test_02_save_and_retrieve_embedding(self):

        self.save_embedding()

        results = self.memory.get_conversation_embeddings(
            model=self.model
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["embedding"],
            self.embedding
        )

        self.assertEqual(
            results[0]["dimensions"],
            4
        )

    def test_03_duplicate_save_updates_existing_record(self):

        self.save_embedding()

        updated_embedding = [0.5, 0.6, 0.7, 0.8]

        self.save_embedding(updated_embedding)

        results = self.memory.get_conversation_embeddings(
            model=self.model
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["embedding"],
            updated_embedding
        )

    def test_04_unembedded_turn_detection(self):

        pending = self.memory.get_unembedded_conversation_turns(
            self.model
        )

        self.assertEqual(len(pending), 1)

        self.save_embedding()

        pending = self.memory.get_unembedded_conversation_turns(
            self.model
        )

        self.assertEqual(len(pending), 0)

    def test_05_changed_content_detected(self):

        self.save_embedding()

        with self.memory._database_connection() as connection:

            connection.execute(
                """
                UPDATE conversation_messages

                SET content = ?

                WHERE id = ?
                """,
                (
                    "Can JARVIS operate without an external network?",
                    self.turn["user_message_id"]
                )
            )

        pending = self.memory.get_unembedded_conversation_turns(
            self.model
        )

        self.assertEqual(len(pending), 1)

    def test_06_invalid_vector_rejected(self):

        with self.assertRaises(ValueError):

            self.save_embedding([0.1, float("nan")])

    def test_07_invalid_message_pair_rejected(self):

        with self.assertRaises(ValueError):

            self.memory.save_conversation_embedding(
                conversation_id=self.conversation_id,
                user_message_id=9999,
                assistant_message_id=9998,
                user_content="Invalid user message",
                assistant_content="Invalid assistant message",
                model=self.model,
                embedding=self.embedding
            )

    def test_08_deleting_conversation_removes_embeddings(self):

        self.save_embedding()

        with self.memory._database_connection() as connection:

            connection.execute(
                "DELETE FROM conversations WHERE id = ?",
                (self.conversation_id,)
            )

        results = self.memory.get_conversation_embeddings(
            model=self.model
        )

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
