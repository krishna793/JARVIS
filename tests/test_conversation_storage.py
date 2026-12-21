
import unittest
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager


class TestConversationStorage(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()

        self.memory = MemoryManager.__new__(MemoryManager)

        self.memory.database_path = (
            Path(self.temp_directory.name) / "test_jarvis.db"
        )

        self.memory.initialize_database()

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_create_conversation(self):
        conversation_id = self.memory.create_conversation(
            "Python Learning"
        )

        self.assertIsInstance(conversation_id, int)
        self.assertGreater(conversation_id, 0)

    def test_save_and_retrieve_complete_turn(self):
        conversation_id = self.memory.create_conversation(
            "Python Learning"
        )

        self.memory.save_conversation_turn(
            conversation_id,
            "What is Python?",
            "Python is a programming language."
        )

        messages = self.memory.get_conversation_messages(
            conversation_id
        )

        self.assertEqual(len(messages), 2)

        self.assertEqual(messages[0][0], "user")
        self.assertEqual(messages[0][1], "What is Python?")

        self.assertEqual(messages[1][0], "assistant")
        self.assertEqual(
            messages[1][1],
            "Python is a programming language."
        )

    def test_multiple_turns_preserve_chronological_order(self):
        conversation_id = self.memory.create_conversation(
            "Python Learning"
        )

        self.memory.save_conversation_turn(
            conversation_id,
            "What is Python?",
            "A programming language."
        )

        self.memory.save_conversation_turn(
            conversation_id,
            "What is a variable?",
            "A named storage location."
        )

        messages = self.memory.get_conversation_messages(
            conversation_id
        )

        self.assertEqual(len(messages), 4)

        self.assertEqual(messages[0][1], "What is Python?")
        self.assertEqual(messages[1][1], "A programming language.")
        self.assertEqual(messages[2][1], "What is a variable?")
        self.assertEqual(messages[3][1], "A named storage location.")

    def test_list_conversations(self):
        self.memory.create_conversation("Python")
        self.memory.create_conversation("Machine Learning")

        conversations = self.memory.get_conversations()

        self.assertEqual(len(conversations), 2)

        titles = [conversation[1] for conversation in conversations]

        self.assertIn("Python", titles)
        self.assertIn("Machine Learning", titles)

    def test_existing_memory_storage_still_works(self):
        self.memory.save_memory(
            "programming_language",
            "Python"
        )

        result = self.memory.get_memory(
            "programming_language"
        )

        self.assertEqual(result, "Python")

    def test_failed_turn_does_not_save_partial_message(self):
        conversation_id = self.memory.create_conversation(
            "Rollback Test"
        )

        # Force the assistant message insert to fail.
        with self.assertRaises(Exception):
            with self.memory._database_connection() as connection:
                connection.execute(
                    """
                    INSERT INTO conversation_messages (
                        conversation_id, role, content
                    )
                    VALUES (?, 'user', ?)
                    """,
                    (conversation_id, "Hello")
                )

                connection.execute(
                    """
                    INSERT INTO conversation_messages (
                        conversation_id, role, content
                    )
                    VALUES (?, 'invalid-role', ?)
                    """,
                    (conversation_id, "This should fail")
                )

        messages = self.memory.get_conversation_messages(
            conversation_id
        )

        self.assertEqual(messages, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
