
import unittest
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager


class TestConversationSearch(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()

        self.memory = MemoryManager.__new__(MemoryManager)
        self.memory.database_path = (
            Path(self.temp_directory.name) / "test_jarvis.db"
        )
        self.memory.initialize_database()

        self.first_id = self.memory.create_conversation(
            "Python Learning"
        )

        self.second_id = self.memory.create_conversation(
            "AI Research"
        )

        self.memory.save_conversation_turn(
            self.first_id,
            "What are Python decorators?",
            "Decorators wrap functions."
        )

        self.memory.save_conversation_turn(
            self.second_id,
            "What are neural networks?",
            "They learn patterns from data."
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_returns_messages_from_all_conversations(self):
        results = self.memory.get_all_conversation_messages()

        self.assertEqual(len(results), 4)

    def test_returns_conversation_metadata(self):
        results = self.memory.get_all_conversation_messages()

        first_result = results[0]

        self.assertEqual(first_result[0], self.first_id)
        self.assertEqual(first_result[1], "Python Learning")
        self.assertEqual(first_result[2], "user")
        self.assertEqual(
            first_result[3],
            "What are Python decorators?"
        )

    def test_preserves_chronological_order(self):
        results = self.memory.get_all_conversation_messages()

        roles = [result[2] for result in results]

        self.assertEqual(
            roles,
            ["user", "assistant", "user", "assistant"]
        )

    def test_returns_empty_list_when_no_messages_exist(self):
        empty_id = self.memory.create_conversation(
            "Empty Conversation"
        )

        results = [
            result
            for result in self.memory.get_all_conversation_messages()
            if result[0] == empty_id
        ]

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
