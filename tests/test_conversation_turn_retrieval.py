
import unittest
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


class TestConversationTurnRetrieval(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()

        self.memory = MemoryManager.__new__(MemoryManager)
        self.memory.database_path = (
            Path(self.temp_directory.name) / "test_jarvis.db"
        )
        self.memory.initialize_database()

        self.conversation_id = self.memory.create_conversation(
            "Python Learning"
        )

        self.memory.save_conversation_turn(
            self.conversation_id,
            "What are Python decorators?",
            "Decorators wrap functions to extend their behavior."
        )

        self.memory.save_conversation_turn(
            self.conversation_id,
            "What is a Python generator?",
            "Generators produce values lazily using yield."
        )

        self.retriever = ConversationRetriever(self.memory)

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_retrieves_complete_user_assistant_turn(self):
        results = self.retriever.retrieve_turns(
            "Python decorators",
            limit=3
        )

        self.assertEqual(len(results), 1)

        turn = results[0]

        self.assertEqual(
            turn["user_content"],
            "What are Python decorators?"
        )

        self.assertEqual(
            turn["assistant_content"],
            "Decorators wrap functions to extend their behavior."
        )

    def test_preserves_conversation_metadata(self):
        results = self.retriever.retrieve_turns(
            "Python decorators",
            limit=3
        )

        turn = results[0]

        self.assertEqual(
            turn["conversation_id"],
            self.conversation_id
        )

        self.assertEqual(
            turn["title"],
            "Python Learning"
        )

    def test_searching_assistant_answer_retrieves_user_question(self):
        results = self.retriever.retrieve_turns(
            "functions extend behavior",
            limit=3
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["user_content"],
            "What are Python decorators?"
        )

    def test_irrelevant_query_returns_no_turns(self):
        results = self.retriever.retrieve_turns(
            "database encryption",
            limit=3
        )

        self.assertEqual(results, [])

    def test_result_limit_is_respected(self):
        results = self.retriever.retrieve_turns(
            "Python",
            limit=1
        )

        self.assertLessEqual(len(results), 1)

    def test_turns_are_ranked_by_relevance(self):
        results = self.retriever.retrieve_turns(
            "Python decorators functions",
            limit=3
        )

        self.assertGreaterEqual(
            results[0]["score"],
            results[-1]["score"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
