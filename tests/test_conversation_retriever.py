
import unittest
import tempfile
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


class TestConversationRetriever(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()

        self.memory = MemoryManager.__new__(MemoryManager)
        self.memory.database_path = (
            Path(self.temp_directory.name) / "test_jarvis.db"
        )
        self.memory.initialize_database()

        # Create conversations with different subjects.
        self.python_id = self.memory.create_conversation(
            "Python Learning"
        )

        self.ai_id = self.memory.create_conversation(
            "Artificial Intelligence"
        )

        self.memory.save_conversation_turn(
            self.python_id,
            "What are Python decorators?",
            "Decorators wrap functions to extend their behavior."
        )

        self.memory.save_conversation_turn(
            self.ai_id,
            "Explain neural networks.",
            "Neural networks learn patterns from training data."
        )

        self.retriever = ConversationRetriever(self.memory)

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_retrieves_relevant_conversation(self):
        results = self.retriever.retrieve(
            "Python decorators",
            limit=5
        )

        self.assertTrue(len(results) > 0)

        self.assertEqual(
            results[0]["conversation_id"],
            self.python_id
        )

    def test_irrelevant_conversation_is_not_returned(self):
        results = self.retriever.retrieve(
            "database encryption",
            limit=5
        )

        self.assertEqual(results, [])

    def test_results_are_ranked_by_relevance(self):
        results = self.retriever.retrieve(
            "Python decorators functions",
            limit=5
        )

        self.assertGreaterEqual(
            results[0]["score"],
            results[-1]["score"]
        )

    def test_result_limit_is_respected(self):
        results = self.retriever.retrieve(
            "Python neural networks",
            limit=1
        )

        self.assertLessEqual(len(results), 1)

    def test_result_contains_conversation_metadata(self):
        results = self.retriever.retrieve(
            "Python decorators",
            limit=5
        )

        result = results[0]

        self.assertIn("conversation_id", result)
        self.assertIn("title", result)
        self.assertIn("role", result)
        self.assertIn("content", result)
        self.assertIn("score", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
