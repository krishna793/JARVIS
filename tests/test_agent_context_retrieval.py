
import unittest
from unittest.mock import Mock

from core.agent import JarvisAgent


class TestAgentContextRetrieval(unittest.TestCase):

    def setUp(self):
        # Avoid initializing real Ollama or SQLite.
        self.agent = JarvisAgent.__new__(JarvisAgent)

        self.agent.memory_retriever = Mock()
        self.agent.conversation_retriever = Mock()

        self.agent.memory_retriever.retrieve.return_value = [
            ("programming_language", "Python", 3)
        ]

    def test_context_includes_complete_archived_turn(self):
        self.agent.conversation_retriever.retrieve_turns.return_value = [
            {
                "conversation_id": 1,
                "title": "Python Learning",
                "user_content": "What are Python decorators?",
                "assistant_content": "Decorators wrap functions.",
                "score": 5
            }
        ]

        context = self.agent.build_retrieval_context(
            "Explain decorators"
        )

        self.assertIn("Python Learning", context)
        self.assertIn("What are Python decorators?", context)
        self.assertIn("Decorators wrap functions.", context)

    def test_context_includes_persistent_memories(self):
        self.agent.conversation_retriever.retrieve_turns.return_value = []

        context = self.agent.build_retrieval_context(
            "What am I learning?"
        )

        self.assertIn("programming_language", context)
        self.assertIn("Python", context)

    def test_only_three_archived_turns_are_requested(self):
        self.agent.conversation_retriever.retrieve_turns.return_value = []

        self.agent.build_retrieval_context("Python")

        self.agent.conversation_retriever.retrieve_turns.assert_called_once_with(
            "Python",
            limit=3
        )

    def test_context_handles_no_relevant_results(self):
        self.agent.memory_retriever.retrieve.return_value = []
        self.agent.conversation_retriever.retrieve_turns.return_value = []

        context = self.agent.build_retrieval_context(
            "Something unrelated"
        )

        self.assertIsInstance(context, str)
        self.assertIn("No relevant", context)

    def test_archived_turn_contains_both_sides_of_exchange(self):
        self.agent.conversation_retriever.retrieve_turns.return_value = [
            {
                "conversation_id": 2,
                "title": "Python Generators",
                "user_content": "What is a generator?",
                "assistant_content": "A generator produces values lazily.",
                "score": 4
            }
        ]

        context = self.agent.build_retrieval_context(
            "Explain generators"
        )

        self.assertIn("What is a generator?", context)
        self.assertIn(
            "A generator produces values lazily.",
            context
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
