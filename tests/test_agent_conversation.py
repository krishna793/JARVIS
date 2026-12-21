
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

from core.agent import JarvisAgent
from memory.memory_manager import MemoryManager


class TestAgentConversationIntegration(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()

        # Create an isolated SQLite database.
        self.memory = MemoryManager.__new__(MemoryManager)
        self.memory.database_path = (
            Path(self.temp_directory.name) / "test_jarvis.db"
        )
        self.memory.initialize_database()

        # Construct the agent without real Ollama or memory services.
        self.agent = JarvisAgent.__new__(JarvisAgent)

        self.agent.ollama = Mock()
        self.agent.memory = self.memory
        self.agent.memory_retriever = Mock()
        self.agent.memory_commands = Mock()

        self.agent.memory_commands.execute.return_value = None
        self.agent.memory_retriever.retrieve.return_value = []

        self.agent.conversation_id = self.memory.create_conversation(
            "Integration Test"
        )

        self.agent.messages = [
            {
                "role": "system",
                "content": "Test system prompt"
            }
        ]

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_normal_response_is_archived(self):
        self.agent.ollama.generate_response.return_value = "Hello back!"

        result = self.agent.process_message("Hello")

        archived = self.memory.get_conversation_messages(
            self.agent.conversation_id
        )

        self.assertEqual(result, "Hello back!")
        self.assertEqual(
            archived,
            [
                ("user", "Hello"),
                ("assistant", "Hello back!")
            ]
        )

    def test_stream_response_is_archived_after_completion(self):
        def fake_stream(messages):
            yield "Hello "
            yield "from "
            yield "JARVIS!"

        self.agent.ollama.generate_response_stream.side_effect = (
            lambda messages: fake_stream(messages)
        )

        chunks = list(
            self.agent.process_message_stream("Hello")
        )

        archived = self.memory.get_conversation_messages(
            self.agent.conversation_id
        )

        self.assertEqual(
            chunks,
            ["Hello ", "from ", "JARVIS!"]
        )

        self.assertEqual(
            archived,
            [
                ("user", "Hello"),
                ("assistant", "Hello from JARVIS!")
            ]
        )

    def test_failed_stream_is_not_archived(self):
        def failing_stream(messages):
            yield "Partial response"
            raise RuntimeError("Stream interrupted")

        self.agent.ollama.generate_response_stream.side_effect = (
            lambda messages: failing_stream(messages)
        )

        generator = self.agent.process_message_stream("Hello")

        self.assertEqual(next(generator), "Partial response")

        with self.assertRaises(RuntimeError):
            next(generator)

        archived = self.memory.get_conversation_messages(
            self.agent.conversation_id
        )

        self.assertEqual(archived, [])

        # Failed user message must also be removed from RAM.
        self.assertEqual(len(self.agent.messages), 1)

    def test_cancelled_stream_is_not_archived(self):
        def slow_stream(messages):
            yield "First chunk"
            yield "Second chunk"

        self.agent.ollama.generate_response_stream.side_effect = (
            lambda messages: slow_stream(messages)
        )

        generator = self.agent.process_message_stream("Hello")

        self.assertEqual(next(generator), "First chunk")
        generator.close()

        archived = self.memory.get_conversation_messages(
            self.agent.conversation_id
        )

        self.assertEqual(archived, [])
        self.assertEqual(len(self.agent.messages), 1)

    def test_load_conversation_restores_archived_history(self):
        self.memory.save_conversation_turn(
            self.agent.conversation_id,
            "What is Python?",
            "Python is a programming language."
        )

        result = self.agent.load_conversation(
            self.agent.conversation_id
        )

        self.assertTrue(result)

        self.assertEqual(
            self.agent.messages[0]["role"],
            "system"
        )

        self.assertEqual(
            self.agent.messages[1]["content"],
            "What is Python?"
        )

        self.assertEqual(
            self.agent.messages[2]["content"],
            "Python is a programming language."
        )

    def test_loading_unknown_conversation_returns_false(self):
        result = self.agent.load_conversation(999999)

        self.assertFalse(result)

    def test_new_conversation_preserves_old_archive(self):
        old_conversation_id = self.agent.conversation_id

        self.memory.save_conversation_turn(
            old_conversation_id,
            "Hello",
            "Hello!"
        )

        new_conversation_id = self.agent.start_new_conversation(
            "New Session"
        )

        self.assertNotEqual(
            old_conversation_id,
            new_conversation_id
        )

        self.assertEqual(len(self.agent.messages), 1)

        old_messages = self.memory.get_conversation_messages(
            old_conversation_id
        )

        self.assertEqual(
            old_messages,
            [
                ("user", "Hello"),
                ("assistant", "Hello!")
            ]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
