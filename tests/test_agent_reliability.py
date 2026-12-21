
import unittest
from unittest.mock import Mock

from core.agent import JarvisAgent


class TestJarvisAgentReliability(unittest.TestCase):

    def setUp(self):
        # Create an agent without initializing real Ollama or SQLite.
        self.agent = JarvisAgent.__new__(JarvisAgent)
        self.agent.ollama = Mock()
        self.agent.memory = Mock()
        self.agent.memory_retriever = Mock()
        self.agent.memory_commands = Mock()
        self.agent.memory_commands.execute.return_value = None

        self.agent.messages = [
            {"role": "system", "content": "Test system prompt"}
        ]

    def test_normal_generation_failure_removes_user_message(self):
        self.agent.memory_retriever.retrieve.return_value = []
        self.agent.ollama.generate_response.return_value = None

        result = self.agent.process_message("Hello")

        self.assertEqual(
            result,
            "I'm unable to process that request right now."
        )
        self.assertEqual(len(self.agent.messages), 1)
        self.assertEqual(self.agent.messages[0]["role"], "system")

    def test_memory_retrieval_failure_does_not_corrupt_history(self):
        self.agent.memory_retriever.retrieve.side_effect = RuntimeError(
            "Memory database unavailable"
        )

        with self.assertRaises(RuntimeError):
            self.agent.process_message("Hello")

        self.assertEqual(len(self.agent.messages), 1)
        self.assertEqual(self.agent.messages[0]["role"], "system")

    def test_stream_failure_after_partial_response_removes_user_message(self):
        self.agent.memory_retriever.retrieve.return_value = []

        def failing_stream(messages):
            yield "Partial "
            yield "response"
            raise RuntimeError("Stream interrupted")

        self.agent.ollama.generate_response_stream.side_effect = (
            lambda messages: failing_stream(messages)
        )

        generator = self.agent.process_message_stream("Hello")

        self.assertEqual(next(generator), "Partial ")
        self.assertEqual(next(generator), "response")

        with self.assertRaises(RuntimeError):
            next(generator)

        self.assertEqual(len(self.agent.messages), 1)
        self.assertEqual(self.agent.messages[0]["role"], "system")

    def test_stream_cancellation_does_not_leave_user_message(self):
        self.agent.memory_retriever.retrieve.return_value = []

        def slow_stream(messages):
            yield "First chunk"
            yield "Second chunk"

        self.agent.ollama.generate_response_stream.side_effect = (
            lambda messages: slow_stream(messages)
        )

        generator = self.agent.process_message_stream("Hello")

        self.assertEqual(next(generator), "First chunk")
        generator.close()

        self.assertEqual(len(self.agent.messages), 1)
        self.assertEqual(self.agent.messages[0]["role"], "system")


if __name__ == "__main__":
    unittest.main(verbosity=2)
