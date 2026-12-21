
import unittest
from unittest.mock import Mock

from core.agent import JarvisAgent


class TestJarvisAgentHistory(unittest.TestCase):

    def setUp(self):
        self.agent = JarvisAgent.__new__(JarvisAgent)

        self.agent.ollama = Mock()
        self.agent.memory = Mock()
        self.agent.memory_retriever = Mock()
        self.agent.memory_commands = Mock()

        self.agent.memory_commands.execute.return_value = None
        self.agent.memory_retriever.retrieve.return_value = []

        self.agent.messages = [
            {
                "role": "system",
                "content": "Test system prompt"
            }
        ]

        # Create 20 complete historical turns.
        for number in range(1, 21):
            self.agent.messages.append({
                "role": "user",
                "content": f"User message {number}"
            })

            self.agent.messages.append({
                "role": "assistant",
                "content": f"Assistant response {number}"
            })

    def test_old_messages_remain_in_session_history(self):
        self.agent.ollama.generate_response.return_value = "New response"

        self.agent.process_message("New question")

        # The full session history should remain available in memory.
        self.assertEqual(len(self.agent.messages), 43)

        self.assertEqual(
            self.agent.messages[1]["content"],
            "User message 1"
        )

        self.assertEqual(
            self.agent.messages[-1]["content"],
            "New response"
        )

    def test_request_contains_only_latest_20_complete_turns(self):
        self.agent.ollama.generate_response.return_value = "New response"

        self.agent.process_message("New question")

        request_messages = (
            self.agent.ollama.generate_response.call_args.args[0]
        )

        # Original system prompt and retrieved-memory context.
        self.assertEqual(request_messages[0]["role"], "system")
        self.assertEqual(request_messages[1]["role"], "system")

        history = request_messages[2:]

        # 19 old turns + the pending new user message.
        self.assertEqual(len(history), 39)

        # The oldest included turn should be turn 2.
        self.assertEqual(
            history[0]["content"],
            "User message 2"
        )

        # All previous turns must remain complete pairs.
        for index in range(0, len(history) - 1, 2):
            self.assertEqual(history[index]["role"], "user")
            self.assertEqual(history[index + 1]["role"], "assistant")

        # The latest entry is the new pending user message.
        self.assertEqual(history[-1]["role"], "user")
        self.assertEqual(history[-1]["content"], "New question")

    def test_system_prompt_is_preserved(self):
        self.agent.ollama.generate_response.return_value = "New response"

        self.agent.process_message("New question")

        self.assertEqual(
            self.agent.messages[0],
            {
                "role": "system",
                "content": "Test system prompt"
            }
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
