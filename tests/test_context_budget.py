
import unittest

from services.context_budget import ContextBudgetManager


class TestContextBudgetManager(unittest.TestCase):

    def setUp(self):
        self.manager = ContextBudgetManager(
            max_tokens=100,
            chars_per_token=4
        )

    def test_estimates_tokens_from_character_count(self):
        text = "A" * 400

        estimated = self.manager.estimate_tokens(text)

        self.assertEqual(estimated, 100)

    def test_empty_text_uses_zero_tokens(self):
        self.assertEqual(
            self.manager.estimate_tokens(""),
            0
        )

    def test_system_prompt_is_preserved(self):
        messages = [
            {
                "role": "system",
                "content": "You are JARVIS."
            },
            {
                "role": "user",
                "content": "Explain Python."
            }
        ]

        result = self.manager.fit_messages(messages)

        self.assertEqual(result[0], messages[0])

    def test_current_user_message_is_preserved(self):
        messages = [
            {
                "role": "system",
                "content": "You are JARVIS."
            },
            {
                "role": "user",
                "content": "Explain Python decorators."
            }
        ]

        result = self.manager.fit_messages(messages)

        self.assertEqual(result[-1], messages[-1])

    def test_recent_history_is_prioritized(self):
        messages = [
            {
                "role": "system",
                "content": "S" * 40
            },
            {
                "role": "system",
                "content": "R" * 200
            },
            {
                "role": "user",
                "content": "Old question " * 20
            },
            {
                "role": "assistant",
                "content": "Old answer " * 20
            },
            {
                "role": "user",
                "content": "Recent question " * 5
            },
            {
                "role": "assistant",
                "content": "Recent answer " * 5
            },
            {
                "role": "user",
                "content": "Current request"
            }
        ]

        result = self.manager.fit_messages(messages)

        result_contents = [
            message["content"]
            for message in result
        ]

        self.assertIn(
            "Recent question " * 5,
            result_contents
        )

        self.assertNotIn(
            "Old question " * 20,
            result_contents
        )

    def test_messages_are_not_modified(self):
        messages = [
            {
                "role": "system",
                "content": "You are JARVIS."
            },
            {
                "role": "user",
                "content": "Hello."
            }
        ]

        original = [
            message.copy()
            for message in messages
        ]

        self.manager.fit_messages(messages)

        self.assertEqual(messages, original)

    def test_empty_message_list_returns_empty_list(self):
        self.assertEqual(
            self.manager.fit_messages([]),
            []
        )


    def test_conversation_exchange_is_preserved_as_a_pair(self):
        manager = ContextBudgetManager(
            max_tokens=100,
            chars_per_token=4
        )

        messages = [
            {
                "role": "system",
                "content": "S" * 40
            },
            {
                "role": "user",
                "content": "U" * 80
            },
            {
                "role": "assistant",
                "content": "A" * 80
            },
            {
                "role": "user",
                "content": "Current request"
            }
        ]

        result = manager.fit_messages(messages)

        roles_and_contents = [
            (message["role"], message["content"])
            for message in result
        ]

        # The older exchange must either be retained completely
        # or excluded completely.
        user_included = ("user", "U" * 80) in roles_and_contents
        assistant_included = ("assistant", "A" * 80) in roles_and_contents

        self.assertEqual(user_included, assistant_included)

    def test_required_messages_survive_when_budget_is_exceeded(self):
        manager = ContextBudgetManager(
            max_tokens=5,
            chars_per_token=4
        )

        messages = [
            {
                "role": "system",
                "content": "A very long system prompt."
            },
            {
                "role": "user",
                "content": "A very long current request."
            }
        ]

        result = manager.fit_messages(messages)

        self.assertEqual(result[0], messages[0])
        self.assertEqual(result[-1], messages[-1])

    def test_oversized_exchange_is_excluded_completely(self):
        manager = ContextBudgetManager(
            max_tokens=50,
            chars_per_token=4
        )

        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "U" * 120},
            {"role": "assistant", "content": "A" * 120},
            {"role": "user", "content": "Current request"}
        ]

        result = manager.fit_messages(messages)
        contents = [message["content"] for message in result]

        self.assertNotIn("U" * 120, contents)
        self.assertNotIn("A" * 120, contents)

    def test_selected_messages_remain_chronological(self):
        manager = ContextBudgetManager(
            max_tokens=1000,
            chars_per_token=4
        )

        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer"},
            {"role": "user", "content": "Current request"}
        ]

        result = manager.fit_messages(messages)

        self.assertEqual(result, messages)

    def test_assistant_message_without_user_pair_is_excluded(self):
        manager = ContextBudgetManager(
            max_tokens=1000,
            chars_per_token=4
        )

        messages = [
            {"role": "system", "content": "System"},
            {"role": "assistant", "content": "Orphan response"},
            {"role": "user", "content": "Current request"}
        ]

        result = manager.fit_messages(messages)

        contents = [message["content"] for message in result]

        self.assertNotIn("Orphan response", contents)

if __name__ == "__main__":
    unittest.main(verbosity=2)
