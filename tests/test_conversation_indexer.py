
import unittest
from unittest.mock import Mock

from services.conversation_indexer import ConversationIndexer


class TestConversationIndexer(unittest.TestCase):

    def setUp(self):

        self.memory = Mock()
        self.embedding_service = Mock()

        self.embedding_service.model = "embeddinggemma:latest"

        self.indexer = ConversationIndexer(
            memory_manager=self.memory,
            embedding_service=self.embedding_service,
            batch_size=2
        )

        self.turns = [
            {
                "conversation_id": 1,
                "user_message_id": 10,
                "assistant_message_id": 11,
                "user_content": "Can JARVIS work offline?",
                "assistant_content": "Yes, it works locally."
            },
            {
                "conversation_id": 1,
                "user_message_id": 12,
                "assistant_message_id": 13,
                "user_content": "What model does it use?",
                "assistant_content": "It uses a local language model."
            },
            {
                "conversation_id": 2,
                "user_message_id": 20,
                "assistant_message_id": 21,
                "user_content": "How is memory stored?",
                "assistant_content": "Conversation data is stored in SQLite."
            }
        ]

    def test_01_empty_archive(self):

        self.memory.get_unembedded_conversation_turns.return_value = []

        result = self.indexer.index_pending_conversations()

        self.assertEqual(result["pending"], 0)
        self.assertEqual(result["indexed"], 0)

        self.embedding_service.embed_many.assert_not_called()

    def test_02_correct_embedding_input(self):

        self.memory.get_unembedded_conversation_turns.return_value = [
            self.turns[0]
        ]

        self.embedding_service.embed_many.return_value = [
            [0.1, 0.2, 0.3]
        ]

        self.indexer.index_pending_conversations()

        submitted_texts = (
            self.embedding_service.embed_many.call_args[0][0]
        )

        self.assertEqual(
            submitted_texts,
            [
                "User: Can JARVIS work offline?\n"
                "Assistant: Yes, it works locally."
            ]
        )

    def test_03_batch_processing(self):

        self.memory.get_unembedded_conversation_turns.return_value = (
            self.turns
        )

        self.embedding_service.embed_many.side_effect = [
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            [[0.7, 0.8, 0.9]]
        ]

        result = self.indexer.index_pending_conversations()

        self.assertEqual(result["indexed"], 3)
        self.assertEqual(result["batches_completed"], 2)

        self.assertEqual(
            self.embedding_service.embed_many.call_count,
            2
        )

        self.assertEqual(
            self.memory.save_conversation_embedding.call_count,
            3
        )

    def test_04_embedding_saved_with_correct_ids(self):

        self.memory.get_unembedded_conversation_turns.return_value = [
            self.turns[0]
        ]

        self.embedding_service.embed_many.return_value = [
            [0.1, 0.2, 0.3]
        ]

        self.indexer.index_pending_conversations()

        kwargs = (
            self.memory.save_conversation_embedding.call_args.kwargs
        )

        self.assertEqual(kwargs["conversation_id"], 1)
        self.assertEqual(kwargs["user_message_id"], 10)
        self.assertEqual(kwargs["assistant_message_id"], 11)
        self.assertEqual(kwargs["model"], "embeddinggemma:latest")

    def test_05_embedding_failure_propagates(self):

        self.memory.get_unembedded_conversation_turns.return_value = [
            self.turns[0]
        ]

        self.embedding_service.embed_many.side_effect = RuntimeError(
            "Ollama unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Ollama unavailable"
        ):
            self.indexer.index_pending_conversations()

        self.memory.save_conversation_embedding.assert_not_called()

    def test_06_batch_size_must_be_positive(self):

        with self.assertRaises(ValueError):

            ConversationIndexer(
                self.memory,
                self.embedding_service,
                batch_size=0
            )

    def test_07_invalid_batch_size_rejected(self):

        with self.assertRaises(ValueError):

            ConversationIndexer(
                self.memory,
                self.embedding_service,
                batch_size=1.5
            )

    def test_08_indexing_status(self):

        self.memory.get_conversation_turns_for_embedding.return_value = (
            self.turns
        )

        self.memory.get_unembedded_conversation_turns.return_value = [
            self.turns[2]
        ]

        result = self.indexer.get_indexing_status()

        self.assertEqual(result["total_turns"], 3)
        self.assertEqual(result["indexed_turns"], 2)
        self.assertEqual(result["pending_turns"], 1)


if __name__ == "__main__":
    unittest.main()
