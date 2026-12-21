"""
JARVIS Conversation Retrieval Benchmark

Uses a temporary SQLite database. Does not modify data/jarvis.db.

Run from the JARVIS project root:
    .\\.venv\\Scripts\\python.exe test_conversation_retrieval_benchmark.py
"""

import tempfile
import unittest
from pathlib import Path

from memory.memory_manager import MemoryManager
from memory.conversation_retriever import ConversationRetriever


class ConversationRetrievalBenchmark(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_directory = tempfile.TemporaryDirectory(
            prefix="jarvis_retrieval_benchmark_"
        )
        database_path = Path(cls.temp_directory.name) / "benchmark.db"

        cls.memory = MemoryManager.__new__(MemoryManager)
        cls.memory.database_path = database_path
        cls.memory.initialize_database()

        cls.retriever = ConversationRetriever(cls.memory)
        cls.conversation_ids = {}
        cls._seed_dataset()

    @classmethod
    def tearDownClass(cls):
        cls.temp_directory.cleanup()

    @classmethod
    def _add_conversation(cls, key, title, turns):
        conversation_id = cls.memory.create_conversation(title)
        cls.conversation_ids[key] = conversation_id

        for user_content, assistant_content in turns:
            cls.memory.save_conversation_turn(
                conversation_id, user_content, assistant_content
            )

    @classmethod
    def _seed_dataset(cls):
        cls._add_conversation(
            "connectivity",
            "JARVIS Connectivity Architecture",
            [
                (
                    "What was the original connectivity requirement for JARVIS?",
                    "JARVIS must operate completely offline without depending "
                    "on internet connectivity."
                ),
                (
                    "What should happen when the network is unavailable?",
                    "Core JARVIS functionality should continue locally."
                )
            ]
        )

        cls._add_conversation(
            "database",
            "Persistent Memory Database Decision",
            [
                (
                    "Why did we choose SQLite instead of JSON files for "
                    "persistent memory?",
                    "We chose SQLite instead of JSON files for persistent "
                    "memory because it supports structured queries, "
                    "transactions, and reliable concurrent access."
                )
            ]
        )

        cls._add_conversation(
            "teaching",
            "JARVIS Development and Teaching Preferences",
            [
                (
                    "What teaching style should the assistant use when "
                    "explaining code?",
                    "The assistant should teach step by step, explain each "
                    "command, explain why it is needed, and avoid blind "
                    "copying of code."
                )
            ]
        )

        cls._add_conversation(
            "platforms",
            "JARVIS Windows and Android Platform Plan",
            [
                (
                    "Which platforms should JARVIS support: Windows PC "
                    "and Android?",
                    "JARVIS should work on a Windows PC and an Android "
                    "companion device."
                )
            ]
        )

        cls._add_conversation(
            "title_only_distractor",
            "Quantum Messaging Encryption Algorithm",
            [
                (
                    "We discussed the user interface layout.",
                    "The interface should remain simple and responsive."
                )
            ]
        )

    def _retrieve(self, query, limit=5):
        return self.retriever.retrieve_turns(query, limit=limit)

    def _contains_conversation(self, results, key):
        expected_id = self.conversation_ids[key]
        return any(
            result["conversation_id"] == expected_id
            for result in results
        )

    def test_01_exact_factual_recall(self):
        results = self._retrieve(
            "What was the original connectivity requirement for JARVIS?"
        )
        self.assertTrue(
            self._contains_conversation(results, "connectivity"),
            "Failed to retrieve the archived offline requirement."
        )
        self.assertTrue(
            any(
                "completely offline" in result["assistant_content"].lower()
                for result in results
            ),
            "Retrieved result did not contain the expected offline fact."
        )

    def test_02_technical_decision_recall(self):
        results = self._retrieve(
            "Why did we choose SQLite instead of JSON files for persistent memory?"
        )
        self.assertTrue(
            self._contains_conversation(results, "database"),
            "Failed to retrieve the SQLite versus JSON decision."
        )

    def test_03_preference_recall(self):
        results = self._retrieve(
            "What teaching style should the assistant use when explaining code?"
        )
        self.assertTrue(
            self._contains_conversation(results, "teaching"),
            "Failed to retrieve the code-teaching preference."
        )
        self.assertTrue(
            any(
                "step by step" in result["assistant_content"].lower()
                for result in results
            ),
            "Retrieved result did not contain the expected teaching preference."
        )

    def test_04_multi_conversation_recall(self):
        windows_results = self._retrieve(
            "Which platforms should JARVIS support Windows PC and Android?"
        )
        database_results = self._retrieve(
            "Why did we choose SQLite instead of JSON files for persistent memory?"
        )

        self.assertTrue(
            self._contains_conversation(windows_results, "platforms"),
            "Failed to retrieve the Windows and Android platform plan."
        )
        self.assertTrue(
            self._contains_conversation(database_results, "database"),
            "Failed to retrieve the database decision from its separate conversation."
        )

        retrieved_ids = {
            windows_results[0]["conversation_id"],
            database_results[0]["conversation_id"]
        }
        self.assertEqual(
            len(retrieved_ids), 2,
            "The two independent queries should retrieve two different conversations."
        )

    def test_05_negative_retrieval(self):
        results = self._retrieve(
            "Which encryption algorithm did JARVIS select for quantum messaging?"
        )
        self.assertEqual(
            results, [],
            "Retriever returned a result for information absent from the archive."
        )

    def test_06_title_match_alone_is_not_enough(self):
        results = self._retrieve(
            "Which encryption algorithm quantum messaging?"
        )
        self.assertFalse(
            self._contains_conversation(results, "title_only_distractor"),
            "A title match incorrectly qualified without matching message content."
        )

    def test_07_empty_query_returns_no_results(self):
        self.assertEqual(self._retrieve(""), [])
        self.assertEqual(self._retrieve("   "), [])

    def test_08_non_positive_limit_returns_no_results(self):
        query = "What was the original connectivity requirement for JARVIS?"
        self.assertEqual(self._retrieve(query, limit=0), [])
        self.assertEqual(self._retrieve(query, limit=-1), [])

    def test_09_results_are_complete_user_assistant_turns(self):
        results = self._retrieve(
            "What was the original connectivity requirement for JARVIS?"
        )
        self.assertTrue(results)

        result = results[0]
        self.assertIn("user_content", result)
        self.assertIn("assistant_content", result)
        self.assertTrue(result["user_content"].strip())
        self.assertTrue(result["assistant_content"].strip())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        ConversationRetrievalBenchmark
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit(1)
