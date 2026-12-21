
import re


class MemoryRetriever:

    def __init__(self, memory_manager):
        self.memory = memory_manager

        self.stop_words = {
            "what", "is", "am", "are", "i", "my",
            "the", "a", "an", "to", "of", "in",
            "on", "do", "does", "me", "you", "your"
        }

    def tokenize(self, text):
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())

        normalized_words = []

        for word in words:
            if word == "currently":
                word = "current"

            if word not in self.stop_words:
                normalized_words.append(word)

        return set(normalized_words)

    def calculate_score(self, query, key, value):

        query_words = self.tokenize(query)
        key_words = self.tokenize(key.replace("_", " "))
        value_words = self.tokenize(value)

        key_matches = query_words.intersection(key_words)
        value_matches = query_words.intersection(value_words)

        score = (len(key_matches) * 3) + len(value_matches)

        return score

    def retrieve(self, query, limit=5):

        memories = self.memory.get_all_memories()

        ranked_memories = []

        for key, value in memories:

            score = self.calculate_score(
                query,
                key,
                value
            )

            if score > 0:
                ranked_memories.append(
                    (key, value, score)
                )

        ranked_memories.sort(
            key=lambda memory: memory[2],
            reverse=True
        )

        return ranked_memories[:limit]
