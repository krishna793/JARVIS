"""
Project Knowledge Retriever

Lexically ranks structured project facts for a user query.

Only verified facts are retrieved by default. This keeps historical or
unverified implementation claims out of authoritative project context.
"""

import re


class ProjectKnowledgeRetriever:
    """Retrieve relevant facts from ProjectKnowledgeManager."""

    def __init__(self, project_knowledge_manager):
        if not hasattr(project_knowledge_manager, "get_all_facts"):
            raise TypeError(
                "project_knowledge_manager must provide get_all_facts()."
            )

        self.project_knowledge = project_knowledge_manager

        self.stop_words = {
            "what", "is", "am", "are", "i", "my",
            "the", "a", "an", "to", "of", "in",
            "on", "do", "does", "me", "you", "your",
            "how", "which", "where", "when", "and",
            "or", "for", "with", "does", "can"
        }

    def tokenize(self, text):
        """Normalize text into a set of meaningful alphanumeric tokens."""
        if not isinstance(text, str):
            raise TypeError("Text to tokenize must be a string.")

        words = re.findall(r"[a-zA-Z0-9]+", text.lower())

        normalized_words = []

        for word in words:
            if word == "currently":
                word = "current"

            if word not in self.stop_words:
                normalized_words.append(word)

        return set(normalized_words)

    def calculate_score(self, query, fact):
        """
        Score one fact against a query.

        Key matches receive the highest weight, category matches the next
        highest, and value matches a lower weight. Provenance is deliberately
        excluded from relevance scoring.
        """
        if not isinstance(fact, dict):
            raise TypeError("Each project knowledge fact must be a dictionary.")

        query_words = self.tokenize(query)

        key_words = self.tokenize(fact.get("key", "").replace(".", " ").replace("_", " "))
        category_words = self.tokenize(fact.get("category", "").replace("_", " "))
        value_words = self.tokenize(fact.get("value", ""))

        key_matches = query_words.intersection(key_words)
        category_matches = query_words.intersection(category_words)
        value_matches = query_words.intersection(value_words)

        return (
            len(key_matches) * 4
            + len(category_matches) * 2
            + len(value_matches)
        )

    def retrieve(self, query, limit=5, verified_only=True):
        """
        Return relevant project facts ordered by descending lexical score.

        Each result is a dictionary containing the stored fact fields plus
        a numeric 'score'. Verified-only retrieval is the default.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer.")

        if not isinstance(verified_only, bool):
            raise TypeError("verified_only must be a boolean.")

        query_words = self.tokenize(query)
        if not query_words:
            return []

        facts = self.project_knowledge.get_all_facts(
            verified_only=verified_only
        )

        ranked_facts = []

        for fact in facts:
            score = self.calculate_score(query, fact)

            if score > 0:
                result = dict(fact)
                result["score"] = score
                ranked_facts.append(result)

        ranked_facts.sort(
            key=lambda fact: (
                -fact["score"],
                fact.get("category", ""),
                fact.get("key", "")
            )
        )

        return ranked_facts[:limit]
