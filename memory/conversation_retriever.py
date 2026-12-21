
import re


class ConversationRetriever:
    """
    V3: Weighted lexical conversation retrieval.

    Eligibility is based on conversation content, not title.
    Titles only improve ranking after a turn qualifies.
    """

    STOP_WORDS = {
        "what", "is", "am", "are", "i", "my", "the", "a", "an",
        "to", "of", "in", "on", "do", "does", "me", "you", "your",
        "was", "were", "we", "they", "it", "and", "or", "but",
        "that", "this", "about", "how", "when", "where", "which",
        "can", "could", "would", "should", "will", "shall",
        "did", "done", "has", "have", "had",
        "be", "been", "being", "isnt", "arent",
        "with", "from", "for", "at", "by", "as",
        "explain", "tell", "show", "give", "please",
        "us", "them", "their", "there",
        "without", "into", "onto", "than", "then",
        "instead", "why"
    }

    TITLE_MATCH_WEIGHT = 2
    MIN_CONTENT_COVERAGE = 0.5

    def __init__(self, memory_manager):
        self.memory = memory_manager

    def tokenize(self, text):
        if not text:
            return []

        words = re.findall(r"[a-zA-Z0-9]+", str(text).lower())

        return [
            word for word in words
            if word not in self.STOP_WORDS
        ]

    def calculate_score(self, query, title, content):
        query_tokens = set(self.tokenize(query))
        title_tokens = set(self.tokenize(title))
        content_tokens = set(self.tokenize(content))

        content_matches = query_tokens & content_tokens
        title_matches = query_tokens & title_tokens

        return (
            len(content_matches)
            + self.TITLE_MATCH_WEIGHT * len(title_matches)
        )

    def _score_turn(
        self,
        query_tokens,
        title,
        user_content,
        assistant_content
    ):
        title_tokens = set(self.tokenize(title))

        content_tokens = (
            set(self.tokenize(user_content))
            | set(self.tokenize(assistant_content))
        )

        content_matches = query_tokens & content_tokens
        title_matches = query_tokens & title_tokens

        content_match_count = len(content_matches)
        title_match_count = len(title_matches)

        # A multi-keyword query must match at least two
        # meaningful words in the actual conversation.
        minimum_matches = (
            1 if len(query_tokens) == 1 else 2
        )

        if content_match_count < minimum_matches:
            return None

        content_coverage = (
            content_match_count / len(query_tokens)
        )

        if content_coverage < self.MIN_CONTENT_COVERAGE:
            return None

        score = (
            content_match_count
            + self.TITLE_MATCH_WEIGHT * title_match_count
        )

        return {
            "score": score,
            "content_matches": content_match_count,
            "title_matches": title_match_count,
            "coverage": content_coverage
        }

    def retrieve(self, query, limit=5):
        if not isinstance(query, str) or not query.strip():
            return []

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            return []

        query_tokens = set(self.tokenize(query))

        if not query_tokens:
            return []

        messages = self.memory.get_all_conversation_messages()
        results = []

        for message in messages:
            conversation_id, title, role, content = message

            title_tokens = set(self.tokenize(title))
            content_tokens = set(self.tokenize(content))

            content_matches = query_tokens & content_tokens
            title_matches = query_tokens & title_tokens

            minimum_matches = (
                1 if len(query_tokens) == 1 else 2
            )

            if len(content_matches) < minimum_matches:
                continue

            coverage = len(content_matches) / len(query_tokens)

            if coverage < self.MIN_CONTENT_COVERAGE:
                continue

            score = (
                len(content_matches)
                + self.TITLE_MATCH_WEIGHT * len(title_matches)
            )

            results.append({
                "conversation_id": conversation_id,
                "title": title,
                "role": role,
                "content": content,
                "score": score,
                "content_matches": len(content_matches),
                "title_matches": len(title_matches),
                "coverage": coverage
            })

        results.sort(
            key=lambda result: (
                result["score"],
                result["content_matches"],
                result["coverage"]
            ),
            reverse=True
        )

        return results[:limit]

    def retrieve_turns(self, query, limit=3):
        if not isinstance(query, str) or not query.strip():
            return []

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            return []

        query_tokens = set(self.tokenize(query))

        if not query_tokens:
            return []

        messages = self.memory.get_all_conversation_messages()

        conversations = {}

        for message in messages:
            conversation_id, title, role, content = message

            if conversation_id not in conversations:
                conversations[conversation_id] = {
                    "title": title,
                    "messages": []
                }

            conversations[conversation_id]["messages"].append({
                "role": role,
                "content": content
            })

        results = []

        for conversation_id, conversation in conversations.items():
            title = conversation["title"]
            conversation_messages = conversation["messages"]

            for index in range(
                0,
                len(conversation_messages) - 1,
                2
            ):
                user_message = conversation_messages[index]
                assistant_message = conversation_messages[index + 1]

                if (
                    user_message["role"] != "user"
                    or assistant_message["role"] != "assistant"
                ):
                    continue

                user_content = user_message["content"]
                assistant_content = assistant_message["content"]

                relevance = self._score_turn(
                    query_tokens,
                    title,
                    user_content,
                    assistant_content
                )

                if relevance is None:
                    continue

                results.append({
                    "conversation_id": conversation_id,
                    "title": title,
                    "user_content": user_content,
                    "assistant_content": assistant_content,
                    "score": relevance["score"],
                    "content_matches": relevance["content_matches"],
                    "title_matches": relevance["title_matches"],
                    "coverage": relevance["coverage"]
                })

        results.sort(
            key=lambda result: (
                result["score"],
                result["content_matches"],
                result["coverage"]
            ),
            reverse=True
        )

        return results[:limit]
