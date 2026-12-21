
class HybridConversationRetriever:
    """
    Combines lexical and semantic conversation retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    DEFAULT_K = 60

    def __init__(
        self,
        lexical_retriever,
        semantic_retriever,
        k=DEFAULT_K
    ):
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        self.lexical_retriever = lexical_retriever
        self.semantic_retriever = semantic_retriever
        self.k = k

    @staticmethod
    def _result_key(result):
        return (
            result["conversation_id"],
            result["user_content"],
            result["assistant_content"]
        )

    def retrieve(self, query, limit=5):
        if not isinstance(query, str) or not query.strip():
            return []

        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            return []

        lexical_results = self.lexical_retriever.retrieve_turns(
            query, limit=limit
        )

        semantic_results = self.semantic_retriever.retrieve(
            query, limit=limit
        )

        fused = {}

        for source, results in (
            ("lexical", lexical_results),
            ("semantic", semantic_results)
        ):
            for rank, result in enumerate(results, start=1):
                try:
                    key = self._result_key(result)
                except (KeyError, TypeError):
                    continue

                if key not in fused:
                    fused[key] = {
                        "conversation_id": result["conversation_id"],
                        "title": result.get("title"),
                        "user_content": result["user_content"],
                        "assistant_content": result["assistant_content"],
                        "rrf_score": 0.0,
                        "lexical_rank": None,
                        "semantic_rank": None,
                        "lexical_score": None,
                        "semantic_score": None
                    }

                fused[key]["rrf_score"] += 1 / (self.k + rank)

                if source == "lexical":
                    fused[key]["lexical_rank"] = rank
                    fused[key]["lexical_score"] = result.get("score")

                    if result.get("title"):
                        fused[key]["title"] = result["title"]

                else:
                    fused[key]["semantic_rank"] = rank
                    fused[key]["semantic_score"] = result.get("similarity")

        results = list(fused.values())

        results.sort(
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return results[:limit]
