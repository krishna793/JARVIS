
import pytest

from memory.hybrid_conversation_retriever import HybridConversationRetriever


class FakeLexicalRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve_turns(self, query, limit=5):
        return self.results[:limit]


class FakeSemanticRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve(self, query, limit=5):
        return self.results[:limit]


def make_turn(conversation_id, user, assistant, **extra):
    return {
        "conversation_id": conversation_id,
        "user_content": user,
        "assistant_content": assistant,
        **extra
    }


def make_retriever(lexical, semantic, k=60):
    return HybridConversationRetriever(
        FakeLexicalRetriever(lexical),
        FakeSemanticRetriever(semantic),
        k=k
    )


def test_rrf_combines_rankings():
    lexical = [
        make_turn(1, "Python", "Learn Python", score=10),
        make_turn(2, "Java", "Learn Java", score=8)
    ]

    semantic = [
        make_turn(2, "Java", "Learn Java", similarity=0.9),
        make_turn(1, "Python", "Learn Python", similarity=0.8)
    ]

    results = make_retriever(lexical, semantic).retrieve("programming")

    assert len(results) == 2
    assert results[0]["conversation_id"] == 1
    assert results[1]["conversation_id"] == 2
    assert results[0]["rrf_score"] == pytest.approx(
        1 / 61 + 1 / 62
    )


def test_duplicate_turns_are_merged():
    turn = make_turn(1, "Question", "Answer", score=5)

    results = make_retriever([turn], [turn]).retrieve("question")

    assert len(results) == 1
    assert results[0]["lexical_rank"] == 1
    assert results[0]["semantic_rank"] == 1


def test_lexical_only_result_is_preserved():
    lexical = [
        make_turn(1, "Question", "Answer", score=5)
    ]

    results = make_retriever(lexical, []).retrieve("question")

    assert len(results) == 1
    assert results[0]["lexical_rank"] == 1
    assert results[0]["semantic_rank"] is None


def test_semantic_only_result_is_preserved():
    semantic = [
        make_turn(2, "Question", "Answer", similarity=0.8)
    ]

    results = make_retriever([], semantic).retrieve("question")

    assert len(results) == 1
    assert results[0]["semantic_rank"] == 1
    assert results[0]["lexical_rank"] is None


def test_empty_query_returns_empty_list():
    results = make_retriever([], []).retrieve("   ")

    assert results == []


def test_invalid_limit_returns_empty_list():
    retriever = make_retriever([], [])

    assert retriever.retrieve("Python", limit=0) == []
    assert retriever.retrieve("Python", limit=-1) == []
    assert retriever.retrieve("Python", limit=1.5) == []


def test_result_limit_is_respected():
    lexical = [
        make_turn(i, f"Question {i}", f"Answer {i}", score=10-i)
        for i in range(5)
    ]

    results = make_retriever(lexical, []).retrieve("question", limit=3)

    assert len(results) == 3


def test_invalid_rrf_k_raises_error():
    with pytest.raises(ValueError):
        make_retriever([], [], k=0)
