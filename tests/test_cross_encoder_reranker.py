import pytest

from memory.cross_encoder_reranker import CrossEncoderConversationReranker


class FakeReranker(CrossEncoderConversationReranker):
    def __init__(self, scores):
        super().__init__()
        self.scores = scores
        self.received_pairs = None

    def _score_pairs(self, pairs):
        self.received_pairs = pairs
        return self.scores


def candidate(cid, user, assistant, **extra):
    return {
        "conversation_id": cid,
        "user_content": user,
        "assistant_content": assistant,
        **extra,
    }


def test_reranks_candidates_by_cross_encoder_score():
    reranker = FakeReranker([0.1, 2.4, -0.2])
    candidates = [
        candidate(1, "Question A", "Answer A"),
        candidate(2, "Question B", "Answer B"),
        candidate(3, "Question C", "Answer C"),
    ]

    results = reranker.rerank("find B", candidates)

    assert [item["conversation_id"] for item in results] == [2, 1, 3]
    assert results[0]["cross_encoder_score"] == pytest.approx(2.4)
    assert candidates[0].get("cross_encoder_score") is None


def test_reranker_passes_query_and_title_context_to_model():
    reranker = FakeReranker([0.7])
    item = candidate(
        9,
        "How do I secure an API?",
        "Use authentication and authorization.",
        title="Network Security",
    )

    reranker.rerank("secure my API", [item])

    assert reranker.received_pairs == [
        (
            "secure my API",
            "Network Security. How do I secure an API? "
            "Use authentication and authorization.",
        )
    ]


def test_reranker_respects_final_limit():
    reranker = FakeReranker([0.1, 0.9, 0.5])
    items = [
        candidate(1, "A", "a"),
        candidate(2, "B", "b"),
        candidate(3, "C", "c"),
    ]

    results = reranker.rerank("query", items, limit=2)

    assert [item["conversation_id"] for item in results] == [2, 3]


@pytest.mark.parametrize(
    "query,candidates,limit",
    [
        (" ", [candidate(1, "Q", "A")], None),
        ("query", [], None),
        ("query", [candidate(1, "Q", "A")], 0),
    ],
)
def test_invalid_inputs_return_empty_list(query, candidates, limit):
    reranker = FakeReranker([])

    assert reranker.rerank(query, candidates, limit) == []


def test_score_count_mismatch_raises_runtime_error():
    reranker = FakeReranker([])

    with pytest.raises(RuntimeError):
        reranker.rerank("query", [candidate(1, "Q", "A")])
