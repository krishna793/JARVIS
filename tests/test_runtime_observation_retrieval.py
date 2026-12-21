from core.agent import JarvisAgent


def make_agent():
    agent = JarvisAgent.__new__(JarvisAgent)
    agent.memory_retriever = type(
        "MemoryRetrieverStub",
        (),
        {"retrieve": lambda self, query, limit=5: []},
    )()
    agent.hybrid_conversation_retriever = None
    agent.conversation_retriever = None
    agent.project_knowledge_retriever = None
    return agent


class RuntimeObservationStub:
    def __init__(self, records=None, error=None):
        self.records = records or []
        self.error = error
        self.requested_limit = None

    def get_observations(self, subject=None, metric=None, limit=100):
        self.requested_limit = limit
        if self.error:
            raise self.error
        return list(self.records[:limit])


def observation(record_id, subject, metric, value, observed_at):
    return {
        "id": record_id,
        "subject": subject,
        "metric": metric,
        "value": value,
        "unit": "dimensions" if "dimension" in metric else None,
        "observed_at": observed_at,
        "source": "EmbeddingService.embed",
        "metadata": {},
    }


def test_runtime_observations_are_retrieved_for_measurement_queries():
    agent = make_agent()
    agent.runtime_observation_manager = RuntimeObservationStub([
        observation(1, "embeddinggemma:latest", "embedding_dimension", 768,
                    "2026-12-21T06:00:00+00:00")
    ])

    context = agent.build_retrieval_context(
        "What embedding dimension did we measure at runtime?"
    )

    assert "RUNTIME OBSERVATIONS" in context
    assert "embeddinggemma:latest" in context
    assert "768 dimensions" in context
    assert "2026-12-21T06:00:00+00:00" in context
    assert agent.runtime_observation_manager.requested_limit == 100


def test_runtime_observations_are_not_added_to_implementation_questions():
    agent = make_agent()
    agent.runtime_observation_manager = RuntimeObservationStub([
        observation(1, "embeddinggemma:latest", "embedding_dimension", 768,
                    "2026-12-21T06:00:00+00:00")
    ])

    context = agent.build_retrieval_context(
        "Does the implementation hardcode the embedding dimension?"
    )

    assert "RUNTIME OBSERVATIONS" not in context
    assert agent.runtime_observation_manager.requested_limit is None


def test_runtime_observation_retrieval_failure_does_not_break_context(caplog):
    agent = make_agent()
    agent.runtime_observation_manager = RuntimeObservationStub(
        error=RuntimeError("database unavailable")
    )

    context = agent.build_retrieval_context(
        "Show the runtime measurement from the last run."
    )

    assert "RUNTIME OBSERVATIONS" not in context
    assert "Runtime observation retrieval failed" in caplog.text
    assert "No relevant verified project knowledge" in context


def test_runtime_observation_retrieval_prefers_matching_subject():
    agent = make_agent()
    agent.runtime_observation_manager = RuntimeObservationStub([
        observation(1, "qwen3.5:4b", "generation_speed", 59.2,
                    "2026-12-21T06:00:00+00:00"),
        observation(2, "embeddinggemma:latest", "embedding_dimension", 768,
                    "2026-12-21T05:00:00+00:00"),
    ])

    results = agent._retrieve_runtime_observations(
        "What embedding dimension was measured?"
    )

    # This wording contains a measurement cue and an embedding-specific term.
    assert results[0]["subject"] == "embeddinggemma:latest"
