import pytest

from memory.memory_manager import MemoryManager
from memory.runtime_observation_manager import RuntimeObservationManager


@pytest.fixture
def managers(tmp_path):
    memory = MemoryManager.__new__(MemoryManager)
    memory.database_path = tmp_path / "jarvis_test.db"
    memory.database_path.parent.mkdir(parents=True, exist_ok=True)
    memory.initialize_database()
    return memory, RuntimeObservationManager(memory)


def test_record_and_retrieve_observation(managers):
    _, observations = managers
    saved = observations.record_observation(
        subject="embeddinggemma:latest",
        metric="embedding_dimension",
        value=768,
        unit="dimensions",
        source="services.embedding_service.EmbeddingService.embed",
        metadata={"test": "end-to-end"},
        observed_at="2026-12-21T06:00:00+00:00",
    )
    assert saved["id"] > 0
    assert saved["value"] == 768
    assert saved["metadata"] == {"test": "end-to-end"}
    assert observations.get_observation(saved["id"]) == saved


def test_value_types_are_preserved(managers):
    _, observations = managers
    assert observations.record_observation("x", "text", "qwen3.5:4b", "test")["value"] == "qwen3.5:4b"
    assert observations.record_observation("x", "bool", True, "test")["value"] is True
    assert observations.record_observation("x", "float", 59.25, "test")["value"] == pytest.approx(59.25)


def test_filtering_and_limit(managers):
    _, observations = managers
    observations.record_observation("embed", "dimension", 768, "test", observed_at="2026-12-20T10:00:00+00:00")
    observations.record_observation("llm", "speed", 59.0, "test", observed_at="2026-12-20T11:00:00+00:00")
    observations.record_observation("embed", "dimension", 768, "test", observed_at="2026-12-21T10:00:00+00:00")
    results = observations.get_observations(subject="embed", metric="dimension")
    assert len(results) == 2
    assert results[0]["observed_at"] == "2026-12-21T10:00:00+00:00"
    assert len(observations.get_observations(limit=1)) == 1


def test_project_knowledge_is_unchanged(managers):
    memory, observations = managers
    memory.save_project_knowledge("embedding", "embedding.dimension_validation",
                                  "Detected dynamically.", "test", verified=True)
    before = memory.get_project_knowledge("embedding.dimension_validation")
    observations.record_observation("embeddinggemma:latest", "dimension", 768, "test")
    assert memory.get_project_knowledge("embedding.dimension_validation") == before
    assert len(observations.get_observations()) == 1


@pytest.mark.parametrize("value", ["", None, [], float("nan"), float("inf")])
def test_invalid_values_rejected(managers, value):
    _, observations = managers
    with pytest.raises((TypeError, ValueError)):
        observations.record_observation("subject", "metric", value, "source")


def test_invalid_fields_rejected(managers):
    _, observations = managers
    with pytest.raises(ValueError):
        observations.record_observation("", "metric", 1, "source")
    with pytest.raises(TypeError):
        observations.record_observation("s", "m", 1, "source", metadata=[])
    with pytest.raises(ValueError):
        observations.record_observation("s", "m", 1, "source", observed_at="not-a-date")
    with pytest.raises(ValueError):
        observations.get_observations(limit=0)
    with pytest.raises(ValueError):
        observations.get_observation(0)


def test_default_timestamp_is_utc(managers):
    _, observations = managers
    record = observations.record_observation("s", "m", 1, "source")
    assert record["observed_at"].endswith("+00:00")
