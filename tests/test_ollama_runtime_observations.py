import json
from io import BytesIO

import pytest

from services import ollama_service
from services.ollama_service import OllamaService


class FakePerformanceTracker:
    def __init__(self):
        self.recorded = None

    def record_run(self, **kwargs):
        self.recorded = kwargs


class FakeObservationManager:
    def __init__(self, error=None):
        self.observations = []
        self.error = error

    def record_observation(self, **kwargs):
        if self.error:
            raise self.error
        self.observations.append(kwargs)


class FakeResponse:
    def __init__(self, chunks):
        self.lines = [
            (json.dumps(chunk) + "\n").encode("utf-8")
            for chunk in chunks
        ]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __iter__(self):
        return iter(self.lines)


def make_service(manager):
    service = OllamaService.__new__(OllamaService)
    service.model = "qwen3.5:4b"
    service.url = "http://localhost:11434/api/chat"
    service.timeout = 180
    service.keep_alive = "30m"
    service.performance_tracker = FakePerformanceTracker()
    service.runtime_observation_manager = manager
    return service


def install_fake_response(monkeypatch):
    chunks = [
        {"message": {"content": "Hello"}, "done": False},
        {
            "message": {"content": " there."},
            "done": True,
            "prompt_eval_count": 24,
            "eval_count": 12,
            "prompt_eval_duration": 500_000_000,
            "eval_duration": 2_000_000_000,
            "load_duration": 100_000_000,
        },
    ]
    monkeypatch.setattr(
        ollama_service,
        "urlopen",
        lambda request, timeout: FakeResponse(chunks),
    )


def test_streaming_run_records_runtime_metrics(monkeypatch):
    install_fake_response(monkeypatch)
    manager = FakeObservationManager()
    service = make_service(manager)

    response = "".join(service.generate_response_stream(
        [{"role": "user", "content": "Say hello"}],
        run_id="runtime-test-001",
    ))

    assert response == "Hello there."
    assert service.performance_tracker.recorded["run_id"] == "runtime-test-001"

    metrics = {item["metric"]: item for item in manager.observations}
    assert metrics["time_to_first_token"]["value"] > 0
    assert metrics["total_streaming_time"]["value"] > 0
    assert metrics["prompt_tokens"]["value"] == 24
    assert metrics["generated_tokens"]["value"] == 12
    assert metrics["prompt_processing_time"]["value"] == 0.5
    assert metrics["generation_time"]["value"] == 2.0
    assert metrics["model_load_time"]["value"] == 0.1
    assert metrics["generation_tokens_per_second"]["value"] == 6

    for item in manager.observations:
        assert item["subject"] == "qwen3.5:4b"
        assert item["metadata"]["run_id"] == "runtime-test-001"
        assert item["source"] == "OllamaService.generate_response_stream"


def test_observation_storage_failure_does_not_break_stream(monkeypatch, caplog):
    install_fake_response(monkeypatch)
    service = make_service(
        FakeObservationManager(error=RuntimeError("database unavailable"))
    )

    response = "".join(service.generate_response_stream(
        [{"role": "user", "content": "Say hello"}],
        run_id="runtime-test-002",
    ))

    assert response == "Hello there."
    assert service.performance_tracker.recorded["run_id"] == "runtime-test-002"
    assert "Could not persist runtime observations" in caplog.text


def test_streaming_without_observation_manager_still_works(monkeypatch):
    install_fake_response(monkeypatch)
    service = make_service(None)

    response = "".join(service.generate_response_stream(
        [{"role": "user", "content": "Say hello"}],
        run_id="runtime-test-003",
    ))

    assert response == "Hello there."
    assert service.performance_tracker.recorded["run_id"] == "runtime-test-003"
