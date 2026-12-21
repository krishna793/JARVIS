import json
import unittest
from unittest.mock import Mock, patch

from services.ollama_service import OllamaService


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __iter__(self):
        return iter(self.body.splitlines(keepends=True))


class TestOllamaStreamingRegressions(unittest.TestCase):
    def setUp(self):
        patcher = patch("services.ollama_service.PerformanceTracker")
        self.addCleanup(patcher.stop)
        self.tracker_class = patcher.start()
        self.service = OllamaService(model="test-model")

    def _response(self, chunks):
        body = b"".join(
            (json.dumps(chunk) + "\n").encode("utf-8")
            for chunk in chunks
        )
        return FakeResponse(body)

    def test_stream_rejects_missing_done_marker(self):
        chunks = [{
            "message": {"content": "Partial response"},
            "done": False
        }]
        with patch(
            "services.ollama_service.urlopen",
            return_value=self._response(chunks)
        ):
            with self.assertRaisesRegex(RuntimeError, "completion marker"):
                list(self.service.generate_response_stream(
                    [{"role": "user", "content": "hello"}],
                    run_id="incomplete-run"
                ))

        self.tracker_class.return_value.record_run.assert_not_called()
        self.tracker_class.return_value.record_phase_timings.assert_not_called()

    def test_stream_records_phase_timings_from_ollama_metrics(self):
        chunks = [
            {"message": {"content": "Hello"}, "done": False},
            {
                "message": {"content": ""},
                "done": True,
                "prompt_eval_count": 10,
                "eval_count": 4,
                "prompt_eval_duration": 200_000_000,
                "eval_duration": 400_000_000,
                "load_duration": 100_000_000
            }
        ]
        with patch(
            "services.ollama_service.urlopen",
            return_value=self._response(chunks)
        ):
            result = list(self.service.generate_response_stream(
                [{"role": "user", "content": "hello"}],
                run_id="phase-run"
            ))

        self.assertEqual(result, ["Hello"])
        self.tracker_class.return_value.record_phase_timings.assert_called_once()
        args, kwargs = self.tracker_class.return_value.record_phase_timings.call_args
        self.assertEqual(args[0], "phase-run")
        phases = args[1]
        self.assertEqual(phases["prompt_processing"]["duration_seconds"], 0.2)
        self.assertEqual(phases["generation"]["duration_seconds"], 0.4)
        self.assertEqual(phases["prompt_processing"]["timing_source"],
                         "ollama_reported_duration")
