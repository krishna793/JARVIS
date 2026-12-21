
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from services.ollama_service import OllamaService


class FakeResponse:
    """A small stand-in for the HTTP response returned by urlopen."""

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.body

    def __iter__(self):
        return iter(self.body.splitlines(keepends=True))


class TestOllamaService(unittest.TestCase):

    def setUp(self):
        # Replace the real tracker so tests never write to performance.db.
        tracker_patcher = patch(
            "services.ollama_service.PerformanceTracker"
        )
        self.mock_tracker_class = tracker_patcher.start()
        self.addCleanup(tracker_patcher.stop)

        self.tracker = self.mock_tracker_class.return_value
        self.service = OllamaService(model="test-model")

    def test_generate_response_returns_assistant_text(self):
        response_data = {
            "message": {
                "role": "assistant",
                "content": "Hello from JARVIS."
            },
            "total_duration": 1_000_000_000,
            "load_duration": 100_000_000,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 200_000_000,
            "eval_count": 5,
            "eval_duration": 500_000_000
        }

        fake_response = FakeResponse(
            json.dumps(response_data).encode("utf-8")
        )

        with patch(
            "services.ollama_service.urlopen",
            return_value=fake_response
        ) as mock_urlopen:

            result = self.service.generate_response([
                {"role": "user", "content": "Hello"}
            ])

        self.assertEqual(result, "Hello from JARVIS.")

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))

        self.assertEqual(payload["model"], "test-model")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])

    def test_generate_response_returns_none_on_connection_error(self):
        with patch(
            "services.ollama_service.urlopen",
            side_effect=URLError("Connection refused")
        ):
            result = self.service.generate_response([
                {"role": "user", "content": "Hello"}
            ])

        self.assertIsNone(result)

    def test_get_running_models_returns_model_list(self):
        response_data = {
            "models": [
                {"name": "test-model"},
                {"name": "another-model"}
            ]
        }

        fake_response = FakeResponse(
            json.dumps(response_data).encode("utf-8")
        )

        with patch(
            "services.ollama_service.urlopen",
            return_value=fake_response
        ):
            result = self.service.get_running_models()

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["name"], "test-model")

    def test_get_running_models_returns_none_on_error(self):
        with patch(
            "services.ollama_service.urlopen",
            side_effect=URLError("Ollama unavailable")
        ):
            result = self.service.get_running_models()

        self.assertIsNone(result)

    def test_unload_model_returns_true_on_success(self):
        fake_response = FakeResponse(b'{"done": true}')

        with patch(
            "services.ollama_service.urlopen",
            return_value=fake_response
        ):
            result = self.service.unload_model()

        self.assertTrue(result)

    def test_unload_model_returns_false_on_error(self):
        with patch(
            "services.ollama_service.urlopen",
            side_effect=URLError("Ollama unavailable")
        ):
            result = self.service.unload_model()

        self.assertFalse(result)

    def test_stream_yields_text_and_records_metrics(self):
        chunks = [
            {
                "message": {"content": "Hello "},
                "done": False
            },
            {
                "message": {"content": "there."},
                "done": False
            },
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

        body = b"".join(
            (json.dumps(chunk) + "\n").encode("utf-8")
            for chunk in chunks
        )

        fake_response = FakeResponse(body)

        with patch(
            "services.ollama_service.urlopen",
            return_value=fake_response
        ):
            result = list(
                self.service.generate_response_stream(
                    [{"role": "user", "content": "Hello"}],
                    run_id="test-run"
                )
            )

        self.assertEqual(result, ["Hello ", "there."])

        self.tracker.record_run.assert_called_once()
        recorded_run = self.tracker.record_run.call_args.kwargs
        self.assertEqual(recorded_run["run_id"], "test-run")
        self.assertEqual(recorded_run["generated_tokens"], 4)

        self.tracker.record_phase_timings.assert_called_once()

    def test_stream_raises_runtime_error_on_connection_failure(self):
        with patch(
            "services.ollama_service.urlopen",
            side_effect=URLError("Connection refused")
        ):
            with self.assertRaises(RuntimeError):
                list(
                    self.service.generate_response_stream(
                        [{"role": "user", "content": "Hello"}]
                    )
                )

    def test_stream_rejects_response_without_done_marker(self):
        chunks = [
            {
                "message": {"content": "Partial response"},
                "done": False
            }
        ]

        body = b"".join(
            (json.dumps(chunk) + "\n").encode("utf-8")
            for chunk in chunks
        )

        fake_response = FakeResponse(body)

        with patch(
            "services.ollama_service.urlopen",
            return_value=fake_response
        ):
            with self.assertRaises(RuntimeError):
                list(
                    self.service.generate_response_stream(
                        [{"role": "user", "content": "Hello"}],
                        run_id="incomplete-test"
                    )
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
