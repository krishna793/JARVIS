import json
from unittest.mock import Mock, patch

from services import ollama_service
from services.ollama_service import OllamaService


def test_get_running_models_returns_models():
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = json.dumps({"models": [{"name": "qwen3.5:4b"}]}).encode()

    with patch.object(ollama_service, "urlopen", return_value=response) as mocked:
        service = OllamaService()
        assert service.get_running_models() == [{"name": "qwen3.5:4b"}]
        request = mocked.call_args.args[0]
        assert request.full_url.endswith("/api/ps")
        assert mocked.call_args.kwargs["timeout"] == 10


def test_get_running_models_returns_none_on_connection_error():
    from urllib.error import URLError
    with patch.object(ollama_service, "urlopen", side_effect=URLError("offline")):
        assert OllamaService().get_running_models() is None


def test_unload_model_sends_keep_alive_zero():
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    response.read.return_value = b'{"done": true}'

    with patch.object(ollama_service, "urlopen", return_value=response) as mocked:
        service = OllamaService()
        assert service.unload_model() is True
        request = mocked.call_args.args[0]
        assert request.full_url.endswith("/api/generate")
        payload = json.loads(request.data.decode("utf-8"))
        assert payload["model"] == service.model
        assert payload["keep_alive"] == 0
        assert payload["stream"] is False


def test_unload_model_returns_false_on_connection_error():
    from urllib.error import URLError
    with patch.object(ollama_service, "urlopen", side_effect=URLError("offline")):
        assert OllamaService().unload_model() is False
