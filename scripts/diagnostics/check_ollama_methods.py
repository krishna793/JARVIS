from services.ollama_service import OllamaService

ollama = OllamaService()

print("unload_model:", hasattr(ollama, "unload_model"))
print("get_running_models:", hasattr(ollama, "get_running_models"))