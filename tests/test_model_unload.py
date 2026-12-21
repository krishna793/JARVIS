"""Manually inspect and unload the configured Ollama model.

Run explicitly with:
    .\\.venv\\Scripts\\python.exe test_model_unload.py
"""
from services.ollama_service import OllamaService


def main():
    ollama = OllamaService()

    print("\\nBefore unloading:")
    models = ollama.get_running_models()

    if models is None:
        print("Could not inspect Ollama.")
    else:
        for model in models:
            print(model.get("name"), model.get("size_vram"))

    print("\\nRequesting model unload...")
    success = ollama.unload_model()

    print("\\nAfter unloading:")
    models = ollama.get_running_models()

    if models is None:
        print("Could not verify model status.")
        return

    for model in models:
        print(model.get("name"), model.get("size_vram"))

    loaded = any(
        model.get("name") == ollama.model
        or model.get("model") == ollama.model
        for model in models
    )

    if success and not loaded:
        print("\\nSUCCESS: Model is unloaded.")
    else:
        print("\\nWARNING: Model is still loaded or unloading failed.")


if __name__ == "__main__":
    main()
