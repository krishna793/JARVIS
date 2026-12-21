import os

class Settings:

    APP_NAME = "JARVIS"
    APP_VERSION = "0.1.0"

    OLLAMA_MODEL = os.getenv(
        "JARVIS_MODEL",
        "qwen3.5:4b"
    )

    OLLAMA_URL = os.getenv(
        "OLLAMA_URL",
        "http://localhost:11434/api/chat"
    )

    REQUEST_TIMEOUT = 180

    LOG_LEVEL = os.getenv(
        "JARVIS_LOG_LEVEL",
        "INFO"
    )