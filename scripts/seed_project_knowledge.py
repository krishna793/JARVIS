"""
Seed verified JARVIS implementation facts into Project Knowledge.

Facts are based on the current source files inspected for this project.
The service constructor defaults are documented as defaults, not immutable
runtime values, because callers can override them.
"""

from memory.memory_manager import MemoryManager
from memory.project_knowledge_manager import ProjectKnowledgeManager


def main():
    memory = MemoryManager()
    knowledge = ProjectKnowledgeManager(memory)

    facts = [
        (
            "llm",
            "llm.default_model",
            "qwen3.5:4b",
            "services/ollama_service.py — OllamaService.__init__ default",
        ),
        (
            "llm",
            "llm.endpoint",
            "http://localhost:11434/api/chat",
            "services/ollama_service.py — OllamaService.__init__",
        ),
        (
            "llm",
            "llm.timeout_seconds",
            "180",
            "services/ollama_service.py — OllamaService.__init__",
        ),
        (
            "llm",
            "llm.keep_alive",
            "30m",
            "services/ollama_service.py — OllamaService.__init__",
        ),
        (
            "embedding",
            "embedding.default_model",
            "embeddinggemma:latest",
            "services/embedding_service.py — EmbeddingService.__init__ default",
        ),
        (
            "embedding",
            "embedding.endpoint",
            "http://localhost:11434/api/embed",
            "services/embedding_service.py — EmbeddingService.__init__",
        ),
        (
            "embedding",
            "embedding.timeout_seconds",
            "180",
            "services/embedding_service.py — EmbeddingService.__init__",
        ),
        (
            "embedding",
            "embedding.keep_alive",
            "30m",
            "services/embedding_service.py — EmbeddingService.__init__",
        ),
        (
            "embedding",
            "embedding.batch_support",
            "embed_many() accepts a list of non-empty strings and returns one vector per input",
            "services/embedding_service.py — EmbeddingService.embed_many",
        ),
        (
            "embedding",
            "embedding.dimension_validation",
            "Vector dimensions are detected from the returned vectors and checked for consistency; no fixed dimension is hardcoded in EmbeddingService",
            "services/embedding_service.py — EmbeddingService._request_embeddings",
        ),
    ]

    for category, key, value, source in facts:
        knowledge.add_fact(
            category=category,
            key=key,
            value=value,
            source=source,
            verified=True,
        )

    print(f"Seeded or updated {len(facts)} verified project facts.")
    print("\nVerified project knowledge:")
    for fact in knowledge.get_verified_facts():
        print(
            f"- [{fact['category']}] {fact['key']}: "
            f"{fact['value']} (source: {fact['source']})"
        )


if __name__ == "__main__":
    main()
