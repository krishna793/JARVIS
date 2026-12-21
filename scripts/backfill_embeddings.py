"""Backfill missing semantic embeddings for archived JARVIS turns.

Run from the JARVIS project root:
    .venv/Scripts/python.exe scripts/backfill_embeddings.py
"""

import logging
import sys
from pathlib import Path

# Make the JARVIS project root importable when this file is run from scripts/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from memory.memory_manager import MemoryManager
from services.embedding_service import EmbeddingService


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


BATCH_SIZE = 16


def format_embedding_text(turn):
    title = turn.get("title") or "Archived conversation"
    return (
        f"Conversation: {title}\n"
        f"User: {turn['user_content']}\n"
        f"Assistant: {turn['assistant_content']}"
    )


def main():
    memory = MemoryManager()
    embedding_service = EmbeddingService()
    model = embedding_service.model

    pending_turns = memory.get_unembedded_conversation_turns(model)
    logger.info("Embedding model: %s", model)
    logger.info("Turns awaiting indexing: %s", len(pending_turns))

    if not pending_turns:
        logger.info("All archived turns are already indexed.")
        return

    indexed = 0

    for start in range(0, len(pending_turns), BATCH_SIZE):
        batch = pending_turns[start:start + BATCH_SIZE]
        vectors = embedding_service.embed_many(
            [format_embedding_text(turn) for turn in batch]
        )

        if len(vectors) != len(batch):
            raise RuntimeError(
                "Embedding count does not match pending conversation turns."
            )

        for turn, vector in zip(batch, vectors):
            memory.save_conversation_embedding(
                conversation_id=turn["conversation_id"],
                user_message_id=turn["user_message_id"],
                assistant_message_id=turn["assistant_message_id"],
                user_content=turn["user_content"],
                assistant_content=turn["assistant_content"],
                model=model,
                embedding=vector
            )
            indexed += 1
            logger.info(
                "Indexed turn %s/%s (conversation_id=%s).",
                indexed, len(pending_turns), turn["conversation_id"]
            )

    remaining = len(memory.get_unembedded_conversation_turns(model))
    logger.info("Backfill complete: %s indexed; %s remaining.", indexed, remaining)


if __name__ == "__main__":
    main()
