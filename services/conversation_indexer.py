
class ConversationIndexer:

    def __init__(
        self,
        memory_manager,
        embedding_service,
        batch_size=32
    ):

        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("Batch size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        self.memory_manager = memory_manager
        self.embedding_service = embedding_service
        self.batch_size = batch_size

    # ==================================================
    # BUILD EMBEDDING INPUT
    # ==================================================

    @staticmethod
    def _build_embedding_text(turn):

        """
        Combine both sides of a conversation turn.

        We preserve the roles because the embedding model
        should receive the question-answer relationship.
        """

        user_content = turn["user_content"]
        assistant_content = turn["assistant_content"]

        return (
            f"User: {user_content}\n"
            f"Assistant: {assistant_content}"
        )

    # ==================================================
    # INDEX PENDING CONVERSATIONS
    # ==================================================

    def index_pending_conversations(self):

        """
        Generate and persist embeddings for all turns
        that are missing an embedding or have changed.

        Returns a summary dictionary.
        """

        model = self.embedding_service.model

        pending_turns = (
            self.memory_manager.get_unembedded_conversation_turns(
                model
            )
        )

        summary = {
            "model": model,
            "pending": len(pending_turns),
            "indexed": 0,
            "failed": 0,
            "batches_completed": 0
        }

        if not pending_turns:
            return summary

        # Process a limited number of turns per request.
        for start in range(0, len(pending_turns), self.batch_size):

            batch = pending_turns[
                start:start + self.batch_size
            ]

            texts = [
                self._build_embedding_text(turn)
                for turn in batch
            ]

            try:

                vectors = self.embedding_service.embed_many(texts)

                if len(vectors) != len(batch):

                    raise RuntimeError(
                        "Embedding count does not match batch size."
                    )

                for turn, vector in zip(batch, vectors):

                    self.memory_manager.save_conversation_embedding(
                        conversation_id=turn["conversation_id"],
                        user_message_id=turn["user_message_id"],
                        assistant_message_id=turn["assistant_message_id"],
                        user_content=turn["user_content"],
                        assistant_content=turn["assistant_content"],
                        model=model,
                        embedding=vector
                    )

                    summary["indexed"] += 1

                summary["batches_completed"] += 1

            except Exception:

                summary["failed"] += len(batch)

                # Stop here rather than repeatedly requesting
                # embeddings after a failed batch.
                raise

        return summary

    # ==================================================
    # INDEXING STATUS
    # ==================================================

    def get_indexing_status(self):

        """
        Report how many turns still need indexing.
        """

        model = self.embedding_service.model

        pending = (
            self.memory_manager.get_unembedded_conversation_turns(
                model
            )
        )

        all_turns = (
            self.memory_manager.get_conversation_turns_for_embedding()
        )

        return {
            "model": model,
            "total_turns": len(all_turns),
            "indexed_turns": len(all_turns) - len(pending),
            "pending_turns": len(pending)
        }
