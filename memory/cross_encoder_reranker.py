"""Local cross-encoder reranking for archived JARVIS conversation turns."""

from __future__ import annotations

from pathlib import Path


class CrossEncoderConversationReranker:
    """Rerank an existing candidate pool with a locally stored cross-encoder.

    The reranker does not retrieve candidates and does not apply a relevance
    threshold. It only changes their order.
    """

    DEFAULT_MODEL_DIR = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "cross-encoder-ms-marco-MiniLM-L-6-v2"
    )
    DEFAULT_BATCH_SIZE = 16
    DEFAULT_MAX_LENGTH = 256

    def __init__(
        self,
        model_dir=None,
        batch_size=DEFAULT_BATCH_SIZE,
        max_length=DEFAULT_MAX_LENGTH,
    ):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
            raise ValueError("max_length must be a positive integer.")

        self.model_dir = Path(model_dir) if model_dir else self.DEFAULT_MODEL_DIR
        self.batch_size = batch_size
        self.max_length = max_length
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._device = None

    def _load_model(self):
        """Load the model once, strictly from the local model directory."""
        if self._model is not None:
            return

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Cross-encoder model directory not found: {self.model_dir}"
            )

        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Cross-encoder dependencies are missing. Install transformers "
                "and a compatible PyTorch build."
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir,
            local_files_only=True,
        ).to(device)
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._device = device

    @staticmethod
    def _passage(candidate):
        title = candidate.get("title") or ""
        user_content = candidate.get("user_content") or ""
        assistant_content = candidate.get("assistant_content") or ""
        return f"{title}. {user_content} {assistant_content}".strip()

    def _score_pairs(self, pairs):
        self._load_model()
        scores = []

        with self._torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                queries = [pair[0] for pair in batch]
                passages = [pair[1] for pair in batch]

                encoded = self._tokenizer(
                    queries,
                    passages,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {
                    key: value.to(self._device)
                    for key, value in encoded.items()
                }
                logits = self._model(**encoded).logits

                if logits.shape[-1] == 1:
                    batch_scores = logits[:, 0]
                else:
                    batch_scores = logits[:, -1]

                scores.extend(
                    batch_scores.detach().float().cpu().tolist()
                )

        return scores

    def rerank(self, query, candidates, limit=None):
        """Return candidate dictionaries sorted by cross-encoder score."""
        if not isinstance(query, str) or not query.strip():
            return []

        if not isinstance(candidates, (list, tuple)) or not candidates:
            return []

        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            return []

        valid_candidates = [
            dict(candidate)
            for candidate in candidates
            if isinstance(candidate, dict)
            and candidate.get("user_content") is not None
            and candidate.get("assistant_content") is not None
        ]

        if not valid_candidates:
            return []

        pairs = [
            (query, self._passage(candidate))
            for candidate in valid_candidates
        ]
        scores = self._score_pairs(pairs)

        if len(scores) != len(valid_candidates):
            raise RuntimeError(
                "Cross-encoder returned a different number of scores "
                "than candidates."
            )

        reranked = [
            {**candidate, "cross_encoder_score": float(score)}
            for candidate, score in zip(valid_candidates, scores)
        ]
        reranked.sort(
            key=lambda item: item["cross_encoder_score"],
            reverse=True,
        )

        return reranked[:limit] if limit is not None else reranked
