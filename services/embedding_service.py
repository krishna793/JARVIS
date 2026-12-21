
import json
import math

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


class EmbeddingService:

    def __init__(self, model="embeddinggemma:latest"):

        self.model = model
        self.url = "http://localhost:11434/api/embed"

        self.timeout = 180
        self.keep_alive = "30m"

    # ==========================================
    # INTERNAL EMBEDDING REQUEST
    # ==========================================

    def _request_embeddings(self, inputs):

        # A string represents one input.
        # A list represents multiple inputs.
        expected_count = (
            1 if isinstance(inputs, str) else len(inputs)
        )

        payload = {
            "model": self.model,
            "input": inputs,
            "truncate": False,
            "keep_alive": self.keep_alive
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        try:

            with urlopen(request, timeout=self.timeout) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

        except HTTPError as error:

            error_details = error.read().decode(
                "utf-8",
                errors="replace"
            )

            raise RuntimeError(
                f"Ollama HTTP error {error.code}: {error_details}"
            ) from error

        except URLError as error:

            raise RuntimeError(
                f"Could not connect to Ollama: {error.reason}"
            ) from error

        except TimeoutError as error:

            raise RuntimeError(
                "Ollama embedding request timed out."
            ) from error

        except json.JSONDecodeError as error:

            raise RuntimeError(
                "Ollama returned invalid JSON."
            ) from error

        embeddings = result.get("embeddings")

        if not isinstance(embeddings, list):

            raise RuntimeError(
                "Ollama response does not contain valid embeddings."
            )

        if len(embeddings) != expected_count:

            raise RuntimeError(
                f"Expected {expected_count} embeddings, "
                f"but received {len(embeddings)}."
            )

        for vector in embeddings:

            if not isinstance(vector, list) or not vector:

                raise RuntimeError(
                    "Ollama returned an empty or invalid vector."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            ):

                raise RuntimeError(
                    "Embedding vector contains invalid numerical values."
                )

        dimensions = len(embeddings[0])

        if any(
            len(vector) != dimensions
            for vector in embeddings
        ):

            raise RuntimeError(
                "Embedding vectors have inconsistent dimensions."
            )

        return embeddings

    # ==========================================
    # SINGLE TEXT EMBEDDING
    # ==========================================

    def embed(self, text):

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Input text must be a non-empty string."
            )

        embeddings = self._request_embeddings(text)

        return embeddings[0]

    # ==========================================
    # BATCH TEXT EMBEDDING
    # ==========================================

    def embed_many(self, texts):

        if not isinstance(texts, list):

            raise TypeError(
                "Input must be a list of strings."
            )

        if not texts:
            return []

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):

            raise ValueError(
                "Every input must be a non-empty string."
            )

        return self._request_embeddings(texts)
