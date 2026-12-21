
import math


def cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two numerical vectors.

    Returns a value between -1 and 1.
    """

    if not isinstance(vector_a, (list, tuple)):
        raise TypeError("First vector must be a list or tuple.")

    if not isinstance(vector_b, (list, tuple)):
        raise TypeError("Second vector must be a list or tuple.")

    if not vector_a or not vector_b:
        raise ValueError("Vectors cannot be empty.")

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have equal dimensions.")

    for vector in (vector_a, vector_b):

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Vectors must contain finite numbers.")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    magnitude_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero vectors cannot be compared.")

    return dot_product / (magnitude_a * magnitude_b)
