
import unittest
import math

from services.vector_similarity import cosine_similarity


class TestCosineSimilarity(unittest.TestCase):

    def test_identical_vectors(self):
        result = cosine_similarity([1, 2, 3], [1, 2, 3])
        self.assertAlmostEqual(result, 1.0)

    def test_opposite_vectors(self):
        result = cosine_similarity([1, 2], [-1, -2])
        self.assertAlmostEqual(result, -1.0)

    def test_orthogonal_vectors(self):
        result = cosine_similarity([1, 0], [0, 1])
        self.assertAlmostEqual(result, 0.0)

    def test_different_magnitudes_same_direction(self):
        result = cosine_similarity([1, 2], [5, 10])
        self.assertAlmostEqual(result, 1.0)

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([0, 0], [1, 2])

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1, 2, 3])

    def test_empty_vector_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([], [])

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, math.nan], [1, 2])

    def test_boolean_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([True, 1], [1, 2])


if __name__ == "__main__":
    unittest.main()
