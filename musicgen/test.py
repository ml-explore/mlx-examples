# Copyright © 2024 Apple Inc.

import unittest

import mlx.core as mx

from musicgen import top_k_sampling


class TestTopKSampling(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        # Token 1 is best, token 2 is second, token 0 is third.
        self.logits = mx.array([[0.0, 3.0, 2.0, -1.0]])

    def _sample_many(self, top_k, n=200, temperature=1.0):
        return [
            int(top_k_sampling(self.logits, top_k, temperature).item()) for _ in range(n)
        ]

    def test_top_k_1_is_greedy(self):
        samples = self._sample_many(top_k=1, n=20)
        self.assertEqual(set(samples), {1})

    def test_top_k_2_samples_both_best_tokens(self):
        samples = self._sample_many(top_k=2, n=200)
        self.assertTrue(set(samples).issubset({1, 2}))
        self.assertIn(1, samples)
        self.assertIn(2, samples)

    def test_top_k_3_samples_third_best_token(self):
        samples = self._sample_many(top_k=3, n=400)
        self.assertTrue(set(samples).issubset({0, 1, 2}))
        self.assertIn(0, samples)
        self.assertNotIn(3, samples)


if __name__ == "__main__":
    unittest.main()
