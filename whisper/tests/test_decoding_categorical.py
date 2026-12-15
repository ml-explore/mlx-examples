import sys
from pathlib import Path
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_whisper.decoding import categorical


class TestCategoricalSampling(unittest.TestCase):
    def test_categorical_advances_prng_state_and_respects_seed(self):
        logits = mx.zeros((1, 50))

        def draw(seed, n=6):
            mx.random.seed(seed)
            return [int(categorical(logits, 1.0).item()) for _ in range(n)]

        draws_s1 = draw(1)
        draws_s2 = draw(2)
        draws_s1_repeat = draw(1)

        self.assertGreater(len(set(draws_s1)), 1)
        self.assertNotEqual(draws_s1, draws_s2)
        self.assertEqual(draws_s1, draws_s1_repeat)


if __name__ == "__main__":
    unittest.main()
