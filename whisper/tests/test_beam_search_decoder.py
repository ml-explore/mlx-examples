import sys
from pathlib import Path
import unittest

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_whisper.decoding import BeamSearchDecoder


class _FakeInference:
    def __init__(self):
        self.rearranged = []

    def rearrange_kv_cache(self, source_indices):
        self.rearranged.append(list(source_indices))


class TestBeamSearchDecoder(unittest.TestCase):
    def test_beam_search_selects_top_beams_and_finalizes(self):
        eot = 4
        inference = _FakeInference()
        decoder = BeamSearchDecoder(beam_size=2, eot=eot, inference=inference)
        decoder.reset()

        tokens = mx.array([[0], [0]])
        sum_logprobs = mx.array([0.0, 0.0])

        # Step 1: beam 0 favors token 1 (logit 10) and token 2 (logit 9);
        # beam 1 is uniform over 4 tokens -> lower log-softmax than both beam 0 top-2.
        logits1 = mx.array(
            [
                [-10.0, 10.0, 9.0, -10.0, -10.0],
                [-10.0, 5.0, 5.0, 5.0, 5.0],
            ]
        )
        tokens, completed, sum_logprobs = decoder.update(tokens, logits1, sum_logprobs)
        self.assertFalse(completed)
        self.assertEqual(tokens.tolist(), [[0, 1], [0, 2]])
        self.assertEqual(inference.rearranged[-1], [0, 0])

        # Step 2: both beams emit EOT -> max_candidates (2) reached.
        logits2 = mx.array(
            [
                [-10.0, -10.0, -10.0, -10.0, 10.0],
                [-10.0, -10.0, -10.0, -10.0, 10.0],
            ]
        )
        tokens, completed, sum_logprobs = decoder.update(tokens, logits2, sum_logprobs)
        self.assertTrue(completed)

        final_tokens, final_scores = decoder.finalize(
            tokens.reshape(1, 2, -1), sum_logprobs.reshape(1, 2)
        )
        self.assertEqual(final_tokens.shape[0], 1)
        self.assertEqual(final_tokens.shape[1], 2)
        # Highest-scoring beam starts with [0, 1, eot].
        self.assertEqual(final_tokens[0, 0].tolist()[:3], [0, 1, eot])
        self.assertGreater(float(final_scores[0, 0].item()), float(final_scores[0, 1].item()))


if __name__ == "__main__":
    unittest.main()
