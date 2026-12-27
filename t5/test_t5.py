import unittest
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from t5 import DenseActivation


class TestDenseActivation(unittest.TestCase):
    def test_ungated_relu_checkpoints(self):
        for config in ({}, {"feed_forward_proj": None}, {"feed_forward_proj": "relu"}):
            with self.subTest(config=config):
                layer = DenseActivation(SimpleNamespace(d_model=2, d_ff=2, **config))
                layer.load_weights([("wi.weight", mx.eye(2)), ("wo.weight", mx.eye(2))])
                output = layer(mx.array([[-1.0, 2.0]]))
                np.testing.assert_array_equal(np.array(output), [[0.0, 2.0]])

    def test_gated_gelu_checkpoint(self):
        config = SimpleNamespace(d_model=2, d_ff=2, feed_forward_proj="gated-gelu")
        layer = DenseActivation(config)
        layer.load_weights(
            [(name, mx.eye(2)) for name in ("wi_0.weight", "wi_1.weight", "wo.weight")]
        )
        inputs = mx.array([[-1.0, 2.0]])
        np.testing.assert_allclose(
            np.array(layer(inputs)), np.array(nn.gelu(inputs) * inputs)
        )


if __name__ == "__main__":
    unittest.main()
