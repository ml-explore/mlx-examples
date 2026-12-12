import unittest

import mlx.core as mx
import numpy as np
import torch
from resnet import ResNet18
from torchvision.models import resnet18


class TestResNet18(unittest.TestCase):
    def test_torchvision_logits(self):
        torch.manual_seed(0)
        reference = resnet18(weights=None).eval()
        for layer in reference.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean.uniform_(-0.2, 0.2)
                layer.running_var.uniform_(0.5, 1.5)

        model = ResNet18()
        model.load_torchvision_weights(reference.state_dict())
        model.eval()

        inputs = torch.randn(2, 3, 65, 79)
        with torch.no_grad():
            expected = reference(inputs).numpy()
        actual = model(mx.array(inputs.permute(0, 2, 3, 1).numpy()))
        np.testing.assert_allclose(np.array(actual), expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
