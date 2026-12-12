import mlx.core as mx
import mlx.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm(channels)
        self.downsample = []
        if stride != 1 or in_channels != channels:
            self.downsample = [
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm(channels),
            ]

    def __call__(self, x):
        residual = x
        for layer in self.downsample:
            residual = layer(residual)
        x = nn.relu(self.bn1(self.conv1(x)))
        return nn.relu(self.bn2(self.conv2(x)) + residual)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm(64)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = [BasicBlock(64, 64), BasicBlock(64, 64)]
        self.layer2 = [BasicBlock(64, 128, stride=2), BasicBlock(128, 128)]
        self.layer3 = [BasicBlock(128, 256, stride=2), BasicBlock(256, 256)]
        self.layer4 = [BasicBlock(256, 512, stride=2), BasicBlock(512, 512)]
        self.fc = nn.Linear(512, 1000)

    def __call__(self, x):
        x = self.maxpool(nn.relu(self.bn1(self.conv1(x))))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                x = block(x)
        return self.fc(mx.mean(x, axis=(1, 2)))

    def load_torchvision_weights(self, state_dict):
        weights = []
        for name, tensor in state_dict.items():
            if name.endswith("num_batches_tracked"):
                continue
            value = mx.array(tensor.detach().cpu().numpy())
            if value.ndim == 4:
                # TorchVision stores convolution kernels as OIHW. MLX expects OHWI.
                value = value.transpose(0, 2, 3, 1)
            weights.append((name, value))
        self.load_weights(weights)
