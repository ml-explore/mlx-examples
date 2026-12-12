# ImageNet classification with ResNet-18

Run a pretrained ResNet-18 in MLX using the ImageNet-1K weights from
[TorchVision](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
From this directory, install the dependencies and pass a local image to the example:

```sh
pip install mlx torchvision Pillow
python classify.py path/to/image.jpg
```

The first run downloads the weights to the Torch Hub cache. The script uses
the preprocessing and class labels supplied with the weights and prints the
five most likely ImageNet classes with their probabilities.

The model accepts a batch of normalized images in NHWC format. The loader
transposes convolution kernels from OIHW to OHWI and copies the batch
normalization parameters and running statistics used during inference.

To compare MLX and TorchVision logits using a randomly initialized model,
run `python -m unittest test_resnet`. This test runs offline.
