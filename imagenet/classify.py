import argparse

import mlx.core as mx
from PIL import Image
from resnet import ResNet18
from torchvision.models import ResNet18_Weights


def main():
    parser = argparse.ArgumentParser(description="Classify an image with ResNet-18")
    parser.add_argument("image", help="Path to the input image")
    args = parser.parse_args()

    weights = ResNet18_Weights.DEFAULT
    model = ResNet18()
    model.load_torchvision_weights(
        weights.get_state_dict(progress=True, check_hash=True)
    )
    model.eval()

    with Image.open(args.image) as image:
        pixels = weights.transforms()(image.convert("RGB"))
    inputs = mx.array(pixels.permute(1, 2, 0).numpy())[None]
    probabilities = mx.softmax(model(inputs)[0])
    for index in mx.argsort(-probabilities)[:5].tolist():
        print(f"{weights.meta['categories'][index]}: {probabilities[index].item():.2%}")


if __name__ == "__main__":
    main()
