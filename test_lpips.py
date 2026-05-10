"""
Run FGSM at several epsilon values on a CIFAR-10 batch and report mean LPIPS per epsilon.

Requires: pip install -e . (advsecurenet), pip install lpips
Usage from project root:
    python test_lpips.py
"""

from __future__ import annotations

import argparse

import torch
from torchvision import datasets, transforms

from advsecurenet.attacks.gradient_based.fgsm import FGSM
from advsecurenet.metrics.similarity.lpips_similarity import LPIPSSimilarity
from advsecurenet.models.model_factory import ModelFactory
from advsecurenet.shared.types.configs.attack_configs import FgsmAttackConfig
from advsecurenet.shared.types.configs.device_config import DeviceConfig
from advsecurenet.shared.types.configs.model_config import CreateModelConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FGSM epsilon sweep with mean LPIPS")
    p.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.01, 0.05, 0.10, 0.30],
        help="Epsilon values for FGSM (same order as printed)",
    )
    p.add_argument("--batch-size", type=int, default=64, help="Images per epsilon")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="cpu or cuda (default: cuda if available else cpu)",
    )
    p.add_argument(
        "--lpips-net",
        type=str,
        default="alex",
        choices=("alex", "vgg", "squeeze"),
        help="LPIPS backbone (alex is faster; vgg closer to paper)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([transforms.ToTensor()])
    test_set = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )
    loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    images, labels = next(iter(loader))
    images = images.to(device)
    labels = labels.to(device)

    model = ModelFactory.create_model(
        CreateModelConfig(
            model_name="resnet18",
            num_classes=10,
            num_input_channels=3,
            pretrained=True,
            weights="IMAGENET1K_V1",
        )
    )
    model = model.to(device)
    model.eval()

    processor = str(device)
    lpips_metric = LPIPSSimilarity(net=args.lpips_net, device=processor)

    for eps in args.epsilons:
        cfg = FgsmAttackConfig(
            epsilon=float(eps),
            targeted=False,
            device=DeviceConfig(processor=processor),
        )
        attack = FGSM(cfg)
        adv = attack.attack(model, images.clone(), labels.clone())
        score = lpips_metric.compute(images, adv)
        print(f"Epsilon {eps:.2f} -> LPIPS score: {score:.4f}")


if __name__ == "__main__":
    main()
