"""Train the downloaded Vision Transformer model for Arabian Jasmine leaves."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
CLASSES = [
    "Anthracnose", "Chlorosis", "Dried Leaf", "Healthy",
    "Initial Stage", "Leaf Blight", "Leaf Spot", "Pest Damage",
]
VIT_SOURCE = ROOT / "vit_training_model" / "taining"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "arabian_jasmine")
    parser.add_argument("--model-path", type=Path, default=ROOT / "vit_training_model" / "vit_arabian_jasmine_model.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--small", action="store_true", help="Use a faster compact ViT for local CPU training.")
    return parser.parse_args()


def load_model(num_classes: int, small: bool):
    if str(VIT_SOURCE) not in sys.path:
        sys.path.insert(0, str(VIT_SOURCE))
    from vit_transformer_module import ViT

    if small:
        return ViT(
            img_size=224,
            patch_size=16,
            num_transformer_layers=6,
            embedding_dim=384,
            mlp_size=1536,
            num_heads=6,
            num_classes=num_classes,
        )
    return ViT(img_size=224, patch_size=16, num_classes=num_classes)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not args.data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset not found: {args.data_dir}. "
            "Run `python train_arabian_jasmine.py --download-only` first."
        )

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(str(args.data_dir), transform=transform)
    if dataset.classes != CLASSES:
        raise ValueError(f"Dataset classes do not match the expected classes: {dataset.classes}")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(args.seed)
    train_data, val_data = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(len(CLASSES), args.small).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    loss_fn = nn.CrossEntropyLoss()

    best_accuracy = 0.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_count += labels.size(0)

        model.eval()
        val_correct = 0
        val_count = 0
        val_loss = 0.0
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss += loss_fn(logits, labels).item() * images.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_count += labels.size(0)

        train_accuracy = train_correct / train_count
        val_accuracy = val_correct / val_count
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss / train_count:.4f} train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss / val_count:.4f} val_acc={val_accuracy:.4f}",
            flush=True,
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a ViT checkpoint.")

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.model_path)
    classes_path = args.model_path.with_name("vit_arabian_jasmine_classes.json")
    with classes_path.open("w", encoding="utf-8") as output:
        json.dump(CLASSES, output, indent=2)
    config_path = args.model_path.with_name("vit_arabian_jasmine_config.json")
    with config_path.open("w", encoding="utf-8") as output:
        json.dump({"small": args.small, "image_size": 224, "patch_size": 16}, output, indent=2)
    print(f"Saved ViT model to {args.model_path}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()
