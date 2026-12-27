"""Train a PyTorch image classifier (ResNet34 / MobileNetV3 / EfficientNetB0) on folder-per-class data."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from optisort.classification.dataset import WasteClassificationDataset, read_split_data
from optisort.classification.engine import evaluate, get_transforms, train_one_epoch
from optisort.classification.model import SUPPORTED_BACKBONES, build_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OptiSort PyTorch image classifier.")
    parser.add_argument("--data-path", required=True, help="Root folder with one subfolder per class.")
    parser.add_argument(
        "--backbone",
        default="resnet34",
        choices=SUPPORTED_BACKBONES,
        help="Model backbone (default: resnet34).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs (default: 15).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4).")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size (default: 224).")
    parser.add_argument("--val-rate", type=float, default=0.2, help="Validation split ratio (default: 0.2).")
    parser.add_argument(
        "--save-dir",
        default="runs/classifier",
        help="Directory to save best weights (default: runs/classifier).",
    )
    parser.add_argument(
        "--indices",
        default="class_indices.json",
        help="Output path for class_indices.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_imgs, train_lbls, val_imgs, val_lbls = read_split_data(
        root=args.data_path,
        val_rate=args.val_rate,
        indices_path=args.indices,
    )
    num_classes = len(set(train_lbls) | set(val_lbls))
    transforms_map = get_transforms(args.img_size)

    train_ds = WasteClassificationDataset(train_imgs, train_lbls, transform=transforms_map["train"])
    val_ds = WasteClassificationDataset(val_imgs, val_lbls, transform=transforms_map["val"])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=WasteClassificationDataset.collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=WasteClassificationDataset.collate_fn,
    )

    model = build_classifier(backbone=args.backbone, num_classes=num_classes, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    best_path = save_dir / f"best_{args.backbone}.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2%}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)

    print(f"Training complete. Best val_acc={best_acc:.2%}. Saved to: {best_path}")


if __name__ == "__main__":
    main()
