import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    efficientnet_b0,
)
try:
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    plt = None
try:
    from tqdm import tqdm  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    class _TqdmShim:  # minimal progress-bar stub
        def __init__(self, iterable=None, **kwargs):
            self._iterable = iterable if iterable is not None else range(0)

        def __iter__(self):
            for item in self._iterable:
                yield item

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def set_postfix(self, *args, **kwargs):
            pass

        def update(self, *_args, **_kwargs):
            pass

        def close(self):
            pass

    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[no-redef]
        return _TqdmShim(iterable, **kwargs)


# -----------------------------
# Model definition
# -----------------------------
MODEL_CHOICES = ("cnn", "efficientnet_b0")


class ArrowCNN(nn.Module):
    """Lightweight CNN tailored for 96x96 or 128x128 arrow symbols."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# -----------------------------
# Utility helpers
# -----------------------------
def normalization_stats(model_name: str) -> Tuple[List[float], List[float]]:
    if model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        return list(weights.meta["mean"]), list(weights.meta["std"])
    return [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]


def build_transforms(
    model_name: str, img_size: int
) -> Tuple[transforms.Compose, transforms.Compose]:
    mean, std = normalization_stats(model_name)
    base_transforms = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]

    train_tfms = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_tfms = transforms.Compose(base_transforms)
    return train_tfms, val_tfms


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    return ArrowCNN(num_classes=num_classes)


def prepare_dataloaders(
    train_dir: Path,
    val_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    model_name: str,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    train_tfms, val_tfms = build_transforms(model_name, img_size)
    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, train_ds.classes


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    progress = tqdm(
        data_loader,
        desc=f"Train {epoch}/{total_epochs}",
        leave=False,
        unit="batch",
    )
    for inputs, labels in progress:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total += labels.size(0)

        epoch_loss = running_loss / max(total, 1)
        epoch_acc = running_corrects / max(total, 1)
        progress.set_postfix(loss=f"{epoch_loss:.4f}", acc=f"{epoch_acc:.3f}")

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    progress = tqdm(data_loader, desc="Valid", leave=False, unit="batch")
    for inputs, labels in progress:
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total += labels.size(0)

        epoch_loss = running_loss / max(total, 1)
        epoch_acc = running_corrects / max(total, 1)
        progress.set_postfix(loss=f"{epoch_loss:.4f}", acc=f"{epoch_acc:.3f}")

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc, np.array(all_labels), np.array(all_preds)


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> str:
    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    lines = ["precision\trecall\tf1-score\tsupport\tclass"]
    precisions = []
    recalls = []
    f1s = []
    supports = cm.sum(axis=1)

    for idx, name in enumerate(class_names):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        lines.append(
            f"{precision:0.4f}\t{recall:0.4f}\t{f1:0.4f}\t{supports[idx]}\t{name}"
        )

    avg_precision = np.mean(precisions)
    avg_recall = np.mean(recalls)
    avg_f1 = np.mean(f1s)
    overall_acc = np.trace(cm) / supports.sum()
    lines.append(
        f"\nOverall accuracy: {overall_acc:0.4f} "
        f"(macro precision={avg_precision:0.4f}, macro recall={avg_recall:0.4f}, macro f1={avg_f1:0.4f})"
    )
    return "\n".join(lines)


def save_confusion_matrix(cm: np.ndarray, class_names: List[str], out_path: Path) -> None:
    """Save confusion matrix as a tab-separated text table (no matplotlib needed)."""
    header = "\t".join([""] + class_names)
    lines = [header]
    for idx, row in enumerate(cm):
        row_str = "\t".join(str(int(v)) for v in row)
        lines.append(f"{class_names[idx]}\t{row_str}")
    out_path.write_text("\n".join(lines))


def save_confusion_matrix_png(
    cm: np.ndarray, class_names: List[str], out_path: Path
) -> None:
    """Save confusion matrix as a PNG heatmap if matplotlib is available."""
    if plt is None:
        print(
            "[WARN] matplotlib not installed; skipping confusion_matrix.png. "
            "Install with `pip install matplotlib` to enable."
        )
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_history(history: Dict[str, List[float]], out_path: Path) -> None:
    out_path.write_text(json.dumps(history, indent=2))


def export_onnx(
    model: nn.Module,
    device: torch.device,
    img_size: int,
    onnx_path: Path,
    class_names: List[str],
) -> None:
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            model.cpu(),
            dummy.cpu(),
            onnx_path,
            input_names=["images"],
            output_names=["logits"],
            opset_version=17,
        )
    except Exception as exc:
        # Gracefully handle missing optional ONNX dependencies such as `onnx` / `onnxscript`.
        print(
            "[WARN] Failed to export ONNX model. "
            "Install optional dependencies with `pip install onnx onnxscript` "
            f"to enable export. Details: {exc}"
        )
        return

    labels_path = onnx_path.with_suffix(".labels.json")
    labels_path.write_text(json.dumps({"classes": class_names}))
    print(f"[INFO] Exported ONNX model to {onnx_path}")
    print(f"[INFO] Saved label map to {labels_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train arrow command CNN.")
    parser.add_argument("--train-dir", type=Path, default=Path("train"))
    parser.add_argument("--val-dir", type=Path, default=Path("val"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience on validation accuracy.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to save checkpoints, plots, and logs.",
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=Path("artifacts/arrow_cnn.onnx"),
        help="Where to export the ONNX model.",
    )
    parser.add_argument(
        "--confusion-png",
        type=Path,
        default=Path("artifacts/confusion_matrix.png"),
        help="Path to save confusion matrix heatmap (PNG).",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help=(
            "Export a .onnx model after training. "
            "Requires optional dependencies like 'onnx' and 'onnxscript'."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="cnn",
        choices=MODEL_CHOICES,
        help="Select backbone architecture.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Runtime device selection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no GPU detected. Install CUDA-enabled PyTorch.")
        device_str = args.device
    device = torch.device(device_str)
    if args.model == "efficientnet_b0" and args.img_size < 128:
        print("[WARN] EfficientNet expects 224x224 images; overriding img_size to 224.")
        args.img_size = 224
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Training data: {args.train_dir}")
    print(f"[INFO] Validation data: {args.val_dir}")

    train_loader, val_loader, class_names = prepare_dataloaders(
        args.train_dir,
        args.val_dir,
        args.img_size,
        args.batch_size,
        args.num_workers,
        args.model,
    )

    model = build_model(args.model, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.3,
        patience=2,
    )

    best_acc = 0.0
    epochs_no_improve = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    epoch_progress = tqdm(range(1, args.epochs + 1), desc="Epochs", unit="epoch")
    for epoch in epoch_progress:
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )
        (
            val_loss,
            val_acc,
            y_true,
            y_pred,
        ) = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)
        epoch_progress.set_postfix(best=f"{best_acc:.3f}", val=f"{val_acc:.3f}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"[EPOCH {epoch:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            epochs_no_improve = 0
            best_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "class_names": class_names,
                "img_size": args.img_size,
                "model_name": args.model,
            }
            torch.save(best_state, args.artifacts_dir / "best_model.pth")
            print(f"[INFO] Saved new best checkpoint (val_acc={val_acc:.3f}).")

            cm = compute_confusion_matrix(y_true, y_pred, len(class_names))
            save_confusion_matrix(
                cm,
                class_names,
                args.artifacts_dir / "confusion_matrix.tsv",
            )
            save_confusion_matrix_png(cm, class_names, args.confusion_png)
            report = classification_report(y_true, y_pred, class_names)
            (args.artifacts_dir / "classification_report.txt").write_text(report)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print("[INFO] Early stopping triggered.")
                break

    save_history(history, args.artifacts_dir / "history.json")
    print(f"[INFO] Training complete. Best val_acc={best_acc:.3f}")

    # Optional: export ONNX using best checkpoint
    if args.export_onnx:
        checkpoint_path = args.artifacts_dir / "best_model.pth"
        if checkpoint_path.exists():
            best_state = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(best_state["model_state_dict"])
            export_onnx(model, device, args.img_size, args.onnx_path, class_names)
        else:
            print("[WARN] No checkpoint found; skipping ONNX export.")


if __name__ == "__main__":
    main()


