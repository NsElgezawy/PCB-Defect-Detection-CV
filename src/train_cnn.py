"""CNN model development and training for PCB defect crop classification.

This module reuses the preprocessing defined in ``notebooks/preparation_of_data.ipynb``
exactly:

* RGB input resized (aspect preserving) to 128x128 with LANCZOS, then padded
  with the per-image median border color.
* ``ToTensor`` followed by channel-wise ``Normalize``.
* Training-only augmentation: random 90-degree rotations and horizontal /
  vertical flips.

Dataset handling is manifest-driven (``cnn_crops/cnn_manifest_clean.csv``).
Images are loaded only through the manifest ``crop_path`` column -- never by
recursively scanning ``cnn_crops/`` -- because rejected crops also live there.
Labels are derived from ``class_name`` (never the manifest ``class_id``).

Only the ``train`` and ``val`` splits are read. The ``group_test`` split is left
completely untouched for final testing.

Outputs (under ``outputs/cnn/`` unless overridden):
    best_model.pth, training_history.csv, loss_curves.png,
    confusion_matrix.png, classification_report.json, training_config.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MANIFEST = PROJECT_ROOT / "cnn_crops" / "cnn_manifest_clean.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cnn"
DEFAULT_NORMALIZATION = PROJECT_ROOT / "normalization.json"
DEFAULT_CLASS_MAPPING = PROJECT_ROOT / "class_mapping.json"

EXPECTED_MEAN = (0.590243, 0.590243, 0.590243)
EXPECTED_STD = (0.480388, 0.480388, 0.480388)
EXPECTED_CLASS_TO_IDX = {
    "copper": 0,
    "mousebite": 1,
    "no_defect": 2,
    "open": 3,
    "pin-hole": 4,
    "short": 5,
    "spur": 6,
}

REQUIRED_MANIFEST_COLUMNS = {"crop_path", "split", "class_name", "group", "sample_id"}

LOGGER = logging.getLogger("train_cnn")


# ---------------------------------------------------------------------------
# Logging / reproducibility
# ---------------------------------------------------------------------------
def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"

    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    LOGGER.addHandler(stream)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)

    LOGGER.info("Logging to %s", log_path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    LOGGER.info("Random seed set to %d", seed)


# ---------------------------------------------------------------------------
# Preprocessing (copied from notebooks/preparation_of_data.ipynb)
# ---------------------------------------------------------------------------
def estimate_background_color(img: Image.Image) -> Tuple[int, int, int]:
    """Median color of the image border, used as padding background."""

    arr = np.asarray(img.convert("RGB"))

    border = np.concatenate(
        [
            arr[0, :, :],
            arr[-1, :, :],
            arr[:, 0, :],
            arr[:, -1, :],
        ],
        axis=0,
    )

    color = np.median(border, axis=0)

    return tuple(color.astype(np.uint8))


def resize_with_padding(img: Image.Image, size: int = 128) -> Image.Image:
    """Aspect-preserving LANCZOS resize to fit ``size``, then pad to square."""

    img = img.convert("RGB")

    original_w, original_h = img.size

    scale = min(size / original_w, size / original_h)

    new_w = max(1, round(original_w * scale))
    new_h = max(1, round(original_h * scale))

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    background = estimate_background_color(img)

    canvas = Image.new("RGB", (size, size), background)

    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2

    canvas.paste(resized, (x_offset, y_offset))

    return canvas


class RandomQuarterTurn:
    """Random 90-degree rotation (0/90/180/270) applied to a PIL image."""

    def __call__(self, image: Image.Image) -> Image.Image:
        angle = random.choice([0, 90, 180, 270])
        return image.rotate(angle, resample=Image.Resampling.BILINEAR)


def build_transform(
    mean: Sequence[float],
    std: Sequence[float],
    augment: bool,
) -> transforms.Compose:
    ops: List[object] = []
    if augment:
        ops.extend(
            [
                RandomQuarterTurn(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return transforms.Compose(ops)


class PCBCropDataset(Dataset):
    """Manifest-driven dataset for PCB defect crops."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str,
        class_to_idx: Dict[str, int],
        mean: Sequence[float],
        std: Sequence[float],
        input_size: int,
        augment: bool,
        manifest_root: Path,
    ) -> None:
        self.df = manifest[manifest["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No rows found for split '{split}'.")
        self.class_to_idx = class_to_idx
        self.input_size = input_size
        self.transform = build_transform(mean, std, augment)
        self.manifest_root = manifest_root
        self.split = split

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, crop_path: str) -> Path:
        path = Path(str(crop_path))
        if not path.is_absolute():
            path = self.manifest_root / path
        return path

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self._resolve(row["crop_path"])

        if not path.is_file():
            raise FileNotFoundError(
                f"[split={self.split}] Missing crop file: {path} "
                f"(row {idx}). The manifest must be the single source of truth."
            )

        try:
            with Image.open(path) as img:
                image = img.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - enrich error with path
            raise RuntimeError(f"Failed to read image '{path}'.") from exc

        image = resize_with_padding(image, size=self.input_size)
        image = self.transform(image)

        class_name = str(row["class_name"])
        if class_name not in self.class_to_idx:
            raise KeyError(f"Unknown class_name '{class_name}' at row {idx}.")

        label = self.class_to_idx[class_name]
        return image, torch.tensor(label, dtype=torch.long)


# ---------------------------------------------------------------------------
# Custom CNN
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Stack of 3x3 convolutions followed by max pooling."""

    def __init__(self, in_channels: int, out_channels: int, num_conv: int = 2) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        current = in_channels
        for _ in range(num_conv):
            layers.extend(
                [
                    nn.Conv2d(current, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
            current = out_channels
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PCBDefectCNN(nn.Module):
    """Small VGG-style CNN built from scratch for 128x128 PCB crops."""

    def __init__(
        self,
        num_classes: int = 7,
        in_channels: int = 3,
        base_width: int = 24,
        num_stages: int = 4,
        blocks_per_stage: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        stage_channels = [base_width * (2 ** i) for i in range(num_stages)]
        LOGGER.info("CNN feature stage channels: %s", stage_channels)

        stages: List[nn.Module] = []
        current = in_channels
        for out_channels in stage_channels:
            stages.append(
                ConvBlock(current, out_channels, num_conv=blocks_per_stage)
            )
            current = out_channels

        self.features = nn.Sequential(*stages)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(current, num_classes),
        )

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.base_width = base_width
        self.num_stages = num_stages
        self.blocks_per_stage = blocks_per_stage
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def architecture(self) -> Dict[str, int]:
        return {
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "base_width": self.base_width,
            "num_stages": self.num_stages,
            "blocks_per_stage": self.blocks_per_stage,
            "dropout": self.dropout,
            "params": sum(p.numel() for p in self.parameters()),
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        map_location: str = "cpu",
    ) -> Tuple["PCBDefectCNN", Dict]:
        """Rebuild the model using the architecture stored in a checkpoint."""

        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False
        )
        arch = checkpoint.get("architecture", {})

        model = cls(
            num_classes=int(arch.get("num_classes", 7)),
            in_channels=int(arch.get("in_channels", 3)),
            base_width=int(arch.get("base_width", 24)),
            num_stages=int(arch.get("num_stages", 4)),
            blocks_per_stage=int(arch.get("blocks_per_stage", 1)),
            dropout=float(arch.get("dropout", 0.3)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return model, checkpoint


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[PCBDefectCNN, Dict]:
    """Load a trained model for inference / evaluation."""

    model, checkpoint = PCBDefectCNN.from_checkpoint(
        checkpoint_path, map_location=str(device)
    )
    model.to(device)
    model.eval()
    return model, checkpoint


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def resolve_manifest_root(manifest_path: Path) -> Path:
    """Crop paths in the manifest are relative to the project root."""

    return PROJECT_ROOT


def load_normalization(path: Path) -> Tuple[List[float], List[float], int]:
    if not path.is_file():
        raise FileNotFoundError(f"normalization.json not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    mean = list(data["mean"])
    std = list(data["std"])
    input_size = int(data.get("input_size", 128))

    if len(mean) != 3 or len(std) != 3:
        raise ValueError("Normalization mean/std must each have 3 channel values.")
    if any(s <= 0 for s in std):
        raise ValueError("Normalization std values must be positive.")

    expected_mean = [round(v, 6) for v in EXPECTED_MEAN]
    expected_std = [round(v, 6) for v in EXPECTED_STD]
    if [round(v, 6) for v in mean] != expected_mean:
        LOGGER.warning("Normalization mean differs from notebook default: %s", mean)
    if [round(v, 6) for v in std] != expected_std:
        LOGGER.warning("Normalization std differs from notebook default: %s", std)

    return mean, std, input_size


def load_class_mapping(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"class_mapping.json not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if "class_to_idx" in data:
        class_to_idx = {str(k): int(v) for k, v in data["class_to_idx"].items()}
    else:
        class_to_idx = {
            str(k): int(v)
            for k, v in data.items()
            if isinstance(v, (int, float))
        }

    if class_to_idx != EXPECTED_CLASS_TO_IDX:
        raise ValueError(
            "class_mapping.json does not match the required mapping.\n"
            f"Expected: {EXPECTED_CLASS_TO_IDX}\nFound: {class_to_idx}"
        )

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return class_to_idx, idx_to_class


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = REQUIRED_MANIFEST_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing_columns)}")
    if len(df) == 0:
        raise ValueError(f"Manifest is empty: {path}")
    return df


def validate_splits(
    manifest: pd.DataFrame,
    class_to_idx: Dict[str, int],
) -> None:
    required_splits = {"train", "val", "group_test"}
    present_splits = set(manifest["split"].unique())
    missing = required_splits - present_splits
    if missing:
        raise ValueError(f"Manifest is missing required splits: {sorted(missing)}")

    unknown_classes = set(manifest["class_name"].unique()) - set(class_to_idx)
    if unknown_classes:
        raise ValueError(f"Manifest contains unknown class_name values: {sorted(unknown_classes)}")

    train_groups = set(manifest.loc[manifest["split"] == "train", "group"])
    val_groups = set(manifest.loc[manifest["split"] == "val", "group"])
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError(f"Train/Validation group overlap detected: {sorted(overlap)}")

    for split in ("train", "val"):
        subset = manifest[manifest["split"] == split]
        missing_for_split = set(class_to_idx) - set(subset["class_name"].unique())
        if missing_for_split:
            raise ValueError(
                f"Split '{split}' is missing classes: {sorted(missing_for_split)}"
            )

    LOGGER.info(
        "Split sizes | train=%d val=%d group_test=%d (group_test untouched)",
        int((manifest["split"] == "train").sum()),
        int((manifest["split"] == "val").sum()),
        int((manifest["split"] == "group_test").sum()),
    )
    LOGGER.info("Train groups: %s", sorted(train_groups))
    LOGGER.info("Val groups: %s", sorted(val_groups))


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> Tuple[float, float]:
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )
    return float(accuracy), float(macro_f1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

    if total_samples == 0:
        raise RuntimeError("No training samples were processed.")

    avg_loss = total_loss / total_samples
    accuracy, macro_f1 = compute_metrics(
        np.asarray(y_true), np.asarray(y_pred), num_classes
    )
    return float(avg_loss), accuracy, macro_f1


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

    if total_samples == 0:
        raise RuntimeError("No validation samples were processed.")

    avg_loss = total_loss / total_samples
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    accuracy, macro_f1 = compute_metrics(y_true_arr, y_pred_arr, num_classes)
    return float(avg_loss), accuracy, macro_f1, y_true_arr, y_pred_arr


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_loss_curves(history: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train loss", marker="o")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation loss", marker="o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], label="Train accuracy", marker="o")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Val accuracy", marker="o")
    axes[1].plot(history["epoch"], history["train_macro_f1"], label="Train macro-F1", marker="s")
    axes[1].plot(history["epoch"], history["val_macro_f1"], label="Val macro-F1", marker="s")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy and Macro-F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved loss curves to %s", path)


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Validation Confusion Matrix (best checkpoint)",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0 if cm.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=10,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved confusion matrix to %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a custom CNN for PCB defect crop classification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--normalization", type=Path, default=DEFAULT_NORMALIZATION)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_CLASS_MAPPING)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="CPU threads for PyTorch (0 = leave library default).",
    )
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--label-smoothing", type=float, default=0.0)

    parser.add_argument("--base-width", type=int, default=24)
    parser.add_argument("--num-stages", type=int, default=4)
    parser.add_argument("--blocks-per-stage", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument(
        "--scheduler",
        choices=["plateau", "none"],
        default="plateau",
        help="Learning-rate scheduler.",
    )
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=1e-5)

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Limit train batches per epoch (0 = all). For smoke tests only.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="Limit validation batches per epoch (0 = all). For smoke tests only.",
    )

    return parser.parse_args(argv)


def select_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dataloader_worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % (2 ** 32))


def build_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)

    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        worker_init_fn=dataloader_worker_init if num_workers > 0 else None,
    )
    if shuffle:
        kwargs["generator"] = generator
    if num_workers > 0:
        kwargs["persistent_workers"] = True

    return DataLoader(dataset, **kwargs)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = time.time()

    output_dir = args.output_dir.resolve()
    configure_logging(output_dir)

    LOGGER.info("=" * 72)
    LOGGER.info("PCB defect CNN training")
    LOGGER.info("=" * 72)

    device = select_device(args.device)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Torch: %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())

    set_seed(args.seed)

    if args.num_threads > 0:
        default_threads = torch.get_num_threads()
        torch.set_num_threads(args.num_threads)
        LOGGER.info(
            "PyTorch CPU threads set to %d (cpu_count=%s, library default=%d)",
            args.num_threads,
            os.cpu_count(),
            default_threads,
        )

    mean, std, json_input_size = load_normalization(args.normalization)
    if args.input_size != json_input_size:
        LOGGER.warning(
            "CLI input size (%d) differs from normalization.json (%d).",
            args.input_size,
            json_input_size,
        )
    class_to_idx, idx_to_class = load_class_mapping(args.class_mapping)
    idx_to_class_str = {int(k): v for k, v in idx_to_class.items()}
    LOGGER.info("Normalization mean=%s std=%s", mean, std)
    LOGGER.info("Class mapping (class_name -> idx): %s", class_to_idx)

    manifest = load_manifest(args.manifest)
    validate_splits(manifest, class_to_idx)

    max_train_batches = args.max_train_batches if args.max_train_batches > 0 else None
    max_val_batches = args.max_val_batches if args.max_val_batches > 0 else None

    manifest_root = resolve_manifest_root(args.manifest)

    train_dataset = PCBCropDataset(
        manifest=manifest,
        split="train",
        class_to_idx=class_to_idx,
        mean=mean,
        std=std,
        input_size=args.input_size,
        augment=True,
        manifest_root=manifest_root,
    )
    val_dataset = PCBCropDataset(
        manifest=manifest,
        split="val",
        class_to_idx=class_to_idx,
        mean=mean,
        std=std,
        input_size=args.input_size,
        augment=False,
        manifest_root=manifest_root,
    )

    LOGGER.info("Dataset sizes | train=%d val=%d", len(train_dataset), len(val_dataset))

    train_loader = build_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
    )
    val_loader = build_loader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
    )

    model = PCBDefectCNN(
        num_classes=len(class_to_idx),
        in_channels=3,
        base_width=args.base_width,
        num_stages=args.num_stages,
        blocks_per_stage=args.blocks_per_stage,
        dropout=args.dropout,
    ).to(device)

    arch = model.architecture()
    LOGGER.info("Model architecture: %s", arch)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.lr_factor,
            patience=args.lr_patience,
            min_lr=args.min_lr,
        )

    history: List[Dict[str, float]] = []
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    best_checkpoint_path = output_dir / "best_model.pth"
    history_path = output_dir / "training_history.csv"

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            num_classes=len(class_to_idx),
            max_batches=max_train_batches,
        )
        val_loss, val_acc, val_f1, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
            num_classes=len(class_to_idx),
            max_batches=max_val_batches,
        )

        current_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step(val_f1)

        epoch_time = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr,
            "epoch_time_sec": epoch_time,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(history_path, index=False)

        improved = (val_f1 > best_macro_f1) or (
            val_f1 == best_macro_f1 and val_loss < best_val_loss
        )

        if improved:
            best_macro_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class_str,
                "normalization": {"mean": mean, "std": std, "input_size": args.input_size},
                "architecture": arch,
                "config": {
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                    "label_smoothing": args.label_smoothing,
                },
            }
            torch.save(checkpoint, best_checkpoint_path)
            marker = " *best*"
        else:
            epochs_without_improvement += 1
            marker = ""

        LOGGER.info(
            "Epoch %3d/%d | lr %.2e | train loss %.4f acc %.4f f1 %.4f | "
            "val loss %.4f acc %.4f f1 %.4f | %.1fs%s",
            epoch,
            args.epochs,
            current_lr,
            train_loss,
            train_acc,
            train_f1,
            val_loss,
            val_acc,
            val_f1,
            epoch_time,
            marker,
        )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            LOGGER.info(
                "Early stopping triggered at epoch %d (no improvement for %d epochs).",
                epoch,
                epochs_without_improvement,
            )
            break

    if best_epoch < 0:
        raise RuntimeError("Training finished without producing a checkpoint.")

    total_duration = time.time() - started

    LOGGER.info("-" * 72)
    LOGGER.info("Loading best checkpoint from epoch %d: %s", best_epoch, best_checkpoint_path)
    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    final_val_loss, final_val_acc, final_val_f1, y_true, y_pred = evaluate(
        model,
        val_loader,
        criterion,
        device,
        num_classes=len(class_to_idx),
    )

    labels = [idx_to_class_str[i] for i in range(len(class_to_idx))]

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_to_idx))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_to_idx))),
    )

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False)

    plot_loss_curves(history_df, output_dir / "loss_curves.png")
    plot_confusion_matrix(cm, labels, output_dir / "confusion_matrix.png")

    report_payload = {
        "split": "validation",
        "dataset": "cnn_crops/cnn_manifest_clean.csv",
        "num_samples": int(len(y_true)),
        "class_order": labels,
        "accuracy": float(final_val_acc),
        "macro_f1": float(final_val_f1),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1_score": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "macro_avg": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1_score": float(report["macro avg"]["f1-score"]),
            "support": int(report["macro avg"]["support"]),
        },
        "weighted_avg": {
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1_score": float(report["weighted avg"]["f1-score"]),
            "support": int(report["weighted avg"]["support"]),
        },
        "confusion_matrix": cm.tolist(),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_val_macro_f1": float(checkpoint["val_macro_f1"]),
        "checkpoint_val_accuracy": float(checkpoint["val_accuracy"]),
    }

    with open(output_dir / "classification_report.json", "w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    split_counts = manifest["split"].value_counts().to_dict()

    training_config = {
        "stage": "cnn_training",
        "manifest": str(args.manifest),
        "output_dir": str(output_dir),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "seed": args.seed,
        "hyperparameters": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history),
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "patience": args.patience,
            "scheduler": args.scheduler,
            "lr_factor": args.lr_factor,
            "lr_patience": args.lr_patience,
            "min_lr": args.min_lr,
            "input_size": args.input_size,
            "num_workers": args.num_workers,
        },
        "architecture": arch,
        "preprocessing": {
            "input_size": args.input_size,
            "resize": "aspect-preserving LANCZOS",
            "padding": "median border color",
            "color_mode": "RGB",
            "tensor_conversion": "ToTensor",
            "normalization_mean": mean,
            "normalization_std": std,
            "train_augmentation": [
                "RandomQuarterTurn(0/90/180/270)",
                "RandomHorizontalFlip(p=0.5)",
                "RandomVerticalFlip(p=0.5)",
            ],
            "val_augmentation": "none",
        },
        "class_mapping": class_to_idx,
        "dataset": {
            "split_counts": {k: int(v) for k, v in split_counts.items()},
            "train_samples": int(len(train_dataset)),
            "val_samples": int(len(val_dataset)),
            "group_test_samples": int(split_counts.get("group_test", 0)),
            "group_test_used": False,
            "train_groups": sorted(manifest.loc[manifest["split"] == "train", "group"].unique().tolist()),
            "val_groups": sorted(manifest.loc[manifest["split"] == "val", "group"].unique().tolist()),
        },
        "best_model": {
            "path": str(best_checkpoint_path),
            "epoch": int(best_epoch),
            "val_loss": float(final_val_loss),
            "val_accuracy": float(final_val_acc),
            "val_macro_f1": float(final_val_f1),
        },
        "training_duration_sec": float(total_duration),
        "training_duration_human": time.strftime("%H:%M:%S", time.gmtime(total_duration)),
        "outputs": {
            "best_model": str(best_checkpoint_path),
            "training_history": str(history_path),
            "loss_curves": str(output_dir / "loss_curves.png"),
            "confusion_matrix": str(output_dir / "confusion_matrix.png"),
            "classification_report": str(output_dir / "classification_report.json"),
            "training_config": str(output_dir / "training_config.json"),
        },
    }

    with open(output_dir / "training_config.json", "w", encoding="utf-8") as handle:
        json.dump(training_config, handle, indent=2)

    LOGGER.info("=" * 72)
    LOGGER.info("Training complete")
    LOGGER.info("Best epoch: %d", best_epoch)
    LOGGER.info("Best validation accuracy: %.4f", final_val_acc)
    LOGGER.info("Best validation macro-F1: %.4f", final_val_f1)
    LOGGER.info("Checkpoint: %s", best_checkpoint_path)
    LOGGER.info("Duration: %s (%.1fs)", training_config["training_duration_human"], total_duration)
    LOGGER.info("=" * 72)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - log unexpected failures then propagate
        LOGGER.exception("Training failed with an unexpected error.")
        raise
