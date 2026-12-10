"""CNN + Morphology integration for PCB defect detection.

This stage fuses the morphology detector's candidate proposals
(``outputs/morph/candidates.csv``) with the trained CNN classifier
(``outputs/cnn/best_model.pth``).

For every morphology candidate the CNN produces a 7-class probability
distribution. A configurable confidence threshold (default 0.60) and the
``no_defect`` class drive the accept / reject / low-confidence decision.

The CNN is never retrained and the checkpoint is never modified. Existing
datasets, morphology outputs and CNN evaluation outputs are read-only.

Outputs (under ``outputs/hybrid/`` unless overridden):
    candidate_predictions.csv
    final_detections.json
    integration_summary.json
    integration.log
    visualizations/<image_id>.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import train_cnn as tc  # reuse identical preprocessing / model / checkpoint helpers

DEFAULT_CANDIDATES = PROJECT_ROOT / "outputs" / "morph" / "candidates.csv"
DEFAULT_CHECKPOINT = tc.DEFAULT_OUTPUT_DIR / "best_model.pth"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hybrid"
DEFAULT_NORMALIZATION = tc.DEFAULT_NORMALIZATION
DEFAULT_CLASS_MAPPING = tc.DEFAULT_CLASS_MAPPING
DEFAULT_CONFIDENCE_THRESHOLD = 0.60

NO_DEFECT_CLASS = "no_defect"

# Pretty labels used for reports / visualizations (CNN canonical names).
DISPLAY_NAMES: Dict[str, str] = {
    "copper": "Copper",
    "mousebite": "Mousebite",
    "no_defect": "No Defect",
    "open": "Open",
    "pin-hole": "Pin-hole",
    "short": "Short",
    "spur": "Spur",
}

STATUS_ACCEPTED = "accepted"
STATUS_REJECTED = "rejected"
STATUS_LOW_CONFIDENCE = "low_confidence"

# BGR colors for visualization.
COLOR_ACCEPTED = (0, 180, 0)
COLOR_REJECTED = (0, 0, 255)
COLOR_LOW_CONFIDENCE = (0, 165, 255)

REQUIRED_CANDIDATE_COLUMNS = {
    "image_id",
    "defect_idx",
    "class_id",
    "class_name",
    "score",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "crop_path",
    "source_test_path",
}

LOGGER = logging.getLogger("integrate_cnn")


# ---------------------------------------------------------------------------
# Logging / helpers
# ---------------------------------------------------------------------------
def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "integration.log"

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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(path_str: str) -> Path:
    path = Path(str(path_str))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _py(value):
    """Convert numpy scalar types to native Python types for JSON."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


# ---------------------------------------------------------------------------
# Candidate loading / validation
# ---------------------------------------------------------------------------
def load_candidates(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Candidates CSV not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(df) == 0:
        raise ValueError(f"Candidates CSV is empty: {path}")

    missing = REQUIRED_CANDIDATE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Candidates CSV is missing columns: {sorted(missing)}")

    numeric_int = [
        "defect_idx",
        "class_id",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
    ]
    for column in numeric_int:
        df[column] = df[column].astype(int)

    df["score"] = df["score"].astype(float)
    df["image_id"] = df["image_id"].astype(str)

    # Preserve original candidate ordering with a stable key.
    df = df.reset_index(drop=True)
    df["_order"] = np.arange(len(df), dtype=int)

    keys = list(zip(df["image_id"], df["defect_idx"]))
    if len(set(keys)) != len(keys):
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        raise ValueError(f"Duplicate (image_id, defect_idx) candidates: {duplicates[:10]}")

    return df


TTA_VARIANTS = {"none": 1, "d4": 4, "d8": 8}


def dihedral_image(image: Image.Image, index: int) -> Image.Image:
    """Return one of the eight dihedral symmetries of ``image``."""
    if index == 0:
        return image
    if index == 1:
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if index == 2:
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if index == 3:
        return image.transpose(Image.Transpose.ROTATE_180)
    if index == 4:
        return image.rotate(90, expand=False)
    if index == 5:
        return image.rotate(180, expand=False)
    if index == 6:
        return image.rotate(270, expand=False)
    if index == 7:
        return image.transpose(Image.Transpose.TRANSPOSE)
    raise ValueError(f"Dihedral index must be within [0, 7], got {index}")


class CandidateCropDataset(Dataset):
    """Reads morphology candidate crops with the training-time preprocessing."""

    def __init__(
        self,
        candidates: pd.DataFrame,
        mean: Sequence[float],
        std: Sequence[float],
        input_size: int,
        tta: str = "none",
    ) -> None:
        self.candidates = candidates.reset_index(drop=True)
        self.input_size = int(input_size)
        self.transform = tc.build_transform(mean, std, augment=False)
        if tta not in TTA_VARIANTS:
            raise ValueError(f"Unknown TTA mode: {tta}")
        self.tta_k = TTA_VARIANTS[tta]

        missing = [
            path for path in self.candidates["crop_path"]
            if not resolve_path(path).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} candidate crop files are missing, e.g. {missing[:5]}"
            )

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.candidates.iloc[idx]
        path = resolve_path(row["crop_path"])

        with Image.open(path) as img:
            image = img.convert("RGB")

        image = tc.resize_with_padding(image, size=self.input_size)
        if self.tta_k == 1:
            return self.transform(image), int(idx)
        variants = [
            self.transform(dihedral_image(image, k))
            for k in range(self.tta_k)
        ]
        return torch.stack(variants), int(idx)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_candidates: int,
    num_classes: int,
) -> np.ndarray:
    model.eval()
    probs = np.zeros((num_candidates, num_classes), dtype=np.float64)
    seen = np.zeros(num_candidates, dtype=bool)

    for images, indices in loader:
        if images.dim() == 5:
            # (batch, tta, channels, height, width) -> average probabilities.
            batch, tta = images.shape[:2]
            flat = images.reshape(batch * tta, *images.shape[2:])
            logits = model(flat.to(device, non_blocking=True))
            flat_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            batch_probs = flat_probs.reshape(batch, tta, -1).mean(axis=1)
        else:
            logits = model(images.to(device, non_blocking=True))
            batch_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()

        idx_array = indices.numpy()
        probs[idx_array] = batch_probs
        seen[idx_array] = True

    if not seen.all():
        missing = np.flatnonzero(~seen).tolist()
        raise RuntimeError(
            f"{len(missing)} candidates received no prediction, e.g. {missing[:10]}"
        )

    return probs


# ---------------------------------------------------------------------------
# Decision logic / record building
# ---------------------------------------------------------------------------
def decide(
    predicted_class: str,
    confidence: float,
    threshold: float,
) -> Tuple[str, bool, str]:
    """Return (status, accepted, final_class)."""
    if predicted_class == NO_DEFECT_CLASS:
        return STATUS_REJECTED, False, NO_DEFECT_CLASS
    if confidence < threshold:
        return STATUS_LOW_CONFIDENCE, False, ""
    return STATUS_ACCEPTED, True, predicted_class


def fuse_prediction(
    predicted_class: str,
    prob_by_class: Dict[str, float],
    morph_class: str,
    fusion: Optional[Dict],
) -> Tuple[str, bool, str]:
    """Apply evidence-based morphology specialised overrides to a CNN label.

    The morphology topology classifier is a specialist for a subset of classes
    (notably Short) where it is far more accurate than the small CNN on tight
    morphology crops. These rules are disabled unless a fusion config is given
    (the factors are selected on the validation split, never on group-test).
    """
    if not fusion or predicted_class == NO_DEFECT_CLASS:
        return predicted_class, False, ""

    short_from = {str(c).lower() for c in fusion.get("short_override_from", [])}
    if morph_class == "short" and predicted_class in short_from:
        return "short", True, "morph_short_specialist"

    open_margin = float(fusion.get("open_margin", 0.0) or 0.0)
    if open_margin > 0.0 and morph_class == "open":
        open_from = {str(c).lower() for c in fusion.get("open_override_from", ["spur", "copper"])}
        if predicted_class in open_from:
            return "open", True, "morph_open_specialist"
        if predicted_class == "mousebite":
            p_open = float(prob_by_class.get("open", 0.0))
            p_mouse = float(prob_by_class.get("mousebite", 0.0))
            if p_mouse <= 0.0 or p_open >= open_margin * p_mouse:
                return "open", True, "morph_open_margin"

    return predicted_class, False, ""


def build_records(
    candidates: pd.DataFrame,
    probs: np.ndarray,
    class_order: List[str],
    threshold: float,
    fusion: Optional[Dict] = None,
) -> List[Dict]:
    records: List[Dict] = []
    for i in range(len(candidates)):
        row = candidates.iloc[i]
        prob = probs[i]
        pred_idx = int(np.argmax(prob))
        predicted_class = class_order[pred_idx]
        confidence = float(prob[pred_idx])

        prob_by_class = {name: float(prob[ci]) for ci, name in enumerate(class_order)}
        morph_class = str(row["class_name"]).strip().lower()
        fused_class, fusion_applied, fusion_rule = fuse_prediction(
            predicted_class, prob_by_class, morph_class, fusion
        )

        status, accepted, final_class = decide(fused_class, confidence, threshold)

        record = {
            "image_id": str(row["image_id"]),
            "defect_idx": int(row["defect_idx"]),
            "bbox_x1": int(row["bbox_x1"]),
            "bbox_y1": int(row["bbox_y1"]),
            "bbox_x2": int(row["bbox_x2"]),
            "bbox_y2": int(row["bbox_y2"]),
            "morph_class_id": int(row["class_id"]),
            "morph_class": str(row["class_name"]),
            "morph_score": float(row["score"]),
            "cnn_predicted_class": predicted_class,
            "cnn_predicted_class_display": DISPLAY_NAMES.get(
                predicted_class, predicted_class
            ),
            "cnn_confidence": confidence,
            "fused_class": fused_class,
            "fusion_applied": bool(fusion_applied),
            "fusion_rule": fusion_rule,
            "status": status,
            "accepted": bool(accepted),
            "final_class": final_class,
            "crop_path": str(row["crop_path"]),
            "source_test_path": str(row["source_test_path"]),
            "_order": int(row["_order"]),
        }
        for ci, class_name in enumerate(class_order):
            record[f"prob_{class_name}"] = float(prob[ci])

        records.append(record)

    return records


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_records(
    candidates: pd.DataFrame,
    records: List[Dict],
    class_order: List[str],
    image_sizes: Dict[str, Tuple[int, int]],
) -> Dict:
    total = len(candidates)
    keys = [(r["image_id"], r["defect_idx"]) for r in records]

    coord_errors: List[Dict] = []
    prob_errors: List[Dict] = []
    conf_errors: List[Dict] = []
    preserved_errors: List[Dict] = []

    for rec, (_, row) in zip(records, candidates.iterrows()):
        image_id = rec["image_id"]
        width, height = image_sizes[image_id]
        x1, y1, x2, y2 = rec["bbox_x1"], rec["bbox_y1"], rec["bbox_x2"], rec["bbox_y2"]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            coord_errors.append(
                {"image_id": image_id, "defect_idx": rec["defect_idx"],
                 "box": [x1, y1, x2, y2], "image_size": [width, height]}
            )

        prob_sum = sum(rec[f"prob_{c}"] for c in class_order)
        if abs(prob_sum - 1.0) > 1e-4:
            prob_errors.append(
                {"image_id": image_id, "defect_idx": rec["defect_idx"], "sum": prob_sum}
            )

        max_prob = max(rec[f"prob_{c}"] for c in class_order)
        if not (0.0 <= rec["cnn_confidence"] <= 1.0) or abs(
            max_prob - rec["cnn_confidence"]
        ) > 1e-6:
            conf_errors.append(
                {"image_id": image_id, "defect_idx": rec["defect_idx"],
                 "confidence": rec["cnn_confidence"], "max_prob": max_prob}
            )

        if (
            int(row["bbox_x1"]) != x1
            or int(row["bbox_y1"]) != y1
            or int(row["bbox_x2"]) != x2
            or int(row["bbox_y2"]) != y2
            or int(row["defect_idx"]) != rec["defect_idx"]
        ):
            preserved_errors.append(
                {"image_id": image_id, "defect_idx": rec["defect_idx"]}
            )

    checks = {
        "candidates_total": total,
        "records_total": len(records),
        "unique_candidate_keys": len(set(keys)),
        "each_candidate_processed_exactly_once": (
            len(records) == total and len(set(keys)) == total
        ),
        "image_ids_preserved": sorted({r["image_id"] for r in records})
        == sorted({str(v) for v in candidates["image_id"]}),
        "bbox_coordinates_preserved": len(preserved_errors) == 0,
        "bbox_coordinates_valid": len(coord_errors) == 0,
        "probabilities_sum_to_one": len(prob_errors) == 0,
        "confidence_matches_max_probability": len(conf_errors) == 0,
        "coordinate_error_examples": coord_errors[:5],
        "probability_error_examples": prob_errors[:5],
        "confidence_error_examples": conf_errors[:5],
        "preserved_error_examples": preserved_errors[:5],
    }

    hard_failures = [
        (not checks["each_candidate_processed_exactly_once"],
         "Not every candidate was processed exactly once."),
        (not checks["image_ids_preserved"], "Image IDs were not preserved."),
        (not checks["bbox_coordinates_preserved"], "Bounding box coordinates changed."),
        (not checks["bbox_coordinates_valid"], "Invalid bounding box coordinates."),
        (not checks["probabilities_sum_to_one"], "Probabilities do not sum to 1."),
        (not checks["confidence_matches_max_probability"],
         "Confidence is not the max class probability."),
    ]
    for failed, message in hard_failures:
        if failed:
            raise RuntimeError(f"Integration verification failed: {message}")

    return checks


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def draw_visualizations(
    records: List[Dict],
    image_sizes: Dict[str, Tuple[int, int]],
    vis_dir: Path,
) -> List[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)

    by_image: Dict[str, List[Dict]] = {}
    for rec in records:
        by_image.setdefault(rec["image_id"], []).append(rec)

    written: List[str] = []
    for image_id, image_records in by_image.items():
        source = resolve_path(image_records[0]["source_test_path"])
        image = cv2.imread(str(source))
        if image is None:
            raise RuntimeError(f"Could not read source image for visualization: {source}")

        for rec in sorted(image_records, key=lambda r: r["defect_idx"]):
            color = {
                STATUS_ACCEPTED: COLOR_ACCEPTED,
                STATUS_REJECTED: COLOR_REJECTED,
                STATUS_LOW_CONFIDENCE: COLOR_LOW_CONFIDENCE,
            }[rec["status"]]

            x1, y1, x2, y2 = (
                rec["bbox_x1"], rec["bbox_y1"], rec["bbox_x2"], rec["bbox_y2"]
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            label = (
                f"#{rec['defect_idx']} {rec['cnn_predicted_class_display']} "
                f"{rec['cnn_confidence']:.2f} [{rec['status']}]"
            )
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )
            text_x = max(0, x1)
            text_y = max(th + 4, y1 - 4)
            cv2.rectangle(
                image,
                (text_x, text_y - th - 4),
                (text_x + tw + 4, text_y + baseline - 1),
                color,
                -1,
            )
            cv2.putText(
                image,
                label,
                (text_x + 2, text_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        out_path = vis_dir / f"{image_id}.jpg"
        if not cv2.imwrite(str(out_path), image):
            raise RuntimeError(f"Failed to write visualization: {out_path}")
        written.append(str(out_path))
        LOGGER.info("Saved visualization: %s", out_path)

    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Integrate morphology candidates with the trained CNN classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--normalization", type=Path, default=DEFAULT_NORMALIZATION)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_CLASS_MAPPING)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="CPU threads for PyTorch (0 = leave library default).",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
    )
    parser.add_argument(
        "--fusion-config",
        type=Path,
        default=None,
        help=(
            "Optional JSON with evidence-based morphology specialist overrides "
            "(selected on validation). Omit to keep pure-CNN behaviour."
        ),
    )
    parser.add_argument(
        "--tta",
        choices=["none", "d4", "d8"],
        default="none",
        help=(
            "Test-time augmentation over the dihedral group: none, d4 (four "
            "flips) or d8 (four flips + four 90-degree rotations), averaged "
            "in probability space. Selected on validation."
        ),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Skip annotated image generation.",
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = time.time()

    if not (0.0 <= args.confidence_threshold <= 1.0):
        raise ValueError("--confidence-threshold must be within [0, 1].")

    fusion: Optional[Dict] = None
    fusion_path: Optional[Path] = None
    if args.fusion_config is not None:
        fusion_path = args.fusion_config.resolve()
        if not fusion_path.is_file():
            raise FileNotFoundError(f"Fusion config not found: {fusion_path}")
        with open(fusion_path, "r", encoding="utf-8") as handle:
            fusion = json.load(handle)
        if not isinstance(fusion, dict):
            raise ValueError("Fusion config must be a JSON object.")

    output_dir = args.output_dir.resolve()
    configure_logging(output_dir)
    if fusion_path is not None:
        LOGGER.info("Fusion config: %s | %s", fusion_path, fusion)
    else:
        LOGGER.info("Fusion config: disabled (pure CNN argmax)")

    LOGGER.info("=" * 72)
    LOGGER.info("PCB defect CNN + Morphology integration")
    LOGGER.info("=" * 72)

    device = select_device(args.device)
    LOGGER.info("Device: %s", device)
    LOGGER.info("Torch: %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())
    LOGGER.info("Confidence threshold: %.4f", args.confidence_threshold)
    LOGGER.info("Test-time augmentation: %s", args.tta)

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
        LOGGER.info("PyTorch CPU threads set to %d", args.num_threads)

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    checkpoint_hash = sha256_file(args.checkpoint)
    LOGGER.info("Checkpoint: %s", args.checkpoint)
    LOGGER.info("Checkpoint SHA256: %s", checkpoint_hash)

    # Reuse the training-side normalization, class mapping and model loader.
    mean, std, input_size = tc.load_normalization(args.normalization)
    class_to_idx, idx_to_class = tc.load_class_mapping(args.class_mapping)
    idx_to_class_int = {int(k): v for k, v in idx_to_class.items()}
    class_order = [idx_to_class_int[i] for i in range(len(class_to_idx))]
    LOGGER.info("Class order: %s", class_order)

    model, checkpoint = tc.load_model_from_checkpoint(args.checkpoint, device)
    model.eval()

    ckpt_class = checkpoint.get("class_to_idx")
    if ckpt_class != class_to_idx:
        raise ValueError(
            "Checkpoint class mapping does not match class_mapping.json: "
            f"{ckpt_class} vs {class_to_idx}"
        )
    ckpt_norm = checkpoint.get("normalization", {})
    if (
        [round(float(v), 6) for v in ckpt_norm.get("mean", [])]
        != [round(v, 6) for v in mean]
        or [round(float(v), 6) for v in ckpt_norm.get("std", [])]
        != [round(v, 6) for v in std]
        or int(ckpt_norm.get("input_size", -1)) != int(input_size)
    ):
        raise ValueError("Checkpoint normalization does not match normalization.json.")
    LOGGER.info("Checkpoint epoch: %s", checkpoint.get("epoch"))
    LOGGER.info("Checkpoint val macro-F1: %s", checkpoint.get("val_macro_f1"))

    candidates = load_candidates(args.candidates)
    LOGGER.info(
        "Loaded %d candidates from %d image(s): %s",
        len(candidates),
        candidates["image_id"].nunique(),
        sorted(candidates["image_id"].unique()),
    )

    # Cache source image sizes and validate source files once per image.
    image_sizes: Dict[str, Tuple[int, int]] = {}
    for image_id, group in candidates.groupby("image_id", sort=False):
        source = resolve_path(group.iloc[0]["source_test_path"])
        if not source.is_file():
            raise FileNotFoundError(f"Source test image not found: {source}")
        with Image.open(source) as img:
            image_sizes[str(image_id)] = (int(img.width), int(img.height))

    dataset = CandidateCropDataset(
        candidates=candidates,
        mean=mean,
        std=std,
        input_size=input_size,
        tta=args.tta,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    LOGGER.info(
        "Batched inference | samples=%d | batch_size=%d | batches=%d",
        len(dataset),
        args.batch_size,
        len(loader),
    )

    inference_start = time.time()
    probs = run_inference(
        model,
        loader,
        device,
        num_candidates=len(candidates),
        num_classes=len(class_to_idx),
    )
    inference_duration = time.time() - inference_start
    LOGGER.info("Inference complete in %.3fs", inference_duration)

    records = build_records(
        candidates,
        probs,
        class_order,
        threshold=args.confidence_threshold,
        fusion=fusion,
    )

    verification = validate_records(
        candidates, records, class_order, image_sizes
    )

    # Aggregate summary statistics.
    status_counts = {
        STATUS_ACCEPTED: sum(1 for r in records if r["status"] == STATUS_ACCEPTED),
        STATUS_REJECTED: sum(1 for r in records if r["status"] == STATUS_REJECTED),
        STATUS_LOW_CONFIDENCE: sum(
            1 for r in records if r["status"] == STATUS_LOW_CONFIDENCE
        ),
    }
    accepted_by_class = {c: 0 for c in class_order}
    predicted_by_class = {c: 0 for c in class_order}
    morphed_by_class = {c: 0 for c in class_order}
    fusion_rule_counts: Dict[str, int] = {}
    agreement = 0
    for rec in records:
        predicted_by_class[rec["cnn_predicted_class"]] += 1
        morphed_by_class[rec["fused_class"]] += 1
        if rec["fusion_applied"]:
            rule = rec["fusion_rule"] or "unknown"
            fusion_rule_counts[rule] = fusion_rule_counts.get(rule, 0) + 1
        if rec["accepted"]:
            accepted_by_class[rec["final_class"]] += 1
        morph_canonical = str(rec["morph_class"]).strip().lower()
        if morph_canonical == rec["cnn_predicted_class"]:
            agreement += 1

    # Write candidate_predictions.csv (every candidate, exactly once).
    predictions_df = pd.DataFrame(records).sort_values("_order").reset_index(drop=True)
    predictions_df = predictions_df.drop(columns=["_order"])
    predictions_path = output_dir / "candidate_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    LOGGER.info("Saved candidate predictions: %s", predictions_path)

    # Write final_detections.json.
    images_payload: Dict[str, Dict] = {}
    for image_id, group in candidates.groupby("image_id", sort=False):
        image_records = [
            r for r in records if r["image_id"] == str(image_id)
        ]
        image_records.sort(key=lambda r: r["defect_idx"])
        serializable = []
        for r in image_records:
            entry = {k: _py(v) for k, v in r.items() if k != "_order"}
            entry["probabilities"] = {
                c: float(r[f"prob_{c}"]) for c in class_order
            }
            serializable.append(entry)

        images_payload[str(image_id)] = {
            "source_test_path": str(group.iloc[0]["source_test_path"]),
            "candidates": serializable,
            "final_detections": [e for e in serializable if e["accepted"]],
            "rejected_candidates": [
                e["defect_idx"] for e in serializable
                if e["status"] == STATUS_REJECTED
            ],
            "low_confidence_candidates": [
                e["defect_idx"] for e in serializable
                if e["status"] == STATUS_LOW_CONFIDENCE
            ],
        }

    final_detections_path = output_dir / "final_detections.json"
    final_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "confidence_threshold": args.confidence_threshold,
        "tta": args.tta,
        "fusion_config": fusion,
        "class_order": class_order,
        "num_images": len(images_payload),
        "num_candidates": len(records),
        "num_final_detections": status_counts[STATUS_ACCEPTED],
        "images": images_payload,
    }
    with open(final_detections_path, "w", encoding="utf-8") as handle:
        json.dump(final_payload, handle, indent=2)
    LOGGER.info("Saved final detections: %s", final_detections_path)

    # Visualizations.
    visualization_paths: List[str] = []
    if not args.no_visualizations:
        visualization_paths = draw_visualizations(
            records, image_sizes, output_dir / "visualizations"
        )

    total_duration = time.time() - started

    summary = {
        "stage": "cnn_morphology_integration",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "candidates_csv": str(args.candidates),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "confidence_threshold": args.confidence_threshold,
        "tta": args.tta,
        "fusion_enabled": bool(fusion),
        "fusion_config": fusion,
        "fusion_config_path": str(fusion_path) if fusion_path else None,
        "fusion_rule_counts": fusion_rule_counts,
        "class_order": class_order,
        "num_images": int(candidates["image_id"].nunique()),
        "num_candidates": int(len(records)),
        "status_counts": status_counts,
        "accepted": status_counts[STATUS_ACCEPTED],
        "rejected": status_counts[STATUS_REJECTED],
        "low_confidence": status_counts[STATUS_LOW_CONFIDENCE],
        "accepted_by_class": accepted_by_class,
        "predicted_by_class": predicted_by_class,
        "fused_by_class": morphed_by_class,
        "morph_cnn_class_agreement": {
            "agree": int(agreement),
            "total": int(len(records)),
            "rate": (agreement / len(records)) if records else 0.0,
        },
        "verification": verification,
        "inference_duration_sec": float(inference_duration),
        "total_duration_sec": float(total_duration),
        "outputs": {
            "candidate_predictions": str(predictions_path),
            "final_detections": str(final_detections_path),
            "integration_summary": str(output_dir / "integration_summary.json"),
            "integration_log": str(output_dir / "integration.log"),
            "visualizations": visualization_paths,
        },
    }
    summary_path = output_dir / "integration_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    LOGGER.info("Saved integration summary: %s", summary_path)

    LOGGER.info("-" * 72)
    LOGGER.info("Candidates processed: %d (images: %d)", len(records), summary["num_images"])
    LOGGER.info(
        "Accepted: %d | Rejected (no_defect): %d | Low confidence: %d",
        status_counts[STATUS_ACCEPTED],
        status_counts[STATUS_REJECTED],
        status_counts[STATUS_LOW_CONFIDENCE],
    )
    LOGGER.info("Accepted by class: %s", accepted_by_class)
    LOGGER.info("Predicted by class: %s", predicted_by_class)
    if fusion:
        LOGGER.info(
            "Fusion overrides: %d %s",
            sum(fusion_rule_counts.values()),
            fusion_rule_counts,
        )
    LOGGER.info(
        "Morphology/CNN agreement: %d/%d (%.1f%%)",
        agreement,
        len(records),
        100.0 * summary["morph_cnn_class_agreement"]["rate"],
    )
    LOGGER.info("Verification: %s", verification)
    LOGGER.info("=" * 72)
    LOGGER.info("Integration complete in %.2fs", total_duration)
    LOGGER.info("=" * 72)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - log unexpected failures then propagate
        LOGGER.exception("Integration failed with an unexpected error.")
        raise
