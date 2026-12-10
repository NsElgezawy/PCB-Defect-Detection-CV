"""Standalone CNN evaluation on the untouched group-disjoint test split.

This stage loads the best training checkpoint, applies the exact same
preprocessing used during training, and evaluates only the ``group_test``
crops from ``cnn_crops/cnn_manifest_clean.csv`` (2,526 samples).

It never trains, fine-tunes, or modifies the checkpoint, and never reads the
Train or Validation samples for evaluation.

Outputs (under ``outputs/cnn/``):
    test_confusion_matrix.png
    test_classification_report.json
    test_metrics.json
    test_predictions.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import train_cnn as tc  # reuse identical preprocessing / model / checkpoint helpers

DEFAULT_CHECKPOINT = tc.DEFAULT_OUTPUT_DIR / "best_model.pth"
DEFAULT_MANIFEST = tc.DEFAULT_MANIFEST
DEFAULT_OUTPUT_DIR = tc.DEFAULT_OUTPUT_DIR
DEFAULT_NORMALIZATION = tc.DEFAULT_NORMALIZATION
DEFAULT_CLASS_MAPPING = tc.DEFAULT_CLASS_MAPPING
DEFAULT_VALIDATION_REPORT = tc.DEFAULT_OUTPUT_DIR / "classification_report.json"
EXPECTED_GROUP_TEST_COUNT = 2526

LOGGER = logging.getLogger("evaluate_cnn")


def configure_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "test_evaluation.log"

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


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained CNN on the group-disjoint test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--normalization", type=Path, default=DEFAULT_NORMALIZATION)
    parser.add_argument("--class-mapping", type=Path, default=DEFAULT_CLASS_MAPPING)
    parser.add_argument(
        "--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="CPU threads for PyTorch (0 = leave library default).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument("--expected-count", type=int, default=EXPECTED_GROUP_TEST_COUNT)
    parser.add_argument(
        "--significant-drop",
        type=float,
        default=0.05,
        help="Per-class F1 drop (absolute) considered significant.",
    )
    return parser.parse_args(argv)


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        probs = torch.softmax(logits, dim=1)

        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
        y_prob.append(probs.detach().cpu().numpy())

    if not y_true:
        raise RuntimeError("No samples were evaluated.")

    return (
        np.asarray(y_true),
        np.asarray(y_pred),
        np.concatenate(y_prob, axis=0),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    num_classes: int,
) -> Dict:
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision = float(
        precision_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=list(range(num_classes)), average="weighted", zero_division=0)
    )

    per_class_p, per_class_r, per_class_f1, per_class_support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        zero_division=0,
    )

    per_class = {
        labels[i]: {
            "precision": float(per_class_p[i]),
            "recall": float(per_class_r[i]),
            "f1_score": float(per_class_f1[i]),
            "support": int(per_class_support[i]),
        }
        for i in range(num_classes)
    }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    weighted_p, weighted_r, _, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Group-test Confusion Matrix (best checkpoint)",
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


def load_validation_comparison(
    report_path: Path,
    test_metrics: Dict,
    labels: List[str],
    significant_drop: float,
) -> Optional[Dict]:
    if not report_path.is_file():
        LOGGER.warning("Validation report not found, skipping comparison: %s", report_path)
        return None

    with open(report_path, "r", encoding="utf-8") as handle:
        val_report = json.load(handle)

    val_accuracy = float(val_report.get("accuracy", float("nan")))
    val_macro_f1 = float(val_report.get("macro_f1", float("nan")))
    val_per_class = val_report.get("per_class", {})

    per_class_comparison: Dict[str, Dict] = {}
    for label in labels:
        val_entry = val_per_class.get(label, {})
        val_f1 = float(val_entry.get("f1_score", float("nan")))
        test_f1 = float(test_metrics["per_class"][label]["f1_score"])
        delta = test_f1 - val_f1 if np.isfinite(val_f1) else float("nan")
        per_class_comparison[label] = {
            "validation_f1": val_f1,
            "group_test_f1": test_f1,
            "f1_delta": delta,
            "group_test_support": int(test_metrics["per_class"][label]["support"]),
            "significant_drop": bool(np.isfinite(delta) and delta <= -significant_drop),
        }

    drops = {
        label: info
        for label, info in per_class_comparison.items()
        if info["significant_drop"]
    }
    sorted_deltas = sorted(
        (
            (label, info["f1_delta"])
            for label, info in per_class_comparison.items()
            if np.isfinite(info["f1_delta"])
        ),
        key=lambda item: item[1],
    )

    return {
        "validation_report": str(report_path),
        "validation_num_samples": int(val_report.get("num_samples", 0)),
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1,
        "group_test_accuracy": test_metrics["accuracy"],
        "group_test_macro_f1": test_metrics["macro_f1"],
        "accuracy_delta": test_metrics["accuracy"] - val_accuracy,
        "macro_f1_delta": test_metrics["macro_f1"] - val_macro_f1,
        "significant_drop_threshold": significant_drop,
        "per_class": per_class_comparison,
        "significant_class_drops": list(drops.keys()),
        "largest_f1_drops": [
            {"class": label, "f1_delta": float(delta)}
            for label, delta in sorted_deltas[:5]
        ],
    }


def verify_evaluation(
    manifest: pd.DataFrame,
    evaluated_df: pd.DataFrame,
    expected_count: int,
) -> Dict:
    group_test_df = manifest[manifest["split"] == "group_test"]
    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]

    manifest_group_test_rows = int(len(group_test_df))
    evaluated_count = int(len(evaluated_df))
    unique_paths = int(evaluated_df["crop_path"].nunique())

    evaluated_paths = set(evaluated_df["crop_path"])
    manifest_test_paths = set(group_test_df["crop_path"])
    train_paths = set(train_df["crop_path"])
    val_paths = set(val_df["crop_path"])

    train_overlap = evaluated_paths & train_paths
    val_overlap = evaluated_paths & val_paths

    test_groups = set(group_test_df["group"])
    train_groups = set(train_df["group"])
    val_groups = set(val_df["group"])

    checks = {
        "manifest_group_test_rows": manifest_group_test_rows,
        "expected_group_test_rows": expected_count,
        "evaluated_samples": evaluated_count,
        "unique_crop_paths_evaluated": unique_paths,
        "all_predictions_are_group_test": set(evaluated_df["split"].unique()) == {"group_test"},
        "evaluated_paths_equal_manifest_group_test": evaluated_paths == manifest_test_paths,
        "each_group_test_crop_evaluated_exactly_once": (
            evaluated_count == manifest_group_test_rows
            and unique_paths == evaluated_count
            and evaluated_paths == manifest_test_paths
        ),
        "matches_expected_count": evaluated_count == expected_count,
        "train_samples_in_evaluation": int(len(train_overlap)),
        "val_samples_in_evaluation": int(len(val_overlap)),
        "train_eval_group_overlap": sorted(test_groups & train_groups),
        "val_eval_group_overlap": sorted(test_groups & val_groups),
        "group_test_groups": sorted(test_groups),
    }

    hard_failures = [
        (not checks["all_predictions_are_group_test"], "Non group_test split present in evaluation."),
        (not checks["evaluated_paths_equal_manifest_group_test"], "Evaluated paths differ from manifest group_test paths."),
        (
            checks["train_samples_in_evaluation"] != 0 or checks["val_samples_in_evaluation"] != 0,
            "Train or Validation crop paths entered the evaluation.",
        ),
        (
            bool(checks["train_eval_group_overlap"]) or bool(checks["val_eval_group_overlap"]),
            "Group overlap between group_test and train/val detected.",
        ),
        (not checks["each_group_test_crop_evaluated_exactly_once"], "Group-test crops were not evaluated exactly once."),
        (not checks["matches_expected_count"], "Evaluated count does not match the expected count."),
    ]
    for failed, message in hard_failures:
        if failed:
            raise RuntimeError(f"Evaluation verification failed: {message}")

    return checks


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    started = time.time()

    output_dir = args.output_dir.resolve()
    configure_logging(output_dir)

    LOGGER.info("=" * 72)
    LOGGER.info("PCB defect CNN group-test evaluation")
    LOGGER.info("=" * 72)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    LOGGER.info("Device: %s", device)
    LOGGER.info("Torch: %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
        LOGGER.info("PyTorch CPU threads set to %d", args.num_threads)

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint_hash = sha256_file(args.checkpoint)
    LOGGER.info("Checkpoint: %s", args.checkpoint)
    LOGGER.info("Checkpoint SHA256: %s", checkpoint_hash)

    mean, std, input_size = tc.load_normalization(args.normalization)
    class_to_idx, idx_to_class = tc.load_class_mapping(args.class_mapping)
    idx_to_class_str = {int(k): v for k, v in idx_to_class.items()}
    labels = [idx_to_class_str[i] for i in range(len(class_to_idx))]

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
        [round(float(v), 6) for v in ckpt_norm.get("mean", [])] != [round(v, 6) for v in mean]
        or [round(float(v), 6) for v in ckpt_norm.get("std", [])] != [round(v, 6) for v in std]
        or int(ckpt_norm.get("input_size", -1)) != int(input_size)
    ):
        raise ValueError("Checkpoint normalization does not match normalization.json.")

    LOGGER.info("Checkpoint epoch: %s", checkpoint.get("epoch"))
    LOGGER.info("Checkpoint val macro-F1: %s", checkpoint.get("val_macro_f1"))
    LOGGER.info("Checkpoint val accuracy: %s", checkpoint.get("val_accuracy"))
    LOGGER.info("Class mapping: %s", class_to_idx)

    manifest = tc.load_manifest(args.manifest)
    group_test_df = manifest[manifest["split"] == "group_test"].reset_index(drop=True)
    LOGGER.info("Manifest group_test rows: %d", len(group_test_df))
    if len(group_test_df) != args.expected_count:
        raise RuntimeError(
            f"Expected {args.expected_count} group_test rows, found {len(group_test_df)}."
        )

    missing_files = [
        path for path in group_test_df["crop_path"]
        if not (PROJECT_ROOT / str(path)).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} group_test crop files are missing, e.g. {missing_files[:5]}"
        )
    LOGGER.info("All group_test crop files present: %s", True)

    dataset = tc.PCBCropDataset(
        manifest=manifest,
        split="group_test",
        class_to_idx=class_to_idx,
        mean=mean,
        std=std,
        input_size=input_size,
        augment=False,
        manifest_root=tc.PROJECT_ROOT,
    )
    if len(dataset) != args.expected_count:
        raise RuntimeError(f"Dataset length {len(dataset)} != expected {args.expected_count}.")
    if set(dataset.df["split"].unique()) != {"group_test"}:
        raise RuntimeError("Dataset unexpectedly contains non group_test rows.")

    loader = tc.build_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
        seed=0,
    )
    LOGGER.info("Evaluation samples: %d | batches: %d", len(dataset), len(loader))

    eval_start = time.time()
    y_true, y_pred, y_prob = run_inference(
        model, loader, device, num_classes=len(class_to_idx)
    )
    eval_duration = time.time() - eval_start

    if len(y_true) != args.expected_count:
        raise RuntimeError(f"Evaluated {len(y_true)} samples, expected {args.expected_count}.")

    if len(dataset.df) != len(y_true):
        raise RuntimeError("Prediction count does not match dataset length.")

    expected_true = np.asarray(
        [class_to_idx[str(name)] for name in dataset.df["class_name"]], dtype=int
    )
    if not np.array_equal(expected_true, y_true):
        raise RuntimeError(
            "Label alignment error: dataset class_name labels do not match evaluated targets."
        )

    metrics = compute_metrics(y_true, y_pred, labels, len(class_to_idx))
    cm = metrics["confusion_matrix"]

    predictions = dataset.df[
        ["crop_path", "split", "group", "sample_id", "defect_idx", "class_name"]
    ].copy()
    predictions["true_label_idx"] = y_true
    predictions["predicted_label_idx"] = y_pred
    predictions["predicted_class"] = [idx_to_class_str[int(i)] for i in y_pred]
    predictions["confidence"] = y_prob[np.arange(len(y_pred)), y_pred]
    predictions["correct"] = (y_true == y_pred).astype(int)
    for class_index in range(len(class_to_idx)):
        predictions[f"prob_{idx_to_class_str[class_index]}"] = y_prob[:, class_index]

    verification = verify_evaluation(manifest, predictions, args.expected_count)

    validation_comparison = load_validation_comparison(
        args.validation_report,
        metrics,
        labels,
        args.significant_drop,
    )

    predictions_path = output_dir / "test_predictions.csv"
    confusion_path = output_dir / "test_confusion_matrix.png"
    report_path = output_dir / "test_classification_report.json"
    metrics_path = output_dir / "test_metrics.json"

    predictions.to_csv(predictions_path, index=False)
    plot_confusion_matrix(cm, labels, confusion_path)

    report_payload = {
        "split": "group_test",
        "dataset": "cnn_crops/cnn_manifest_clean.csv",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "num_samples": int(len(y_true)),
        "class_order": labels,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "per_class": metrics["per_class"],
        "macro_avg": {
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1_score": metrics["macro_f1"],
            "support": int(len(y_true)),
        },
        "weighted_avg": {
            "precision": metrics["weighted_precision"],
            "recall": metrics["weighted_recall"],
            "f1_score": metrics["weighted_f1"],
            "support": int(len(y_true)),
        },
        "confusion_matrix": cm.tolist(),
        "checkpoint_val_macro_f1": float(checkpoint.get("val_macro_f1", float("nan"))),
        "checkpoint_val_accuracy": float(checkpoint.get("val_accuracy", float("nan"))),
        "validation_comparison": validation_comparison,
        "verification": verification,
    }
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report_payload, handle, indent=2)

    metrics_payload = {
        "stage": "cnn_group_test_evaluation",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "split": "group_test",
        "dataset": "cnn_crops/cnn_manifest_clean.csv",
        "num_samples": int(len(y_true)),
        "class_order": labels,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix": cm.tolist(),
        "validation_comparison": validation_comparison,
        "verification": verification,
        "evaluation_duration_sec": float(eval_duration),
        "outputs": {
            "test_confusion_matrix": str(confusion_path),
            "test_classification_report": str(report_path),
            "test_metrics": str(metrics_path),
            "test_predictions": str(predictions_path),
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    LOGGER.info("-" * 72)
    LOGGER.info(
        "Group-test | n=%d | accuracy=%.6f | macro P=%.6f R=%.6f F1=%.6f",
        len(y_true),
        metrics["accuracy"],
        metrics["macro_precision"],
        metrics["macro_recall"],
        metrics["macro_f1"],
    )
    LOGGER.info(
        "Per-class F1: %s",
        {label: round(metrics["per_class"][label]["f1_score"], 4) for label in labels},
    )
    LOGGER.info("Verification: %s", verification)

    if validation_comparison is not None:
        LOGGER.info("-" * 72)
        LOGGER.info("Validation vs Group-test")
        LOGGER.info(
            "Validation  accuracy=%.6f macro-F1=%.6f (n=%d)",
            validation_comparison["validation_accuracy"],
            validation_comparison["validation_macro_f1"],
            validation_comparison["validation_num_samples"],
        )
        LOGGER.info(
            "Group-test  accuracy=%.6f macro-F1=%.6f (n=%d)",
            validation_comparison["group_test_accuracy"],
            validation_comparison["group_test_macro_f1"],
            int(len(y_true)),
        )
        LOGGER.info(
            "Delta (test - val): accuracy=%+.6f macro-F1=%+.6f",
            validation_comparison["accuracy_delta"],
            validation_comparison["macro_f1_delta"],
        )
        LOGGER.info(
            "Significant class drops (<= -%.2f F1): %s",
            args.significant_drop,
            validation_comparison["significant_class_drops"],
        )
        LOGGER.info(
            "Largest F1 drops: %s",
            validation_comparison["largest_f1_drops"],
        )

    LOGGER.info("=" * 72)
    LOGGER.info("Evaluation complete in %.1fs", time.time() - started)
    LOGGER.info("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - log unexpected failures then propagate
        LOGGER.exception("Evaluation failed with an unexpected error.")
        raise
