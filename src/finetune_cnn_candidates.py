"""Fine-tune the PCB CNN on morphology-generated candidate crops.

This is a single controlled fine-tuning experiment. It starts from the frozen
baseline checkpoint, trains on train-split candidate crops only (labels assigned
by GT IoU), selects on val-split candidate macro-F1, and writes a separate
checkpoint. The baseline checkpoint is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
import torch.nn as nn

import train_cnn as tc

LOGGER = logging.getLogger("finetune_candidates")
ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "outputs/experiments/cnn_finetune/finetune_manifest.csv")
    p.add_argument("--base-checkpoint", type=Path, default=ROOT / "outputs/cnn/best_model.pth")
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/experiments/cnn_finetune")
    p.add_argument("--normalization", type=Path, default=ROOT / "normalization.json")
    p.add_argument("--class-mapping", type=Path, default=ROOT / "class_mapping.json")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    started = time.time()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tc.configure_logging(output_dir)
    LOGGER.info("=" * 72)
    LOGGER.info("CNN candidate-crop fine-tuning")
    LOGGER.info("=" * 72)

    device = tc.select_device("cpu")
    tc.set_seed(args.seed)
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    base_hash = hashlib.sha256(args.base_checkpoint.read_bytes()).hexdigest()
    LOGGER.info("Base checkpoint: %s (SHA256 %s)", args.base_checkpoint, base_hash)

    mean, std, json_size = tc.load_normalization(args.normalization)
    if args.input_size != json_size:
        raise ValueError("Input size differs from normalization.json")
    class_to_idx, idx_to_class = tc.load_class_mapping(args.class_mapping)

    manifest = pd.read_csv(args.manifest, dtype={"sample_id": str}, keep_default_na=False)
    for split in ("train", "val"):
        unknown = set(manifest.loc[manifest["split"] == split, "class_name"]) - set(class_to_idx)
        if unknown:
            raise ValueError(f"Unknown classes in {split}: {sorted(unknown)}")
    train_ids = set(manifest.loc[manifest["split"] == "train", "sample_id"])
    val_ids = set(manifest.loc[manifest["split"] == "val", "sample_id"])
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"Train/val sample leakage: {sorted(overlap)[:5]}")

    train_ds = tc.PCBCropDataset(
        manifest=manifest, split="train", class_to_idx=class_to_idx,
        mean=mean, std=std, input_size=args.input_size, augment=True,
        manifest_root=ROOT,
    )
    val_ds = tc.PCBCropDataset(
        manifest=manifest, split="val", class_to_idx=class_to_idx,
        mean=mean, std=std, input_size=args.input_size, augment=False,
        manifest_root=ROOT,
    )
    LOGGER.info("Dataset | train=%d val=%d | train groups=%d val groups=%d",
                len(train_ds), len(val_ds), len(train_ids), len(val_ids))
    LOGGER.info("Train class counts: %s",
                manifest[manifest["split"] == "train"]["class_name"].value_counts().to_dict())

    train_loader = tc.build_loader(train_ds, batch_size=args.batch_size, shuffle=True,
                                   num_workers=args.num_workers, device=device, seed=args.seed)
    val_loader = tc.build_loader(val_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, device=device, seed=args.seed)

    model, checkpoint = tc.load_model_from_checkpoint(args.base_checkpoint, device)
    ckpt_class = checkpoint.get("class_to_idx")
    if ckpt_class and dict(ckpt_class) != dict(class_to_idx):
        raise ValueError("Checkpoint class mapping mismatch")
    LOGGER.info("Loaded baseline epoch=%s val_macro_f1=%s",
                checkpoint.get("epoch"), checkpoint.get("val_macro_f1"))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: List[Dict[str, float]] = []
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = -1
    stale = 0
    best_path = output_dir / "best_model.pth"
    history_path = output_dir / "training_history.csv"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc, train_f1 = tc.train_one_epoch(
            model, train_loader, criterion, optimizer, device, num_classes=len(class_to_idx)
        )
        val_loss, val_acc, val_f1, _, _ = tc.evaluate(
            model, val_loader, criterion, device, num_classes=len(class_to_idx)
        )
        improved = (val_f1 > best_f1) or (val_f1 == best_f1 and val_loss < best_loss)
        if improved:
            best_f1, best_loss, best_epoch = val_f1, val_loss, epoch
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "class_to_idx": class_to_idx,
                "idx_to_class": {int(k): v for k, v in idx_to_class.items()},
                "normalization": {"mean": mean, "std": std, "input_size": args.input_size},
                "architecture": model.architecture(),
                "config": {
                    "base_checkpoint": str(args.base_checkpoint),
                    "train_manifest": str(args.manifest),
                    "epochs": args.epochs,
                    "patience": args.patience,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                    "selection": "val candidate-crop macro F1",
                },
            }, best_path)
        else:
            stale += 1
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "epoch_time_sec": time.time() - t0,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(history_path, index=False)
        LOGGER.info(
            "Epoch %d/%d | train loss %.4f acc %.4f f1 %.4f | val loss %.4f acc %.4f f1 %.4f | %.1fs%s",
            epoch, args.epochs, train_loss, train_acc, train_f1,
            val_loss, val_acc, val_f1, record["epoch_time_sec"], " *best*" if improved else "",
        )
        if args.patience > 0 and stale >= args.patience:
            LOGGER.info("Early stop at epoch %d (no improvement for %d epochs).", epoch, stale)
            break

    summary = {
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": base_hash,
        "output_checkpoint": str(best_path),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_accuracy": float(pd.DataFrame(history).loc[pd.DataFrame(history)["epoch"] == best_epoch, "val_accuracy"].iloc[0]),
        "epochs_run": len(history),
        "duration_sec": time.time() - started,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "config": vars(args),
    }
    (output_dir / "finetune_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    LOGGER.info("Saved best checkpoint: %s (epoch=%d, val macro-F1=%.4f)", best_path, best_epoch, best_f1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
