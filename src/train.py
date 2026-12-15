"""Training pipeline for ScratchCNN and EfficientNet-B0 with recall-focused checkpointing."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EARLY_STOPPING_PATIENCE,
    MODEL_CONFIGS,
    NUM_CLASSES,
    RANDOM_SEED,
    TUMOR_CLASSES,
    WEIGHT_DECAY,
    get_device,
    set_seed,
)
from src.data import create_dataloaders
from src.models import build_model, unfreeze_efficientnet_top_blocks


def _compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute accuracy, macro precision/recall/F1, and mean tumor-class recall."""
    per_class_recall = recall_score(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0
    )
    tumor_indices = [CLASS_NAMES.index(c) for c in TUMOR_CLASSES]
    tumor_recall = float(np.mean([per_class_recall[i] for i in tumor_indices]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "tumor_recall": tumor_recall,
    }


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, Dict[str, float]]:
    """Run one training or validation epoch."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels, _ in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = running_loss / max(total_samples, 1)
    metrics = _compute_metrics(y_true, y_pred)
    return avg_loss, metrics


def train_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    patience: int = EARLY_STOPPING_PATIENCE,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
    history_path: Optional[Path] = None,
) -> Dict:
    """Train a model and save the best checkpoint based on validation macro recall."""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model_name: {model_name}")

    cfg = MODEL_CONFIGS[model_name]
    total_epochs = epochs or cfg["epochs"]
    learning_rate = lr or cfg["lr"]
    ckpt_path = checkpoint_path or cfg["checkpoint_path"]
    hist_path = history_path or cfg["history_path"]
    device = device or get_device()

    set_seed(RANDOM_SEED)
    freeze_backbone = model_name == "efficientnet_b0"
    model = build_model(
        model_name, num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=freeze_backbone
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs)

    warmup_epochs = cfg.get("warmup_epochs", 0) if model_name == "efficientnet_b0" else 0
    best_score = (-1.0, -1.0)  # (macro_recall, macro_f1)
    epochs_without_improvement = 0
    history: List[Dict] = []

    print(f"\n=== Training {cfg['display_name']} on {device} ({total_epochs} epochs) ===")
    start_time = time.time()

    for epoch in range(1, total_epochs + 1):
        # Stage 2 fine-tuning for EfficientNet-B0 after head warmup
        if model_name == "efficientnet_b0" and warmup_epochs > 0 and epoch == warmup_epochs + 1:
            print(f"Epoch {epoch}: Unfreezing top EfficientNet-B0 blocks for fine-tuning...")
            unfreeze_efficientnet_top_blocks(model, num_blocks=3)
            optimizer = AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=cfg["finetune_lr"],
                weight_decay=WEIGHT_DECAY,
            )
            remaining = max(total_epochs - warmup_epochs, 1)
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining)

        train_loss, train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_metrics = _run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_recall={val_metrics['macro_recall']:.4f} "
            f"val_tumor_recall={val_metrics['tumor_recall']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        current_score = (val_metrics["macro_recall"], val_metrics["macro_f1"])
        if current_score > best_score:
            best_score = current_score
            epochs_without_improvement = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no macro recall improvement for {patience} epochs)."
                )
                break

    elapsed = time.time() - start_time
    summary = {
        "model_name": model_name,
        "display_name": cfg["display_name"],
        "best_val_macro_recall": best_score[0],
        "best_val_macro_f1": best_score[1],
        "elapsed_seconds": round(elapsed, 2),
        "checkpoint_path": str(ckpt_path),
        "history": history,
    }
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint to {ckpt_path} ({elapsed:.1f}s)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Brain Tumor MRI classifiers.")
    parser.add_argument(
        "--model",
        type=str,
        choices=["scratch_cnn", "efficientnet_b0", "all"],
        default="all",
        help="Which model to train.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Path to local dataset directory containing Training/ and Testing/.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size.")
    args = parser.parse_args()

    train_loader, val_loader, _, audit_report = create_dataloaders(
        dataset_dir=args.dataset_dir, batch_size=args.batch_size
    )
    print("Leakage audit summary:", json.dumps(audit_report["removed"], indent=2))

    models_to_train = (
        ["scratch_cnn", "efficientnet_b0"] if args.model == "all" else [args.model]
    )
    for model_name in models_to_train:
        train_model(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
        )


if __name__ == "__main__":
    main()
