"""Evaluation suite: metrics, confusion matrices, model comparison, and error analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    MODEL_CONFIGS,
    NUM_CLASSES,
    REPORTS_DIR,
    TUMOR_CLASSES,
    get_device,
)
from src.data import create_dataloaders
from src.models import build_model

matplotlib.use("Agg")


def load_checkpoint(
    model_name: str,
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    """Load a trained model checkpoint onto the target device."""
    device = device or get_device()
    ckpt_path = checkpoint_path or MODEL_CONFIGS[model_name]["checkpoint_path"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Run training first."
        )

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        model_name, num_classes=NUM_CLASSES, pretrained=False, freeze_backbone=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def _plot_confusion_matrix(
    cm: np.ndarray,
    display_labels: List[str],
    title: str,
    save_path: Path,
) -> None:
    """Save a formatted confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(display_labels)),
        yticks=np.arange(len(display_labels)),
        xticklabels=display_labels,
        yticklabels=display_labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _export_misclassified_grid(
    misclassified: List[Dict],
    title: str,
    save_path: Path,
    max_items: int = 12,
) -> None:
    """Export a visual grid of misclassified MRI slices for qualitative error analysis."""
    if not misclassified:
        return

    # Sort by highest confidence errors first (most informative failure cases)
    items = sorted(misclassified, key=lambda x: x["confidence"], reverse=True)[:max_items]
    cols = min(4, len(items))
    rows = int(np.ceil(len(items) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, item in zip(axes_flat, items):
        with Image.open(item["path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"True: {CLASS_DISPLAY_NAMES[item['true_class']]}\n"
            f"Pred: {CLASS_DISPLAY_NAMES[item['pred_class']]} ({item['confidence']:.1%})",
            fontsize=10,
        )
        ax.axis("off")

    for ax in axes_flat[len(items) :]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, y=0.99)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model_name: str,
    test_loader: DataLoader,
    checkpoint_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    """Evaluate a saved checkpoint on the test set and export plots/reports."""
    device = device or get_device()
    model = load_checkpoint(model_name, checkpoint_path=checkpoint_path, device=device)

    y_true: List[int] = []
    y_pred: List[int] = []
    misclassified: List[Dict] = []

    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            for true_idx, pred_idx, prob_vec, img_path in zip(
                labels.tolist(), preds.tolist(), probs, paths
            ):
                y_true.append(true_idx)
                y_pred.append(pred_idx)
                if true_idx != pred_idx:
                    misclassified.append(
                        {
                            "path": img_path,
                            "true_class": CLASS_NAMES[true_idx],
                            "pred_class": CLASS_NAMES[pred_idx],
                            "confidence": float(prob_vec[pred_idx]),
                            "true_class_prob": float(prob_vec[true_idx]),
                        }
                    )

    display_labels = [CLASS_DISPLAY_NAMES[c] for c in CLASS_NAMES]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    tumor_recalls = {c: float(report_dict[c]["recall"]) for c in TUMOR_CLASSES}
    mean_tumor_recall = float(np.mean(list(tumor_recalls.values())))

    cm_path = REPORTS_DIR / f"{model_name}_confusion_matrix.png"
    _plot_confusion_matrix(
        cm,
        display_labels=display_labels,
        title=f"{MODEL_CONFIGS[model_name]['display_name']} — Confusion Matrix",
        save_path=cm_path,
    )

    err_grid_path = REPORTS_DIR / f"{model_name}_misclassified.png"
    _export_misclassified_grid(
        misclassified,
        title=f"{MODEL_CONFIGS[model_name]['display_name']} — Top Misclassified Scans",
        save_path=err_grid_path,
    )

    result = {
        "model_name": model_name,
        "display_name": MODEL_CONFIGS[model_name]["display_name"],
        "test_samples": len(y_true),
        "misclassified_count": len(misclassified),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "mean_tumor_recall": mean_tumor_recall,
        "per_class_metrics": {
            c: {
                "precision": float(report_dict[c]["precision"]),
                "recall": float(report_dict[c]["recall"]),
                "f1_score": float(report_dict[c]["f1-score"]),
                "support": int(report_dict[c]["support"]),
            }
            for c in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": str(cm_path),
        "misclassified_grid_plot": str(err_grid_path),
        "sample_misclassifications": misclassified[:25],
    }
    return result


def compare_models(
    model_names: List[str],
    test_loader: DataLoader,
) -> Tuple[List[Dict], pd.DataFrame]:
    """Evaluate multiple models and save a side-by-side comparison report."""
    results = [evaluate_model(name, test_loader) for name in model_names]

    rows = []
    for res in results:
        row = {
            "model": res["display_name"],
            "accuracy": round(res["accuracy"], 4),
            "macro_precision": round(res["macro_precision"], 4),
            "macro_recall": round(res["macro_recall"], 4),
            "mean_tumor_recall": round(res["mean_tumor_recall"], 4),
            "macro_f1": round(res["macro_f1"], 4),
            "misclassified": res["misclassified_count"],
        }
        for c in TUMOR_CLASSES:
            row[f"{c}_recall"] = round(res["per_class_metrics"][c]["recall"], 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (REPORTS_DIR / "model_comparison.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results, df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Brain Tumor MRI models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["scratch_cnn", "efficientnet_b0"],
        choices=["scratch_cnn", "efficientnet_b0"],
        help="Models to evaluate.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="Path to local dataset directory containing Training/ and Testing/.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    _, _, test_loader, _ = create_dataloaders(
        dataset_dir=args.dataset_dir, batch_size=args.batch_size
    )
    _, df = compare_models(args.models, test_loader)
    print("\n=== Side-by-Side Model Comparison ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
