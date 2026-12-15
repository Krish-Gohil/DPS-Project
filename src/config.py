"""Central configuration for the Brain Tumor MRI Classification project."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

# Ensure artifact directories exist when imported for training/evaluation
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Kaggle dataset identifier
KAGGLE_DATASET_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"

# Class configuration (matches folder names in masoudnickparvar/brain-tumor-mri-dataset)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}
TUMOR_CLASSES = ["glioma", "meningioma", "pituitary"]
NUM_CLASSES = len(CLASS_NAMES)

# Image preprocessing constants
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Training hyperparameters
RANDOM_SEED = 42
VAL_SPLIT_RATIO = 0.15
BATCH_SIZE = 32
NUM_WORKERS = min(4, os.cpu_count() or 0)
DEFAULT_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5
WEIGHT_DECAY = 1e-4

# Model-specific defaults
MODEL_CONFIGS = {
    "scratch_cnn": {
        "display_name": "Scratch CNN (Baseline)",
        "lr": 1e-3,
        "epochs": 25,
        "checkpoint_path": MODELS_DIR / "scratch_cnn_best.pt",
        "history_path": REPORTS_DIR / "scratch_cnn_history.json",
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0 (Transfer Learning)",
        "lr": 1e-3,
        "finetune_lr": 1e-4,
        "warmup_epochs": 5,
        "epochs": 20,
        "checkpoint_path": MODELS_DIR / "efficientnet_b0_best.pt",
        "history_path": REPORTS_DIR / "efficientnet_b0_history.json",
    },
}

DISCLAIMER_TEXT = (
    "EDUCATIONAL PROTOTYPE ONLY: This tool is an academic demonstration trained on "
    "publicly available 2D MRI slices. It is NOT a medical device or diagnostic tool "
    "and must NOT be used for clinical decision-making."
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, else MPS (Apple Silicon), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
