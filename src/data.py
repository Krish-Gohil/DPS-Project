"""Data loading, duplicate/leakage auditing, and preprocessing for Brain Tumor MRI."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    KAGGLE_DATASET_SLUG,
    NUM_WORKERS,
    RANDOM_SEED,
    REPORTS_DIR,
    VAL_SPLIT_RATIO,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
Sample = Tuple[Path, int]


def resolve_dataset_dir(dataset_dir: Optional[str | Path] = None) -> Path:
    """Resolve local dataset directory or download from Kaggle via kagglehub."""
    if dataset_dir is not None:
        path = Path(dataset_dir)
        if not (path / "Training").is_dir() or not (path / "Testing").is_dir():
            raise FileNotFoundError(
                f"Expected 'Training' and 'Testing' directories inside {path}"
            )
        return path

    import kagglehub

    downloaded = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    if (downloaded / "Training").is_dir() and (downloaded / "Testing").is_dir():
        return downloaded

    for sub in downloaded.iterdir():
        if sub.is_dir() and (sub / "Training").is_dir() and (sub / "Testing").is_dir():
            return sub

    raise FileNotFoundError(
        f"Downloaded dataset at {downloaded} does not contain Training/ and Testing/."
    )


def compute_md5(image_path: Path) -> str:
    """Compute MD5 hash of raw file bytes for exact duplicate detection."""
    hasher = hashlib.md5()
    with image_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image_path: Path, hash_size: int = 8) -> str:
    """Compute perceptual difference hash (dHash) to catch near-duplicate MRI slices."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.LANCZOS
        )
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if bit else "0" for bit in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _scan_split(split_dir: Path) -> List[Sample]:
    """Scan class folders inside a Training/ or Testing/ directory."""
    samples: List[Sample] = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((img_path, class_idx))
    return samples


def audit_and_deduplicate(
    dataset_dir: Path,
    save_report: bool = True,
    report_path: Optional[Path] = None,
) -> Tuple[List[Sample], List[Sample], Dict]:
    """Remove within-split duplicates and cross-split leakage between Training and Testing."""
    raw_train = _scan_split(dataset_dir / "Training")
    raw_test = _scan_split(dataset_dir / "Testing")

    train_md5_seen: set[str] = set()
    train_dhash_seen: set[str] = set()
    clean_train: List[Sample] = []
    train_exact_dups = 0
    train_near_dups = 0

    for path, label in raw_train:
        md5 = compute_md5(path)
        dhash = compute_dhash(path)
        if md5 in train_md5_seen:
            train_exact_dups += 1
            continue
        if dhash in train_dhash_seen:
            train_near_dups += 1
            continue
        train_md5_seen.add(md5)
        train_dhash_seen.add(dhash)
        clean_train.append((path, label))

    test_md5_seen: set[str] = set()
    test_dhash_seen: set[str] = set()
    clean_test: List[Sample] = []
    cross_split_exact_leaks = 0
    cross_split_near_leaks = 0
    test_within_dups = 0

    for path, label in raw_test:
        md5 = compute_md5(path)
        dhash = compute_dhash(path)
        if md5 in train_md5_seen:
            cross_split_exact_leaks += 1
            continue
        if dhash in train_dhash_seen:
            cross_split_near_leaks += 1
            continue
        if md5 in test_md5_seen or dhash in test_dhash_seen:
            test_within_dups += 1
            continue
        test_md5_seen.add(md5)
        test_dhash_seen.add(dhash)
        clean_test.append((path, label))

    def _class_counts(samples: Sequence[Sample]) -> Dict[str, int]:
        counts = Counter(label for _, label in samples)
        return {CLASS_NAMES[i]: int(counts.get(i, 0)) for i in range(len(CLASS_NAMES))}

    report = {
        "dataset_dir": str(dataset_dir),
        "raw_counts": {
            "train": len(raw_train),
            "test": len(raw_test),
        },
        "removed": {
            "train_exact_duplicates": train_exact_dups,
            "train_near_duplicates": train_near_dups,
            "test_cross_split_exact_leaks": cross_split_exact_leaks,
            "test_cross_split_near_leaks": cross_split_near_leaks,
            "test_within_duplicates": test_within_dups,
        },
        "clean_counts": {
            "train": len(clean_train),
            "test": len(clean_test),
        },
        "clean_class_distribution": {
            "train": _class_counts(clean_train),
            "test": _class_counts(clean_test),
        },
    }

    if save_report:
        out_path = report_path or (REPORTS_DIR / "leakage_audit.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean_train, clean_test, report


def get_transforms(
    image_size: int = IMAGE_SIZE,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build training (with augmentation) and evaluation image transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class MRIDataset(Dataset):
    """PyTorch Dataset for 2D Brain Tumor MRI slices."""

    def __init__(
        self,
        samples: Sequence[Sample],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label, str(path)


def create_dataloaders(
    dataset_dir: Optional[str | Path] = None,
    batch_size: int = BATCH_SIZE,
    val_ratio: float = VAL_SPLIT_RATIO,
    seed: int = RANDOM_SEED,
    num_workers: int = NUM_WORKERS,
    image_size: int = IMAGE_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """Create leakage-free stratified train, validation, and test DataLoaders."""
    resolved_dir = resolve_dataset_dir(dataset_dir)
    clean_train, clean_test, audit_report = audit_and_deduplicate(resolved_dir)

    train_labels = [label for _, label in clean_train]
    train_samples, val_samples = train_test_split(
        clean_train,
        test_size=val_ratio,
        stratify=train_labels,
        random_state=seed,
    )

    train_transform, eval_transform = get_transforms(image_size=image_size)

    train_ds = MRIDataset(train_samples, transform=train_transform)
    val_ds = MRIDataset(val_samples, transform=eval_transform)
    test_ds = MRIDataset(clean_test, transform=eval_transform)

    pin_memory = False
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, audit_report
