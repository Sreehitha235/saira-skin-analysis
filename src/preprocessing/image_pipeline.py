"""
SAIRA — Image Pipeline Module
==============================
Handles image loading, normalization, train/val/test splitting, PyTorch Dataset
creation, and class weight computation for the SAIRA skin analysis model.

Part of the SAIRA preprocessing pipeline (Phase 2).
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── Constants ───────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

# ─── Concern-to-head mapping ────────────────────────────────
# Maps dataset folder names to the 4 regression heads
FOLDER_TO_CONCERN = {
    "Acne": "acne",
    "inflammatory acne": "acne",
    "non inflammatory acne black heads": "acne",
    "non inflammatory acne white heads": "acne",
    "pigmentation": "pigmentation",
    "dark spots": "pigmentation",
    "Redness": "redness",
    "wrinkles": "wrinkles",
}

# All regression head names (used as multi-label targets)
REGRESSION_HEADS = ["acne", "pigmentation", "redness", "wrinkles"]

# Skin type inference from concern (heuristic for self-report fallback)
CONCERN_TO_SKIN_TYPE_HINT = {
    "acne": "Oily",
    "pigmentation": "Normal",
    "redness": "Sensitive",
    "wrinkles": "Normal",
    "dark_spots": "Normal",
}

SKIN_TYPES = ["Normal", "Dry", "Oily", "Combination", "Sensitive"]


def build_labels_dataframe(
    image_dir: str | Path,
    output_csv: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Scan the image dataset directory and build a multi-label DataFrame.

    Each image gets a binary label for each of the 4 regression heads
    (acne, pigmentation, redness, wrinkles) based on which folder it belongs to.

    Args:
        image_dir: Root directory containing class-named subdirectories of images.
        output_csv: Optional path to save the labels CSV.

    Returns:
        DataFrame with columns: filepath, primary_concern, acne, pigmentation,
        redness, wrinkles, skin_type_hint.
    """
    image_dir = Path(image_dir)
    records: list[dict] = []

    for folder in sorted(image_dir.iterdir()):
        if not folder.is_dir():
            continue

        folder_name = folder.name
        concern = FOLDER_TO_CONCERN.get(folder_name)

        if concern is None:
            logger.warning("Unknown folder '%s', skipping", folder_name)
            continue

        # Collect all image files in this folder
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for img_path in folder.glob(ext):
                # Build multi-label target
                labels = {head: 0.0 for head in REGRESSION_HEADS}
                labels[concern] = 1.0  # Primary concern gets severity 1.0

                # Assign a heuristic skin type
                skin_type_hint = CONCERN_TO_SKIN_TYPE_HINT.get(concern, "Normal")

                records.append({
                    "filepath": str(img_path),
                    "folder": folder_name,
                    "primary_concern": concern,
                    **labels,
                    "skin_type_hint": skin_type_hint,
                    "skin_type_idx": SKIN_TYPES.index(skin_type_hint),
                })

    df = pd.DataFrame(records)
    logger.info("Built labels DataFrame: %d images, %d columns", len(df), len(df.columns))

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Labels CSV saved to: %s", output_csv)

    return df


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    stratify_col: str = "primary_concern",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the labels DataFrame into train/val/test with stratification.

    Args:
        df: Labels DataFrame from build_labels_dataframe().
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        random_seed: Random seed for reproducibility.
        stratify_col: Column to stratify on.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"

    # First split: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    train_df, val_test_df = train_test_split(
        df,
        test_size=val_test_ratio,
        random_state=random_seed,
        stratify=df[stratify_col],
    )

    # Second split: val vs test
    test_fraction_of_remainder = test_ratio / val_test_ratio
    val_df, test_df = train_test_split(
        val_test_df,
        test_size=test_fraction_of_remainder,
        random_state=random_seed,
        stratify=val_test_df[stratify_col],
    )

    logger.info(
        "Split: train=%d (%.1f%%), val=%d (%.1f%%), test=%d (%.1f%%)",
        len(train_df), len(train_df) / len(df) * 100,
        len(val_df), len(val_df) / len(df) * 100,
        len(test_df), len(test_df) / len(df) * 100,
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def compute_class_weights(
    df: pd.DataFrame,
    heads: list[str] = REGRESSION_HEADS,
) -> dict[str, torch.Tensor]:
    """Compute class weights for handling imbalance in each head.

    For regression heads (binary), uses inverse frequency weighting.
    For skin_type, uses inverse class frequency.

    Args:
        df: Labels DataFrame.
        heads: List of regression head column names.

    Returns:
        Dictionary mapping head name -> weight tensor.
    """
    weights: dict[str, torch.Tensor] = {}

    # Regression heads: compute pos_weight for BCEWithLogitsLoss
    for head in heads:
        n_pos = (df[head] > 0.5).sum()
        n_neg = (df[head] <= 0.5).sum()
        if n_pos > 0:
            pos_weight = n_neg / n_pos
        else:
            pos_weight = 1.0
        weights[head] = torch.tensor([pos_weight], dtype=torch.float32)
        logger.info("Weight for '%s': pos=%d, neg=%d, pos_weight=%.3f",
                     head, n_pos, n_neg, pos_weight)

    # Skin type head: inverse frequency
    if "skin_type_idx" in df.columns:
        type_counts = df["skin_type_idx"].value_counts().sort_index()
        total = len(df)
        n_classes = len(SKIN_TYPES)
        skin_weights = []
        for i in range(n_classes):
            count = type_counts.get(i, 1)
            skin_weights.append(total / (n_classes * count))
        weights["skin_type"] = torch.tensor(skin_weights, dtype=torch.float32)
        logger.info("Skin type weights: %s", weights["skin_type"].tolist())

    return weights


class SkinDataset(Dataset):
    """PyTorch Dataset for SAIRA skin analysis.

    Returns image tensors and multi-label target dictionaries.

    Args:
        dataframe: Labels DataFrame with filepath and label columns.
        transform: Optional torchvision transform to apply to images.
        heads: List of regression head names.
        image_size: Target image size (square).
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        heads: list[str] = REGRESSION_HEADS,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.heads = heads
        self.image_size = image_size

        # Default transform: resize + ImageNet normalize
        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Get a single sample.

        Returns:
            Tuple of (image_tensor, targets_dict) where targets_dict has keys:
            - "acne", "pigmentation", "redness", "wrinkles": float tensors (0 or 1)
            - "skin_type": long tensor (class index 0-4)
        """
        row = self.df.iloc[idx]

        # Load image
        img_path = row["filepath"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.warning("Failed to load image %s: %s", img_path, e)
            # Return a blank image as fallback
            image = Image.new("RGB", (self.image_size, self.image_size), (128, 128, 128))

        # Apply transforms
        image_tensor = self.transform(image)

        # Build target dictionary
        targets: dict[str, torch.Tensor] = {}
        for head in self.heads:
            targets[head] = torch.tensor(float(row[head]), dtype=torch.float32)

        # Skin type target
        targets["skin_type"] = torch.tensor(int(row["skin_type_idx"]), dtype=torch.long)

        return image_tensor, targets

    def get_filepath(self, idx: int) -> str:
        """Get the filepath for a given index (useful for visualization)."""
        return self.df.iloc[idx]["filepath"]


def get_default_transforms(
    split: str = "train", image_size: int = IMAGE_SIZE
) -> transforms.Compose:
    """Get default torchvision transforms for a given split.

    Note: For advanced augmentation, use the augmentation.py module instead.
    This provides basic transforms only.

    Args:
        split: One of "train", "val", "test".
        image_size: Target image size.

    Returns:
        Composed transform pipeline.
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    image_size: int = IMAGE_SIZE,
    use_augmentation_module: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train/val/test sets.

    Args:
        train_df: Training labels DataFrame.
        val_df: Validation labels DataFrame.
        test_df: Test labels DataFrame.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory for GPU transfer.
        image_size: Target image size.
        use_augmentation_module: If True, uses albumentations from augmentation.py.
            If False, uses basic torchvision transforms.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    if use_augmentation_module:
        # Import augmentation module for albumentations-based transforms
        from src.preprocessing.augmentation import (
            get_albumentations_transform,
            AlbumentationsWrapper,
        )
        train_transform = AlbumentationsWrapper(get_albumentations_transform("train", image_size))
        val_transform = AlbumentationsWrapper(get_albumentations_transform("val", image_size))
        test_transform = AlbumentationsWrapper(get_albumentations_transform("test", image_size))
    else:
        train_transform = get_default_transforms("train", image_size)
        val_transform = get_default_transforms("val", image_size)
        test_transform = get_default_transforms("test", image_size)

    train_dataset = SkinDataset(train_df, transform=train_transform, image_size=image_size)
    val_dataset = SkinDataset(val_df, transform=val_transform, image_size=image_size)
    test_dataset = SkinDataset(test_df, transform=test_transform, image_size=image_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    logger.info(
        "DataLoaders created — train: %d batches, val: %d batches, test: %d batches",
        len(train_loader), len(val_loader), len(test_loader),
    )

    return train_loader, val_loader, test_loader


# ─── CLI entry point ───
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SAIRA Image Pipeline — Build Labels & Split")
    parser.add_argument("--image-dir", type=str, default="../dataset",
                        help="Path to image dataset root")
    parser.add_argument("--output-csv", type=str, default="data/processed/labels.csv",
                        help="Output path for labels CSV")
    args = parser.parse_args()

    # Build labels
    df = build_labels_dataframe(args.image_dir, args.output_csv)
    print(f"\nDataset: {len(df)} images")
    print(f"\nConcern distribution:")
    print(df["primary_concern"].value_counts().to_string())

    # Split
    train_df, val_df, test_df = split_dataset(df)
    print(f"\nTrain: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Class weights
    weights = compute_class_weights(train_df)
    print(f"\nClass weights: { {k: v.tolist() for k, v in weights.items()} }")
