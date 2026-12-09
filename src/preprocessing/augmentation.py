"""
SAIRA — Data Augmentation Module
=================================
Albumentations-based augmentation pipelines for training, validation, and test
sets. Includes a visualization helper for the EDA/training notebooks.

Part of the SAIRA preprocessing pipeline (Phase 2).
"""

import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

logger = logging.getLogger(__name__)

# ─── Constants ───────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def get_albumentations_transform(
    split: str = "train",
    image_size: int = IMAGE_SIZE,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    gauss_noise_var_limit: tuple[float, float] = (10.0, 50.0),
    hue_shift_limit: int = 15,
    sat_shift_limit: int = 25,
    val_shift_limit: int = 15,
    grid_distortion_steps: int = 5,
    grid_distortion_limit: float = 0.3,
) -> A.Compose:
    """Create an albumentations augmentation pipeline for the given split.

    Training augmentations:
        - RandomHorizontalFlip (p=0.5)
        - RandomBrightnessContrast (p=0.4)
        - GaussNoise (p=0.3)
        - HueSaturationValue (p=0.3)
        - GridDistortion (p=0.2)
        - Resize + Normalize + ToTensor

    Validation/Test augmentations:
        - Resize + Normalize + ToTensor only

    Args:
        split: One of "train", "val", "test".
        image_size: Target image size (square).
        brightness_limit: Max brightness adjustment.
        contrast_limit: Max contrast adjustment.
        gauss_noise_var_limit: Variance range for Gaussian noise.
        hue_shift_limit: Max hue shift.
        sat_shift_limit: Max saturation shift.
        val_shift_limit: Max value shift.
        grid_distortion_steps: Number of grid distortion steps.
        grid_distortion_limit: Max distortion limit.

    Returns:
        Albumentations Compose pipeline.
    """
    if split == "train":
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=0.4,
            ),
            A.GaussNoise(
                var_limit=gauss_noise_var_limit,
                p=0.3,
            ),
            A.HueSaturationValue(
                hue_shift_limit=hue_shift_limit,
                sat_shift_limit=sat_shift_limit,
                val_shift_limit=val_shift_limit,
                p=0.3,
            ),
            A.GridDistortion(
                num_steps=grid_distortion_steps,
                distort_limit=grid_distortion_limit,
                p=0.2,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        # Validation and test: only resize + normalize
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])

    logger.info("Augmentation pipeline created for split='%s'", split)
    return transform


class AlbumentationsWrapper:
    """Wrapper to make albumentations transforms compatible with torchvision-style
    Dataset __getitem__ that passes PIL Images.

    Usage:
        transform = AlbumentationsWrapper(get_albumentations_transform("train"))
        tensor = transform(pil_image)

    Args:
        transform: An albumentations.Compose pipeline.
    """

    def __init__(self, transform: A.Compose) -> None:
        self.transform = transform

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Apply albumentations transform to a PIL Image.

        Args:
            image: Input PIL Image (RGB).

        Returns:
            Transformed image as a torch.Tensor (C, H, W).
        """
        # Convert PIL to numpy array (RGB, HWC)
        image_np = np.array(image)

        # Apply albumentations pipeline
        augmented = self.transform(image=image_np)
        return augmented["image"]


def visualize_augmentations(
    image_path: str,
    transform: Optional[A.Compose] = None,
    n_augmentations: int = 8,
    figsize: tuple[int, int] = (16, 8),
) -> None:
    """Visualize multiple augmented versions of a single image.

    Useful for notebooks to verify augmentation quality.

    Args:
        image_path: Path to the source image.
        transform: Albumentations transform to apply. If None, uses default train.
        n_augmentations: Number of augmented versions to show.
        figsize: Figure size for matplotlib.
    """
    import matplotlib.pyplot as plt

    if transform is None:
        # Create a visualization-friendly transform (no normalize/tensor for display)
        transform = A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.4),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
        ])

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Generate augmentations
    n_cols = 4
    n_rows = (n_augmentations + 1 + n_cols - 1) // n_cols  # +1 for original
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    # Show original
    axes[0].imshow(cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)))
    axes[0].set_title("Original", fontweight="bold", color="#7C3AED")
    axes[0].axis("off")

    # Show augmented versions
    for i in range(1, n_augmentations + 1):
        augmented = transform(image=image)["image"]
        if i < len(axes):
            axes[i].imshow(augmented)
            axes[i].set_title(f"Aug #{i}", fontsize=10)
            axes[i].axis("off")

    # Hide empty subplots
    for j in range(n_augmentations + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("SAIRA — Augmentation Visualization", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def visualize_comparison(
    image_path: str,
    figsize: tuple[int, int] = (18, 4),
) -> None:
    """Show side-by-side comparison of train vs val augmentation pipelines.

    Args:
        image_path: Path to the source image.
        figsize: Figure size.
    """
    import matplotlib.pyplot as plt

    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Visual-only transforms (no normalize for display)
    train_viz = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.4),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.5),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.4),
    ])

    val_viz = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    ])

    fig, axes = plt.subplots(1, 5, figsize=figsize)

    # Original
    axes[0].imshow(cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)))
    axes[0].set_title("Original", fontweight="bold")
    axes[0].axis("off")

    # Train augmentations
    for i in range(1, 4):
        aug = train_viz(image=image)["image"]
        axes[i].imshow(aug)
        axes[i].set_title(f"Train Aug #{i}", color="#EF4444")
        axes[i].axis("off")

    # Val (just resize)
    val_img = val_viz(image=image)["image"]
    axes[4].imshow(val_img)
    axes[4].set_title("Val/Test", color="#2563EB")
    axes[4].axis("off")

    fig.suptitle("Train vs Validation Augmentation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ─── CLI entry point ───
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SAIRA Augmentation — Visualize")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--n", type=int, default=8, help="Number of augmentations")
    args = parser.parse_args()

    print("Visualizing augmentations...")
    visualize_augmentations(args.image, n_augmentations=args.n)
