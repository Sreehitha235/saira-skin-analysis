"""
SAIRA — Model Evaluator Module
==============================
Evaluates the trained SAIRANet model. Computes metrics (MAE/RMSE for regression,
Accuracy/F1 for classification), generates evaluation reports, and creates 
Grad-CAM heatmaps for explainability.

Part of the SAIRA deep learning model (Phase 3).
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm import tqdm

logger = logging.getLogger(__name__)

class MultiTaskTarget:
    """Custom target for pytorch-grad-cam to handle multi-task outputs."""
    def __init__(self, head_name: str, class_idx: int = 0):
        self.head_name = head_name
        self.class_idx = class_idx

    def __call__(self, model_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        output = model_outputs[self.head_name]
        if output.dim() > 1 and output.size(-1) > 1:
            return output[:, self.class_idx]
        return output

class Evaluator:
    """Evaluates SAIRANet and generates visual explanations."""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        config: Dict[str, Any],
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.test_loader = test_loader
        self.config = config
        
        eval_cfg = config["evaluation"]
        self.report_path = Path(eval_cfg.get("report_path", "checkpoints/evaluation_report.json"))
        self.grad_cam_dir = Path(eval_cfg.get("grad_cam_output_dir", "checkpoints/grad_cam"))
        self.grad_cam_dir.mkdir(parents=True, exist_ok=True)
        
        # Skin types for classification
        self.skin_types = config["classes"]["skin_types"]
        self.regression_heads = config["classes"]["regression_heads"]

    @torch.no_grad()
    def evaluate(self) -> Dict[str, Any]:
        """Run evaluation on the test set and compute metrics."""
        logger.info("Starting evaluation on test set...")
        
        all_targets = {head: [] for head in self.regression_heads + ["skin_type"]}
        all_preds = {head: [] for head in self.regression_heads + ["skin_type"]}
        
        for images, targets in tqdm(self.test_loader, desc="Evaluating"):
            images = images.to(self.device)
            outputs = self.model(images)
            
            # Process regression heads (apply sigmoid to get 0-1 range)
            for head in self.regression_heads:
                if head in targets:
                    preds = torch.sigmoid(outputs[head]).cpu().numpy()
                    all_preds[head].extend(preds)
                    all_targets[head].extend(targets[head].cpu().numpy())
            
            # Process classification head
            if "skin_type" in targets:
                preds = torch.argmax(torch.softmax(outputs["skin_type"], dim=-1), dim=-1).cpu().numpy()
                all_preds["skin_type"].extend(preds)
                all_targets["skin_type"].extend(targets["skin_type"].cpu().numpy())
                
        metrics = {}
        
        # Regression metrics
        for head in self.regression_heads:
            if len(all_targets[head]) > 0:
                y_true = np.array(all_targets[head])
                y_pred = np.array(all_preds[head])
                metrics[head] = {
                    "mae": float(mean_absolute_error(y_true, y_pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred)))
                }
                
        # Classification metrics
        if len(all_targets["skin_type"]) > 0:
            y_true = np.array(all_targets["skin_type"])
            y_pred = np.array(all_preds["skin_type"])
            metrics["skin_type"] = {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
                "f1_weighted": float(f1_score(y_true, y_pred, average="weighted"))
            }
            
            # Save confusion matrix plot
            cm = confusion_matrix(y_true, y_pred)
            self._plot_confusion_matrix(cm, self.skin_types, self.grad_cam_dir / "confusion_matrix.png")
            metrics["skin_type"]["confusion_matrix"] = cm.tolist()
            
        self.metrics = metrics
        return metrics
        
    def generate_report(self) -> None:
        """Save the evaluation report to JSON."""
        if not hasattr(self, 'metrics'):
            self.evaluate()
            
        report = {
            "metrics": self.metrics,
            "config": self.config
        }
        
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.report_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        logger.info(f"Evaluation report saved to {self.report_path}")
        
    def generate_gradcam(self, image_tensor: torch.Tensor, original_image: np.ndarray, save_name: str) -> None:
        """Generate Grad-CAM heatmaps for an image across different tasks.
        
        Args:
            image_tensor: Preprocessed image tensor (1, C, H, W)
            original_image: Original RGB image array (H, W, 3) normalized to [0, 1]
            save_name: Base filename for saving the plots
        """
        # Target the last convolutional layer of the backbone
        # For timm's EfficientNet, this is usually conv_head
        target_layers = [self.model.backbone.conv_head]
        
        # Create GradCAM object
        cam = GradCAM(model=self.model, target_layers=target_layers)
        
        # Prepare figure
        n_tasks = len(self.regression_heads)
        fig, axes = plt.subplots(1, n_tasks + 1, figsize=(4 * (n_tasks + 1), 4))
        
        axes[0].imshow(original_image)
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        for i, head in enumerate(self.regression_heads):
            # Target the specific regression head
            targets = [MultiTaskTarget(head)]
            
            # Generate heatmap
            grayscale_cam = cam(input_tensor=image_tensor.to(self.device), targets=targets)
            grayscale_cam = grayscale_cam[0, :]
            
            # Overlay on original image
            visualization = show_cam_on_image(original_image, grayscale_cam, use_rgb=True)
            
            axes[i+1].imshow(visualization)
            
            # Get prediction value to show in title
            with torch.no_grad():
                pred = torch.sigmoid(self.model(image_tensor.to(self.device))[head]).item()
                
            axes[i+1].set_title(f"{head.capitalize()}\nPred: {pred:.2f}")
            axes[i+1].axis('off')
            
        plt.tight_layout()
        save_path = self.grad_cam_dir / f"{save_name}_gradcam.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Saved Grad-CAM to {save_path}")

    def _plot_confusion_matrix(self, cm: np.ndarray, classes: List[str], save_path: Path) -> None:
        """Plot and save confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
        plt.title('Skin Type Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Saved confusion matrix to {save_path}")

def plot_training_curves(history_path: str | Path, save_path: str | Path) -> None:
    """Plot training and validation loss curves from history JSON."""
    history_path = Path(history_path)
    if not history_path.exists():
        logger.warning(f"History file not found: {history_path}")
        return
        
    with open(history_path, 'r') as f:
        history = json.load(f)
        
    epochs = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss"], 'b-', label='Training Loss')
    plt.plot(epochs, history["val_loss"], 'r-', label='Validation Loss')
    
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Saved training curves to {save_path}")
