"""
SAIRA — Model Trainer Module
============================
Handles the training loop for the multi-task SAIRANet model.
Supports mixed precision training, custom multi-task loss (with optional 
focal loss for class imbalance), learning rate scheduling, and checkpointing.

Part of the SAIRA deep learning model (Phase 3).
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)

class FocalLoss(nn.Module):
    """Focal Loss for binary classification tasks (regression heads).
    Helps address class imbalance by down-weighting easy examples.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none', pos_weight=self.pos_weight
        )
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

class MultiTaskLoss(nn.Module):
    """Computes the weighted sum of losses from all task heads."""
    def __init__(
        self, 
        weights: Dict[str, float], 
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        use_focal: bool = True,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        device: torch.device = torch.device('cpu')
    ):
        super().__init__()
        self.weights = weights
        self.device = device
        
        # Initialize losses for each head
        self.losses = {}
        class_weights = class_weights or {}
        
        # Regression heads (binary targets)
        for head in ["acne", "pigmentation", "redness", "wrinkles"]:
            pos_weight = class_weights.get(head, None)
            if pos_weight is not None:
                pos_weight = pos_weight.to(device)
                
            if use_focal:
                self.losses[head] = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, pos_weight=pos_weight)
            else:
                self.losses[head] = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                
        # Classification head (multi-class targets)
        skin_weight = class_weights.get("skin_type", None)
        if skin_weight is not None:
            skin_weight = skin_weight.to(device)
        self.losses["skin_type"] = nn.CrossEntropyLoss(weight=skin_weight)

    def forward(self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, Dict[str, float]]:
        total_loss = torch.tensor(0.0, device=self.device)
        loss_dict = {}
        
        for head_name, output in outputs.items():
            if head_name not in targets:
                continue
                
            target = targets[head_name].to(self.device)
            output = output.to(self.device)
            
            loss_fn = self.losses[head_name]
            head_loss = loss_fn(output, target)
            
            weight = self.weights.get(head_name, 1.0)
            weighted_loss = head_loss * weight
            
            total_loss += weighted_loss
            loss_dict[head_name] = head_loss.item()
            
        loss_dict["total"] = total_loss.item()
        return total_loss, loss_dict

class Trainer:
    """Orchestrates the training process for SAIRANet."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        train_cfg = config["training"]
        
        # Optimizer
        if train_cfg["optimizer"].lower() == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(), 
                lr=train_cfg["learning_rate"], 
                weight_decay=train_cfg["weight_decay"]
            )
        else:
            self.optimizer = optim.Adam(
                self.model.parameters(), 
                lr=train_cfg["learning_rate"],
                weight_decay=train_cfg["weight_decay"]
            )
            
        # Scheduler
        if train_cfg["scheduler"].lower() == "cosine_annealing":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=train_cfg["scheduler_t_max"]
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )

        # Loss function
        focal_cfg = train_cfg.get("focal_loss", {"enabled": False, "alpha": 0.25, "gamma": 2.0})
        self.criterion = MultiTaskLoss(
            weights=train_cfg["loss_weights"],
            class_weights=class_weights,
            use_focal=focal_cfg["enabled"],
            focal_alpha=focal_cfg["alpha"],
            focal_gamma=focal_cfg["gamma"],
            device=self.device
        )
        
        # Training state
        self.epochs = train_cfg["num_epochs"]
        self.patience = train_cfg["early_stopping_patience"]
        self.use_amp = train_cfg.get("use_mixed_precision", False) and self.device.type == 'cuda'
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Checkpointing
        ckpt_cfg = config["checkpointing"]
        self.checkpoint_dir = Path(ckpt_cfg["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_model_path = self.checkpoint_dir / ckpt_cfg["best_model_filename"]
        self.save_every = ckpt_cfg.get("save_every_n_epochs", 5)
        
        self.history = {"train_loss": [], "val_loss": [], "val_heads": []}
        
        logger.info(f"Trainer initialized on device: {self.device}")
        logger.info(f"Using AMP: {self.use_amp}")
        
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        epoch_losses = {"total": 0.0}
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for images, targets in pbar:
            images = images.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss, loss_dict = self.criterion(outputs, targets)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss, loss_dict = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
                
            # Accumulate losses
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v
                
            pbar.set_postfix({"loss": f"{loss_dict['total']:.4f}"})
            
        # Average losses
        num_batches = len(self.train_loader)
        for k in epoch_losses:
            epoch_losses[k] /= num_batches
            
        return epoch_losses
        
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        epoch_losses = {"total": 0.0}
        
        pbar = tqdm(self.val_loader, desc="Validating", leave=False)
        for images, targets in pbar:
            images = images.to(self.device)
            
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss, loss_dict = self.criterion(outputs, targets)
            else:
                outputs = self.model(images)
                loss, loss_dict = self.criterion(outputs, targets)
                
            # Accumulate losses
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v
                
        # Average losses
        num_batches = len(self.val_loader)
        for k in epoch_losses:
            epoch_losses[k] /= num_batches
            
        return epoch_losses
        
    def fit(self) -> Dict[str, list]:
        """Run the full training loop with early stopping."""
        best_val_loss = float('inf')
        epochs_without_improvement = 0
        
        logger.info(f"Starting training for {self.epochs} epochs")
        
        for epoch in range(1, self.epochs + 1):
            logger.info(f"Epoch {epoch}/{self.epochs}")
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Scheduler step
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics['total'])
            else:
                self.scheduler.step()
                
            # Log metrics
            self.history["train_loss"].append(train_metrics['total'])
            self.history["val_loss"].append(val_metrics['total'])
            self.history["val_heads"].append({k: v for k, v in val_metrics.items() if k != 'total'})
            
            logger.info(
                f"Train Loss: {train_metrics['total']:.4f} | "
                f"Val Loss: {val_metrics['total']:.4f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
            )
            
            # Early stopping & Checkpointing
            if val_metrics['total'] < best_val_loss:
                best_val_loss = val_metrics['total']
                epochs_without_improvement = 0
                self.save_checkpoint(self.best_model_path, epoch, val_metrics['total'])
                logger.info(f"New best model saved! (Val Loss: {best_val_loss:.4f})")
            else:
                epochs_without_improvement += 1
                logger.info(f"No improvement for {epochs_without_improvement} epochs.")
                
            if epoch % self.save_every == 0:
                self.save_checkpoint(self.checkpoint_dir / f"model_epoch_{epoch}.pth", epoch, val_metrics['total'])
                
            if epochs_without_improvement >= self.patience:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
                
        # Save history
        history_path = self.checkpoint_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
            
        return self.history
        
    def save_checkpoint(self, path: Path, epoch: int, val_loss: float) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        torch.save(checkpoint, path)
