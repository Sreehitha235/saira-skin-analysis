"""
SAIRA — Multi-Task CNN Backbone Module
======================================
Defines SAIRANet, a multi-task convolutional neural network built on an 
EfficientNet-B3 backbone. Features shared feature extraction and multiple 
task-specific heads for skin concern severity and skin type classification.

Part of the SAIRA deep learning model (Phase 3).
"""

import logging
from typing import Dict

import torch
import torch.nn as nn
import timm

logger = logging.getLogger(__name__)

class SAIRANet(nn.Module):
    """Multi-task CNN for skin analysis using EfficientNet-B3.
    
    Architecture:
        - Backbone: timm's efficientnet_b3 (pretrained on ImageNet)
        - Shared features: Extracted from the backbone
        - Heads: 4 regression heads (acne, pigmentation, redness, wrinkles) 
                 and 1 classification head (skin_type)
    """

    def __init__(
        self, 
        model_name: str = "efficientnet_b3", 
        pretrained: bool = True,
        frozen_blocks: int = 3,
        dropout_rate: float = 0.3,
        head_hidden_dim: int = 256,
        num_skin_types: int = 5
    ) -> None:
        super().__init__()
        
        self.model_name = model_name
        
        # 1. Load backbone
        logger.info(f"Loading backbone: {model_name} (pretrained={pretrained})")
        # Create model without classifier (num_classes=0) to get raw features
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=0, 
            global_pool='' # We handle pooling ourselves
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        logger.info(f"Backbone feature dimension: {self.feature_dim}")
        
        # 2. Freeze early layers
        self._freeze_blocks(frozen_blocks)
        
        # 3. Pooling and shared components
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten(1)
        self.shared_dropout = nn.Dropout(p=dropout_rate)
        
        # 4. Task-specific Heads
        # Each head is a 2-layer MLP: Linear -> ReLU -> Dropout -> Linear
        
        # Regression heads (output is logits, sigmoid applied in loss/inference)
        self.acne_head = self._build_head(head_hidden_dim, 1, dropout_rate)
        self.pigmentation_head = self._build_head(head_hidden_dim, 1, dropout_rate)
        self.redness_head = self._build_head(head_hidden_dim, 1, dropout_rate)
        self.wrinkles_head = self._build_head(head_hidden_dim, 1, dropout_rate)
        
        # Classification head (output is logits, softmax applied in loss/inference)
        self.skin_type_head = self._build_head(head_hidden_dim, num_skin_types, dropout_rate)
        
    def _freeze_blocks(self, frozen_blocks: int) -> None:
        """Freeze specified number of blocks in the EfficientNet backbone."""
        if frozen_blocks <= 0:
            return
            
        # Freeze stem
        for param in self.backbone.conv_stem.parameters():
            param.requires_grad = False
        for param in self.backbone.bn1.parameters():
            param.requires_grad = False
            
        # EfficientNet in timm has 'blocks'
        if hasattr(self.backbone, 'blocks'):
            num_blocks = len(self.backbone.blocks)
            blocks_to_freeze = min(frozen_blocks, num_blocks)
            
            for i in range(blocks_to_freeze):
                for param in self.backbone.blocks[i].parameters():
                    param.requires_grad = False
            logger.info(f"Froze stem and {blocks_to_freeze}/{num_blocks} blocks")
        else:
            logger.warning("Could not find 'blocks' in backbone. Only stem frozen.")

    def _build_head(self, hidden_dim: int, out_dim: int, dropout_rate: float) -> nn.Sequential:
        """Helper to build a 2-layer MLP head."""
        return nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from the backbone."""
        x = self.backbone(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        return x

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through backbone and all heads.
        
        Args:
            x: Input image tensor of shape (B, C, H, W)
            
        Returns:
            Dict containing output tensors for each task.
        """
        # Shared feature extraction
        features = self.forward_features(x)
        features = self.shared_dropout(features)
        
        # Task-specific predictions
        outputs = {
            "acne": self.acne_head(features).squeeze(-1),
            "pigmentation": self.pigmentation_head(features).squeeze(-1),
            "redness": self.redness_head(features).squeeze(-1),
            "wrinkles": self.wrinkles_head(features).squeeze(-1),
            "skin_type": self.skin_type_head(features)
        }
        
        return outputs

# ─── Testing block ───
if __name__ == "__main__":
    import yaml
    
    # Load config to verify parameters
    with open("../../config.yaml", "r") as f:
        config = yaml.safe_load(f)["model"]
        
    model = SAIRANet(
        model_name=config["backbone"],
        pretrained=False, # Faster for testing
        frozen_blocks=config["frozen_blocks"],
        dropout_rate=config["dropout_rate"],
        head_hidden_dim=config["head_hidden_dim"],
        num_skin_types=config["num_skin_types"]
    )
    
    print(f"Model: {model.__class__.__name__}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    outputs = model(dummy_input)
    
    print("\nOutput shapes:")
    for k, v in outputs.items():
        print(f"  {k}: {v.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
