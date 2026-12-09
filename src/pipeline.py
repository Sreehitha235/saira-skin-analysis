"""
SAIRA — Full System Pipeline
============================
The core entry point for the SAIRA system. It wires together:
1. Image Preprocessing (Face Detection & CLAHE)
2. Deep Learning Model (SAIRANet inference)
3. Knowledge Base & Mappers
4. Product Retrieval
5. Agentic Layer (Safety, Routing, Explainability)

Part of the SAIRA system (Phase 7).
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

# Import Phase 2
from src.preprocessing.face_detector import FaceDetector

# Import Phase 3
from src.model.backbone import SAIRANet

# Import Phase 4
from src.knowledge.ingredient_kb import IngredientKB
from src.knowledge.concern_mapper import ConcernMapper

# Import Phase 5
from src.retrieval.product_retriever import ProductRetriever

# Import Phase 6
from src.agents.safety_agent import SafetyAgent
from src.agents.routine_agent import RoutineAgent
from src.agents.recommendation_agent import RecommendationAgent
from src.agents.explainability_agent import ExplainabilityAgent

logger = logging.getLogger(__name__)

class SAIRAPipeline:
    """End-to-end pipeline for skin analysis and product recommendation."""

    def __init__(self, config_path: str | Path = "config.yaml"):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            # Try to find it in parent directory if we are running from a subfolder
            self.config_path = Path(__file__).resolve().parents[2] / "config.yaml"
            
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
            
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.project_root = self.config_path.parent
        
        logger.info(f"Initializing SAIRA Pipeline on {self.device}...")
        self._init_components()

    def _init_components(self) -> None:
        """Initializes all sub-modules."""
        # 1. Preprocessing
        self.face_detector = FaceDetector(
            min_detection_confidence=0.5,
            clahe_clip_limit=2.0
        )
        
        img_size = self.config["preprocessing"]["image_size"]
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # 2. DL Model
        model_cfg = self.config["model"]
        self.model = SAIRANet(
            model_name=model_cfg["backbone"],
            pretrained=False, # We load our weights
            frozen_blocks=0,
            head_hidden_dim=model_cfg["head_hidden_dim"],
            num_skin_types=model_cfg["num_skin_types"]
        ).to(self.device)
        
        # Try to load weights if they exist
        best_model_path = self.project_root / self.config["checkpointing"]["checkpoint_dir"] / self.config["checkpointing"]["best_model_filename"]
        if best_model_path.exists():
            logger.info(f"Loading trained weights from {best_model_path}")
            checkpoint = torch.load(best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            logger.warning(f"No trained weights found at {best_model_path}. Using random initialization (for testing only).")
            
        self.model.eval()
        self.regression_heads = self.config["classes"]["regression_heads"]
        
        # 3. Knowledge Base
        kb_path = self.project_root / self.config["data"]["ingredient_kb_path"]
        self.kb = IngredientKB(kb_path)
        self.concern_mapper = ConcernMapper(thresholds=self.config["explainability"]["severity_labels"])
        
        # 4. Retriever
        csv_path = self.project_root / self.config["data"]["clean_products_csv"]
        self.retriever = ProductRetriever(csv_path, self.kb)
        
        # 5. Agents
        self.safety_agent = SafetyAgent(self.kb)
        
        routine_cfg = self.config["recommendation"]
        self.routine_agent = RoutineAgent(max_products_per_routine=routine_cfg.get("max_products_per_routine", 3))
        
        self.recommendation_agent = RecommendationAgent(
            self.concern_mapper,
            self.retriever,
            self.safety_agent,
            self.routine_agent
        )
        
        self.explainability_agent = ExplainabilityAgent(self.kb)
        
        logger.info("Pipeline initialization complete.")

    def analyze_image(self, image_path: str | Path) -> Optional[Dict[str, float]]:
        """
        Runs the DL model to extract skin concern severities.
        """
        # 1. Detect and crop face
        face_bgr = self.face_detector.detect_and_crop(image_path, apply_enhancement=True)
        if face_bgr is None:
            logger.warning("No face detected in image.")
            return None
            
        # Convert BGR to RGB for PIL
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(face_rgb)
        
        # 2. Transform and predict
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            
        # Extract concern severities (0-1)
        profile = {}
        for head in self.regression_heads:
            val = torch.sigmoid(outputs[head]).item()
            profile[head] = val
            
        return profile

    def run(self, image_path: str | Path, user_skin_type: str) -> Dict[str, Any]:
        """
        End-to-End Execution.
        
        Args:
            image_path: Path to the user's selfie.
            user_skin_type: Self-reported skin type (e.g. 'Oily', 'Sensitive').
            
        Returns:
            Dict containing the full analysis and routine recommendations.
        """
        logger.info(f"Running SAIRA Pipeline for image: {image_path}")
        
        # 1. Image Analysis
        profile = self.analyze_image(image_path)
        
        if profile is None:
            return {"status": "error", "message": "Could not detect a face in the image."}
            
        # Add basic debug info to profile based on thresholds
        thresholds = self.config["explainability"]["severity_labels"]
        readable_profile = {}
        for k, v in profile.items():
            level = "High" if v >= thresholds["high"] else "Moderate" if v >= thresholds["moderate"] else "Low"
            readable_profile[k] = {"score": round(v, 2), "level": level}
            
        # 2. Generate Recommendations
        rec_result = self.recommendation_agent.generate_recommendations(profile, user_skin_type)
        
        if rec_result["status"] != "success":
            return {
                "status": "error",
                "message": rec_result["message"],
                "profile": readable_profile
            }
            
        # 3. Add Explainability
        # Add explanations to AM routine
        for prod in rec_result["am_routine"]:
            prod["explanation"] = self.explainability_agent.explain_product(prod, profile)
            
        # Add explanations to PM routine
        for prod in rec_result["pm_routine"]:
            prod["explanation"] = self.explainability_agent.explain_product(prod, profile)
            
        # Generate overall summary
        summary = self.explainability_agent.generate_routine_summary(rec_result, profile, user_skin_type)
        
        return {
            "status": "success",
            "skin_type": user_skin_type,
            "profile": readable_profile,
            "raw_scores": profile,
            "summary": summary,
            "recommendations": rec_result
        }

# ─── Testing block ───
if __name__ == "__main__":
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="SAIRA Pipeline Test")
    parser.add_argument("--image", type=str, help="Path to test image", default="")
    parser.add_argument("--skin-type", type=str, default="sensitive", help="User skin type")
    args = parser.parse_args()
    
    pipeline = SAIRAPipeline()
    
    if args.image:
        result = pipeline.run(args.image, args.skin_type)
        print("\n=== SAIRA PIPELINE RESULT ===")
        
        if result["status"] == "error":
            print(f"Error: {result['message']}")
        else:
            print(f"\nSkin Type: {result['skin_type']}")
            print(f"\nProfile:")
            for k, v in result['profile'].items():
                print(f"  - {k.capitalize()}: {v['level']} ({v['score']})")
                
            print(f"\nSummary:\n{result['summary']}")
            
            print("\nWarnings:")
            for w in result['recommendations']['warnings']:
                print(f"  {w}")
                
            print("\nAM Routine:")
            for i, p in enumerate(result['recommendations']['am_routine'], 1):
                print(f"  {i}. {p['product_name']} ({p['brand_name']})")
                print(f"     > {p['explanation']}")
                
            print("\nPM Routine:")
            for i, p in enumerate(result['recommendations']['pm_routine'], 1):
                print(f"  {i}. {p['product_name']} ({p['brand_name']})")
                print(f"     > {p['explanation']}")
    else:
        print("Pipeline initialized successfully. Provide --image to test full run.")
