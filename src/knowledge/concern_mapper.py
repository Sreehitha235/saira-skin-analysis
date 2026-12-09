"""
SAIRA — Concern Mapper Module
=============================
Maps predicted skin concerns and their severities to specific, prioritized
ingredient recommendations based on dermatological research.

Part of the SAIRA knowledge layer (Phase 4).
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

# Hardcoded, research-backed mapping of concerns to ingredients
CONCERN_INGREDIENT_MAP = {
    "acne": {
        "primary": ["salicylic_acid", "benzoyl_peroxide", "niacinamide", "adapalene"], 
        "secondary": ["zinc", "tea_tree_oil", "sulfur", "centella_asiatica", "azelaic_acid"]
    },
    "pigmentation": {
        "primary": ["niacinamide", "ascorbic_acid", "tranexamic_acid", "alpha_arbutin"], 
        "secondary": ["azelaic_acid", "kojic_acid", "licorice_root_extract", "glycolic_acid"]
    },
    "dark_spots": {
        "primary": ["ascorbic_acid", "tranexamic_acid", "hydroquinone", "thiamidol"],
        "secondary": ["niacinamide", "alpha_arbutin", "glycolic_acid", "retinol"]
    },
    "redness": {
        "primary": ["centella_asiatica", "azelaic_acid", "niacinamide", "allantoin"], 
        "secondary": ["green_tea_extract", "aloe_vera", "colloidal_oatmeal", "panthenol", "bisabolol"]
    },
    "wrinkles": {
        "primary": ["retinol", "tretinoin", "glycolic_acid", "ascorbic_acid", "copper_peptides"],
        "secondary": ["matrixyl", "hyaluronic_acid", "ceramide_np", "niacinamide", "bakuchiol"]
    },
    "blackheads": {
        "primary": ["salicylic_acid", "betaine_salicylate"],
        "secondary": ["niacinamide", "kaolin_clay", "bentonite_clay", "glycolic_acid"]
    },
    "whiteheads": {
        "primary": ["salicylic_acid", "benzoyl_peroxide", "glycolic_acid"],
        "secondary": ["niacinamide", "lactic_acid", "tea_tree_oil"]
    },
    "inflammatory_acne": {
        "primary": ["benzoyl_peroxide", "adapalene", "azelaic_acid"],
        "secondary": ["salicylic_acid", "niacinamide", "zinc", "centella_asiatica"]
    }
}

class ConcernMapper:
    """Maps skin profiles (concern severities) to ingredient lists."""

    def __init__(self, thresholds: Dict[str, float] = None):
        """
        Args:
            thresholds: Dict with 'high' and 'moderate' severity cutoffs (0-1 range).
        """
        self.thresholds = thresholds or {
            "high": 0.6,
            "moderate": 0.3
        }

    def map_profile_to_ingredients(self, skin_profile: Dict[str, float]) -> List[str]:
        """
        Given a dictionary of predicted concern severities (e.g. {"acne": 0.75, "redness": 0.2}),
        returns a prioritized list of needed canonical ingredients.
        
        Logic:
        - Severity >= high: Include primary + secondary ingredients.
        - Severity >= moderate: Include primary ingredients only.
        - Severity < moderate: Skip.
        
        Args:
            skin_profile: Dict mapping concern name to severity score (0.0 to 1.0).
            
        Returns:
            List of recommended ingredient canonical names, sorted roughly by priority/frequency.
        """
        ingredient_scores: Dict[str, float] = {}
        
        for concern, severity in skin_profile.items():
            if concern not in CONCERN_INGREDIENT_MAP:
                logger.debug(f"Concern '{concern}' not in ingredient map, skipping.")
                continue
                
            mapping = CONCERN_INGREDIENT_MAP[concern]
            
            if severity >= self.thresholds["high"]:
                # High severity: need strong intervention
                # Primary ingredients get high score
                for ing in mapping["primary"]:
                    ingredient_scores[ing] = ingredient_scores.get(ing, 0.0) + (severity * 1.5)
                # Secondary ingredients get normal score
                for ing in mapping["secondary"]:
                    ingredient_scores[ing] = ingredient_scores.get(ing, 0.0) + severity
                    
            elif severity >= self.thresholds["moderate"]:
                # Moderate severity
                # Primary ingredients get normal score
                for ing in mapping["primary"]:
                    ingredient_scores[ing] = ingredient_scores.get(ing, 0.0) + severity
            else:
                # Low severity: skip active treatment to avoid unnecessary irritation
                pass

        # Sort ingredients by accumulated score descending
        sorted_ingredients = sorted(ingredient_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [ing for ing, score in sorted_ingredients]

# ─── Testing block ───
if __name__ == "__main__":
    mapper = ConcernMapper()
    
    sample_profile = {
        "acne": 0.8,        # High
        "pigmentation": 0.4, # Moderate
        "redness": 0.1,     # Low
        "wrinkles": 0.7     # High
    }
    
    needed = mapper.map_profile_to_ingredients(sample_profile)
    print("Sample Profile:", sample_profile)
    print(f"Recommended Ingredients ({len(needed)}):")
    for i, ing in enumerate(needed, 1):
        print(f"  {i}. {ing}")
