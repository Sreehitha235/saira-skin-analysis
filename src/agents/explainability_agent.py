"""
SAIRA — Explainability Agent Module
===================================
Provides natural language explanations for WHY specific products were chosen,
tying them back to the user's specific skin concerns and the ingredients they contain.

Part of the SAIRA agentic layer (Phase 6).
"""

import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class ExplainabilityAgent:
    """Agent that generates human-readable explanations for recommendations."""

    def __init__(self, ingredient_kb):
        self.kb = ingredient_kb

    def explain_product(self, product: Dict[str, Any], user_profile: Dict[str, float]) -> str:
        """
        Generates a 1-2 sentence explanation of why a product is recommended.
        """
        matched_ings = product.get('matched_ingredients', [])
        if not matched_ings:
            return "This product provides essential structural support for your daily routine."
            
        # Find which concern this ingredient treats
        treats_concerns = set()
        for ing in matched_ings:
            entry = self.kb.lookup(ing, score_cutoff=90.0)
            if entry:
                treats = entry.get('treats', [])
                for t in treats:
                    if t in user_profile and user_profile[t] > 0.3: # Only mention if it's an actual concern for the user
                        treats_concerns.add(t)
                        
        ings_str = ", ".join(matched_ings[:2]).replace('_', ' ')
        if len(matched_ings) > 2:
            ings_str += " and others"
            
        if treats_concerns:
            concerns_str = ", ".join(treats_concerns).replace('_', ' ')
            return f"Recommended for your {concerns_str} because it contains active {ings_str}."
        else:
            return f"Selected for its high concentration of {ings_str} to improve overall skin health."

    def generate_routine_summary(self, recommendation_result: Dict[str, Any], user_profile: Dict[str, float], skin_type: str) -> str:
        """
        Generates a summary paragraph explaining the overall strategy of the routine.
        """
        if recommendation_result.get("status") != "success":
            return "Unable to generate a routine summary at this time."
            
        # Identify top concerns
        top_concerns = [c for c, v in user_profile.items() if v > 0.5]
        
        summary = f"Your SAIRA personalized routine for {skin_type} skin "
        
        if top_concerns:
            concerns_str = ", ".join(top_concerns).replace('_', ' ')
            summary += f"focuses primarily on targeting {concerns_str}. "
        else:
            summary += "focuses on maintaining a healthy skin barrier. "
            
        am_len = len(recommendation_result.get('am_routine', []))
        pm_len = len(recommendation_result.get('pm_routine', []))
        
        summary += f"We've designed a streamlined {am_len}-step AM and {pm_len}-step PM routine. "
        
        warnings = recommendation_result.get('warnings', [])
        if warnings:
            summary += "Please pay close attention to the safety warnings below regarding ingredient combinations."
            
        return summary
