"""
SAIRA — Recommendation Agent Module
===================================
The core orchestrator of the Agentic AI layer. It takes the output from the 
Deep Learning model (skin concerns), maps them to ingredients, retrieves 
products, passes them through the Safety Agent, and uses the Routine Agent
to build the final AM/PM routine.

Part of the SAIRA agentic layer (Phase 6).
"""

import logging
from typing import Dict, Any

from src.knowledge.concern_mapper import ConcernMapper
from src.retrieval.product_retriever import ProductRetriever
from src.agents.safety_agent import SafetyAgent
from src.agents.routine_agent import RoutineAgent

logger = logging.getLogger(__name__)

class RecommendationAgent:
    """Orchestrates the full recommendation pipeline."""

    def __init__(
        self, 
        concern_mapper: ConcernMapper, 
        product_retriever: ProductRetriever, 
        safety_agent: SafetyAgent,
        routine_agent: RoutineAgent
    ):
        self.concern_mapper = concern_mapper
        self.retriever = product_retriever
        self.safety_agent = safety_agent
        self.routine_agent = routine_agent

    def generate_recommendations(self, skin_profile: Dict[str, float], skin_type: str) -> Dict[str, Any]:
        """
        Runs the full end-to-end recommendation pipeline.
        
        Args:
            skin_profile: Dict mapping concern names to severities (0-1).
            skin_type: The user's skin type (e.g. 'Oily', 'Sensitive').
            
        Returns:
            Dict containing the final routines, needed ingredients, and safety warnings.
        """
        logger.info(f"Generating recommendations for {skin_type} skin. Profile: {skin_profile}")
        
        # 1. Map concerns to needed ingredients
        needed_ingredients = self.concern_mapper.map_profile_to_ingredients(skin_profile)
        logger.info(f"Needed ingredients: {needed_ingredients}")
        
        if not needed_ingredients:
            return {
                "status": "success",
                "message": "No active concerns detected. Maintain a basic gentle routine.",
                "am_routine": [],
                "pm_routine": [],
                "needed_ingredients": [],
                "warnings": []
            }
            
        # 2. Retrieve top products matching these ingredients
        # We fetch more than we need (top 50) so the safety agent has room to filter
        raw_results_df = self.retriever.retrieve(needed_ingredients, top_k=50)
        
        if raw_results_df.empty:
            return {
                "status": "error",
                "message": "No products could be found matching your needs.",
                "am_routine": [],
                "pm_routine": [],
                "needed_ingredients": needed_ingredients,
                "warnings": []
            }
            
        products = raw_results_df.to_dict('records')
        
        # Ensure we have essential categories by filtering the pool
        cleansers = self.retriever.filter_by_category(raw_results_df, "cleanser").to_dict('records')
        spfs = self.retriever.filter_by_category(raw_results_df, "sunscreen").to_dict('records')
        moisturizers = self.retriever.filter_by_category(raw_results_df, "moisturizer").to_dict('records')
        
        # Combine a mix of essentials + treatments (the top results generally favor treatments due to ingredient density)
        diverse_pool = products[:20] + cleansers[:5] + spfs[:5] + moisturizers[:5]
        
        # 3. Pass through Safety Agent
        safe_products, flagged_products = self.safety_agent.vet_products(diverse_pool, skin_type)
        logger.info(f"Safety vet: {len(safe_products)} safe, {len(flagged_products)} flagged.")
        
        # 4. Build Routine
        am_routine, pm_routine = self.routine_agent.build_routine(safe_products)
        
        # 5. Final Safety Check (Conflicts within the generated routine)
        routine_warnings = self.safety_agent.check_routine_conflicts(am_routine, pm_routine)
        
        return {
            "status": "success",
            "needed_ingredients": needed_ingredients,
            "am_routine": am_routine,
            "pm_routine": pm_routine,
            "warnings": routine_warnings,
            "flagged_products_count": len(flagged_products)
        }
