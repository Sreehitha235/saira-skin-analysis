"""
SAIRA — Routine Agent Module
============================
The second step in the Agentic AI layer. Takes a pool of safe, recommended
products and orchestrates them into a logical, derm-approved AM/PM routine 
based on product categories (cleanser -> toner -> serum -> moisturizer -> SPF).

Part of the SAIRA agentic layer (Phase 6).
"""

import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)

# Standard application order
CATEGORY_ORDER = {
    "cleanser": 1,
    "face wash": 1,
    "toner": 2,
    "essence": 3,
    "serum": 4,
    "treatment": 5,
    "eye cream": 6,
    "moisturizer": 7,
    "face cream": 7,
    "oil": 8,
    "face oil": 8,
    "sunscreen": 9,
    "spf": 9
}

class RoutineAgent:
    """Agent responsible for building structured AM/PM routines."""

    def __init__(self, max_products_per_routine: int = 4):
        self.max_products = max_products_per_routine

    def _get_order(self, category: str) -> int:
        """Returns the sorting order for a category."""
        if not category:
            return 99
        category = str(category).lower()
        for key, val in CATEGORY_ORDER.items():
            if key in category:
                return val
        return 99

    def _is_spf(self, product: Dict[str, Any]) -> bool:
        cat = str(product.get('primary_category', '')).lower() + " " + str(product.get('secondary_category', '')).lower()
        return "sunscreen" in cat or "spf" in cat or "suncare" in cat

    def _is_cleanser(self, product: Dict[str, Any]) -> bool:
        cat = str(product.get('primary_category', '')).lower() + " " + str(product.get('secondary_category', '')).lower()
        return "cleanser" in cat or "face wash" in cat

    def _is_heavy(self, product: Dict[str, Any]) -> bool:
        """Check if product is heavy (cream, oil, overnight mask)."""
        cat = str(product.get('secondary_category', '')).lower()
        return "cream" in cat or "oil" in cat or "mask" in cat

    def build_routine(self, safe_products: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Takes a pool of safe products and builds distinct AM and PM routines.
        
        Rules:
        - AM needs SPF. No heavy oils/masks. No Retinol.
        - PM needs cleanser. No SPF. Retinol goes here.
        - Sort by thinnest to thickest (using CATEGORY_ORDER).
        - Limit to max_products to prevent 10-step overwhelming routines.
        
        Args:
            safe_products: List of product dictionaries.
            
        Returns:
            Tuple of (am_routine, pm_routine).
        """
        am_candidates = []
        pm_candidates = []
        
        retinoids = {'retinol', 'tretinoin', 'adapalene'}
        
        for prod in safe_products:
            ings = set(prod.get('all_canonical_ingredients', prod.get('matched_ingredients', [])))
            
            is_spf = self._is_spf(prod)
            is_cleanser = self._is_cleanser(prod)
            is_heavy = self._is_heavy(prod)
            has_retinol = bool(ings.intersection(retinoids))
            
            # SPF only goes in AM
            if is_spf:
                am_candidates.append(prod)
                continue
                
            # Retinol only goes in PM
            if has_retinol:
                pm_candidates.append(prod)
                continue
                
            # Heavy creams/oils generally better for PM unless it's a basic moisturizer
            if is_heavy and not is_spf:
                pm_candidates.append(prod)
                # If it's a normal moisturizer, maybe AM too
                if "moisturizer" in str(prod.get('secondary_category', '')).lower():
                    am_candidates.append(prod)
                continue
                
            # Cleansers go in both (though AM is optional for some, we include it as candidate)
            if is_cleanser:
                am_candidates.append(prod)
                pm_candidates.append(prod)
                continue
                
            # Serums, toners go in both
            am_candidates.append(prod)
            pm_candidates.append(prod)

        # Deduplicate and sort candidates
        def process_routine(candidates: List[Dict], is_am: bool) -> List[Dict]:
            # Remove duplicates by product_id
            seen = set()
            unique = []
            for p in candidates:
                pid = p.get('product_id')
                if pid not in seen:
                    seen.add(pid)
                    unique.append(p)
                    
            # Sort by category order
            unique.sort(key=lambda x: self._get_order(str(x.get('secondary_category', ''))))
            
            # Filter down to max_products, ensuring we keep essentials if possible
            # Essentials: Cleanser(PM), SPF(AM), Moisturizer
            final_routine = []
            categories_added = set()
            
            for p in unique:
                cat = str(p.get('secondary_category', '')).lower()
                order = self._get_order(cat)
                
                # Try to avoid adding 3 serums and no moisturizer
                if order in categories_added and order not in [4, 5]: # Allow multiple serums/treatments
                    continue
                    
                if len(final_routine) < self.max_products:
                    final_routine.append(p)
                    categories_added.add(order)
                    
            return final_routine

        am_routine = process_routine(am_candidates, is_am=True)
        pm_routine = process_routine(pm_candidates, is_am=False)
        
        return am_routine, pm_routine

# ─── Testing block ───
if __name__ == "__main__":
    agent = RoutineAgent(max_products_per_routine=4)
    
    pool = [
        {"product_id": "1", "product_name": "Salicylic Cleanser", "secondary_category": "Face Wash"},
        {"product_id": "2", "product_name": "Vitamin C Serum", "secondary_category": "Serum"},
        {"product_id": "3", "product_name": "Retinol Cream", "secondary_category": "Treatment", "matched_ingredients": ["retinol"]},
        {"product_id": "4", "product_name": "Daily Moisturizer", "secondary_category": "Moisturizer"},
        {"product_id": "5", "product_name": "Super SPF 50", "secondary_category": "Sunscreen"}
    ]
    
    am, pm = agent.build_routine(pool)
    
    print("AM Routine:")
    for p in am:
        print(f" - {p['product_name']} ({p['secondary_category']})")
        
    print("\nPM Routine:")
    for p in pm:
        print(f" - {p['product_name']} ({p['secondary_category']})")
