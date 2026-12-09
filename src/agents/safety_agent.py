"""
SAIRA — Safety Agent Module
===========================
Acts as the first step in the Agentic AI layer. It reviews proposed products
for a user, checks their ingredient lists against the knowledge base, and 
identifies any unsafe ingredients for the user's skin type or dangerous 
ingredient combinations (e.g., Retinol + AHA).

Part of the SAIRA agentic layer (Phase 6).
"""

import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)

class SafetyAgent:
    """Agent responsible for vetting products and ingredient combinations."""

    def __init__(self, ingredient_kb):
        """
        Args:
            ingredient_kb: Instance of IngredientKB from Phase 4.
        """
        self.kb = ingredient_kb

    def vet_products(self, products: List[Dict[str, Any]], skin_type: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Filters out products containing high-risk ingredients for the user's skin type.
        
        Args:
            products: List of product dictionaries (from retriever).
            skin_type: The user's skin type.
            
        Returns:
            Tuple of (safe_products, flagged_products).
            flagged_products will contain an added 'safety_flags' list explaining the rejection.
        """
        safe = []
        flagged = []
        
        # Get list of canonical ingredients to avoid for this skin type
        risky_ings = set(self.kb.get_risky_ingredients(skin_type))
        
        for product in products:
            prod_ings = product.get('matched_ingredients', [])
            # In a real scenario, we'd check the FULL ingredient list, not just matched.
            # But since we only have the parsed canonical lists in the retriever output,
            # we will assume the retriever passed along 'all_canonical_ingredients' if available.
            # For this prototype, we check whatever is passed.
            full_ings = product.get('all_canonical_ingredients', prod_ings)
            
            flags = []
            for ing in full_ings:
                if ing in risky_ings:
                    flags.append(f"Contains {ing.replace('_', ' ')} (risky for {skin_type} skin)")
                    
            if flags:
                product['safety_flags'] = flags
                flagged.append(product)
            else:
                safe.append(product)
                
        return safe, flagged

    def check_routine_conflicts(self, am_products: List[Dict[str, Any]], pm_products: List[Dict[str, Any]]) -> List[str]:
        """
        Checks a proposed routine for conflicting active ingredients.
        Returns a list of warning messages if conflicts are found.
        """
        warnings = []
        
        # Helper to extract all ingredients from a list of products
        def extract_ings(prod_list):
            ings = set()
            for p in prod_list:
                ings.update(p.get('all_canonical_ingredients', p.get('matched_ingredients', [])))
            return ings
            
        am_ings = extract_ings(am_products)
        pm_ings = extract_ings(pm_products)
        
        # We check conflicts within the same routine time (AM together, PM together)
        for routine_name, ings in [("AM Routine", am_ings), ("PM Routine", pm_ings)]:
            
            # Extract all avoid_with lists for ingredients present in this routine
            for ing in ings:
                entry = self.kb.lookup(ing, score_cutoff=100.0) # Exact match only since these are canonical
                if not entry:
                    continue
                    
                avoid_list = entry.get("avoid_with", [])
                
                # Check if any ingredient in the avoid_list is also in the current routine
                for avoid in avoid_list:
                    if avoid in ings:
                        warnings.append(
                            f"[WARNING] Conflict in {routine_name}: Do not mix {ing.replace('_', ' ')} "
                            f"with {avoid.replace('_', ' ')}. Risk of irritation or deactivation."
                        )
                        
        # Specific Cross-Routine Checks (e.g. don't use Retinol in AM)
        retinoids = ['retinol', 'tretinoin', 'adapalene']
        for ret in retinoids:
            if ret in am_ings:
                warnings.append(f"[WARNING] Phototoxicity Risk: {ret.title()} should be used in the PM routine only.")
                
        # Check for AHA/BHA + Sunscreen
        exfoliants = ['glycolic_acid', 'lactic_acid', 'salicylic_acid']
        has_exfoliant = any(exf in am_ings for exf in exfoliants) or any(exf in pm_ings for exf in exfoliants)
        
        sunscreen_filters = ['zinc_oxide', 'titanium_dioxide', 'avobenzone', 'octinoxate', 'oxybenzone']
        has_spf_in_am = any(spf in am_ings for spf in sunscreen_filters)
        
        # If they don't have chemical/mineral filters, we check by category if possible
        has_spf_category = any("sunscreen" in str(p.get('primary_category', '')).lower() for p in am_products)
        
        if has_exfoliant and not (has_spf_in_am or has_spf_category):
            warnings.append("[WARNING] Sun Sensitivity: You are using exfoliating acids but have no SPF in your AM routine.")
            
        # Remove duplicates
        return list(set(warnings))

# ─── Testing block ───
if __name__ == "__main__":
    class DummyKB:
        def get_risky_ingredients(self, skin_type):
            if skin_type == "sensitive":
                return ["fragrance", "alcohol_denat", "glycolic_acid"]
            return []
            
        def lookup(self, name, score_cutoff):
            db = {
                "retinol": {"avoid_with": ["benzoyl_peroxide", "glycolic_acid", "salicylic_acid"]},
                "benzoyl_peroxide": {"avoid_with": ["retinol", "vitamin_c"]},
                "glycolic_acid": {"avoid_with": ["retinol"]}
            }
            return db.get(name)

    agent = SafetyAgent(DummyKB())
    
    # Test 1: Vet products
    prods = [
        {"name": "Gentle Cleanser", "all_canonical_ingredients": ["glycerin", "ceramide_np"]},
        {"name": "Harsh Toner", "all_canonical_ingredients": ["alcohol_denat", "fragrance"]}
    ]
    safe, flagged = agent.vet_products(prods, "sensitive")
    print(f"Safe: {len(safe)}, Flagged: {len(flagged)}")
    if flagged:
        print(f"Flag reason: {flagged[0]['safety_flags']}")
        
    # Test 2: Conflicts
    am = [{"name": "Serum", "all_canonical_ingredients": ["retinol", "glycolic_acid"]}] # Retinol in AM, and mixed with Glycolic
    pm = [{"name": "Cream", "all_canonical_ingredients": ["benzoyl_peroxide"]}]
    
    warnings = agent.check_routine_conflicts(am, pm)
    print("\nWarnings:")
    for w in warnings:
        print(w)
