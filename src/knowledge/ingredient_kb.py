"""
SAIRA — Ingredient Knowledge Base Module
========================================
Loads and queries the JSON ingredient knowledge base.
Provides fuzzy matching for ingredient names (since product labels vary)
and methods to filter ingredients based on skin type compatibility and safety.

Part of the SAIRA knowledge layer (Phase 4).
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from rapidfuzz import process, fuzz

logger = logging.getLogger(__name__)

class IngredientKB:
    """Interface to the ingredient knowledge base."""

    def __init__(self, kb_path: str | Path):
        self.kb_path = Path(kb_path)
        self.kb: Dict[str, Dict[str, Any]] = {}
        
        # Mapping from aliases to canonical names for fast lookup
        self.alias_to_canonical: Dict[str, str] = {}
        # List of all known names (canonical + aliases) for fuzzy matching
        self.all_known_names: List[str] = []
        
        self.load_kb()

    def load_kb(self) -> None:
        """Loads the KB from JSON and builds the alias index."""
        if not self.kb_path.exists():
            logger.error(f"Knowledge base file not found: {self.kb_path}")
            return

        with open(self.kb_path, 'r', encoding='utf-8') as f:
            self.kb = json.load(f)

        for canonical_name, data in self.kb.items():
            self.alias_to_canonical[canonical_name] = canonical_name
            self.all_known_names.append(canonical_name)
            
            for alias in data.get("aliases", []):
                alias_lower = alias.lower()
                self.alias_to_canonical[alias_lower] = canonical_name
                if alias_lower not in self.all_known_names:
                    self.all_known_names.append(alias_lower)

        logger.info(f"Loaded {len(self.kb)} canonical ingredients with {len(self.all_known_names)} total known names/aliases.")

    def lookup(self, ingredient_name: str, score_cutoff: float = 85.0) -> Optional[Dict[str, Any]]:
        """
        Looks up an ingredient using fuzzy matching.
        
        Args:
            ingredient_name: The raw ingredient string from a product label.
            score_cutoff: Minimum similarity score (0-100) to accept a match.
            
        Returns:
            The KB entry dict if found, else None.
        """
        ingredient_name = ingredient_name.lower().strip()
        
        # 1. Exact match
        if ingredient_name in self.alias_to_canonical:
            canonical = self.alias_to_canonical[ingredient_name]
            return {"canonical_name": canonical, **self.kb[canonical]}
            
        # 2. Fuzzy match
        # Using rapidfuzz for fast, accurate string matching
        match = process.extractOne(
            ingredient_name, 
            self.all_known_names, 
            scorer=fuzz.WRatio,
            score_cutoff=score_cutoff
        )
        
        if match:
            matched_name, score, _ = match
            canonical = self.alias_to_canonical[matched_name]
            # logger.debug(f"Fuzzy matched '{ingredient_name}' to '{canonical}' (score: {score:.1f})")
            return {"canonical_name": canonical, **self.kb[canonical]}
            
        return None

    def get_safe_ingredients(self, skin_type: str, concerns: List[str] = None) -> List[str]:
        """
        Returns a list of canonical ingredient names that are safe for the skin type
        and optionally treat the given concerns.
        """
        skin_type = skin_type.lower()
        safe_ingredients = []
        
        for name, data in self.kb.items():
            # Check skin type affinity
            affinity = [s.lower() for s in data.get("skin_type_affinity", [])]
            if skin_type not in affinity and len(affinity) > 0:
                continue
                
            # If concerns provided, check if it treats at least one
            if concerns:
                treats = [t.lower() for t in data.get("treats", [])]
                if not any(c.lower() in treats for c in concerns):
                    continue
                    
            safe_ingredients.append(name)
            
        return safe_ingredients

    def get_risky_ingredients(self, skin_type: str) -> List[str]:
        """
        Returns canonical ingredients that are generally risky or to be avoided
        for the given skin type. (Derived from risk_level and affinity).
        """
        skin_type = skin_type.lower()
        risky = []
        
        for name, data in self.kb.items():
            risk_level = data.get("risk_level", "low").lower()
            affinity = [s.lower() for s in data.get("skin_type_affinity", [])]
            
            # High risk generally, or moderate risk and specifically not for this skin type
            if risk_level == "high":
                risky.append(name)
            elif risk_level == "moderate" and skin_type not in affinity and len(affinity) > 0:
                risky.append(name)
                
        return risky
