"""
SAIRA — Product Retrieval Module
================================
Fast, non-ML retrieval engine to find skincare products that match a user's 
needed active ingredients. Uses an inverted index and Jaccard similarity 
scoring to rank the 8,000+ Sephora products in milliseconds.

Part of the SAIRA retrieval layer (Phase 5).
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Set, Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class ProductRetriever:
    """Retrieves and ranks products based on ingredient overlap."""

    def __init__(self, products_csv: str | Path, ingredient_kb=None):
        self.products_csv = Path(products_csv)
        self.kb = ingredient_kb
        self.df: Optional[pd.DataFrame] = None
        
        # Inverted index: Canonical Ingredient -> Set of Product IDs
        self.index: Dict[str, Set[str]] = {}
        
        # Product ingredients map: Product ID -> Set of Canonical Ingredients
        self.product_ingredients: Dict[str, Set[str]] = {}
        
        if self.products_csv.exists():
            self.load_products()
            self.build_index()
        else:
            logger.warning(f"Products CSV not found at {self.products_csv}")

    def load_products(self) -> None:
        """Loads the cleaned product CSV."""
        logger.info(f"Loading products from {self.products_csv}")
        self.df = pd.read_csv(self.products_csv)
        
        # Ensure product_id is string
        self.df['product_id'] = self.df['product_id'].astype(str)
        
        # Set product_id as index for fast row retrieval
        self.df.set_index('product_id', inplace=True, drop=False)
        
        logger.info(f"Loaded {len(self.df)} products.")

    def _normalize_ingredients(self, raw_ingredients_json: str) -> Set[str]:
        """
        Parses the JSON string of ingredients and normalizes them using the KB.
        If no KB is provided, uses the raw names.
        """
        if pd.isna(raw_ingredients_json):
            return set()
            
        try:
            raw_list = json.loads(raw_ingredients_json)
        except json.JSONDecodeError:
            return set()
            
        normalized = set()
        for ing in raw_list:
            # We skip fuzzy matching during bulk indexing for speed.
            # We assume ingredients in 'parsed_ingredients' are already mostly clean.
            normalized.add(ing.lower().strip())
                
        return normalized

    def build_index(self) -> None:
        """Builds the inverted index mapping ingredients to product IDs."""
        logger.info("Building inverted index...")
        
        for idx, row in self.df.iterrows():
            product_id = row['product_id']
            ingredients_json = row.get('parsed_ingredients', '[]')
            
            canonical_ings = self._normalize_ingredients(ingredients_json)
            self.product_ingredients[product_id] = canonical_ings
            
            for ing in canonical_ings:
                if ing not in self.index:
                    self.index[ing] = set()
                self.index[ing].add(product_id)
                
        logger.info(f"Index built. Tracked {len(self.index)} unique ingredients across {len(self.product_ingredients)} products.")

    def retrieve(self, needed_ingredients: List[str], top_k: int = 20, min_rating: float = 3.0) -> pd.DataFrame:
        """
        Retrieves products containing the needed ingredients, scored by Jaccard similarity.
        
        Jaccard = |Needed ∩ Product| / |Needed ∪ Product|
        We modify this slightly to heavily weight the intersection size (Overlap Coefficient)
        so products aren't penalized too much just for having long ingredient lists.
        
        Args:
            needed_ingredients: List of canonical ingredient names needed by the user.
            top_k: Number of products to return.
            min_rating: Minimum Sephora rating to consider.
            
        Returns:
            DataFrame of top_k recommended products with match_score and matched_ingredients.
        """
        if not needed_ingredients or self.df is None:
            return pd.DataFrame()
            
        needed_set = set(needed_ingredients)
        candidate_product_ids = set()
        
        # 1. Broad retrieval: Find all products containing AT LEAST ONE needed ingredient
        for ing in needed_set:
            if ing in self.index:
                candidate_product_ids.update(self.index[ing])
                
        if not candidate_product_ids:
            logger.warning("No products found containing any of the needed ingredients.")
            return pd.DataFrame()
            
        # 2. Scoring
        results = []
        for pid in candidate_product_ids:
            # Filter by rating quickly
            rating = self.df.at[pid, 'rating']
            if pd.isna(rating) or rating < min_rating:
                continue
                
            prod_ings = self.product_ingredients[pid]
            
            intersection = needed_set.intersection(prod_ings)
            if not intersection:
                continue
                
            # Modified Jaccard / Overlap Score
            # We care mostly about how many of our *needed* ingredients are in the product.
            # standard_jaccard = len(intersection) / len(needed_set.union(prod_ings))
            
            # Coverage: What % of our requested ingredients are present?
            coverage = len(intersection) / len(needed_set)
            
            # Density: What % of the product's ingredients are our requested ones?
            density = len(intersection) / len(prod_ings) if prod_ings else 0
            
            # Combine: 80% coverage, 20% density
            match_score = (0.8 * coverage) + (0.2 * density)
            
            results.append({
                'product_id': pid,
                'match_score': match_score,
                'matched_ingredients': list(intersection)
            })
            
        if not results:
            return pd.DataFrame()
            
        # 3. Ranking
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('match_score', ascending=False).head(top_k)
        
        # 4. Join with product metadata
        # Keep columns: product_name, brand_name, primary_category, secondary_category, rating, price_usd
        cols_to_keep = ['product_name', 'brand_name', 'primary_category', 'secondary_category', 'rating', 'price_usd', 'ingredients']
        
        # Extract rows from main dataframe
        final_df = self.df.loc[results_df['product_id'], cols_to_keep].copy()
        
        # Add our scoring columns
        final_df['match_score'] = results_df.set_index('product_id')['match_score']
        final_df['matched_ingredients'] = results_df.set_index('product_id')['matched_ingredients']
        
        # Format match score as percentage string for display
        final_df['match_score_pct'] = (final_df['match_score'] * 100).round(1).astype(str) + '%'
        
        return final_df.reset_index()

    def filter_by_category(self, df: pd.DataFrame, category: str) -> pd.DataFrame:
        """Helper to filter retrieval results by a specific product category (e.g. 'Moisturizers')."""
        if df.empty or 'secondary_category' not in df.columns:
            return df
        
        # Case insensitive partial match
        mask = df['secondary_category'].str.contains(category, case=False, na=False) | \
               df['primary_category'].str.contains(category, case=False, na=False)
               
        return df[mask]

# ─── Testing block ───
if __name__ == "__main__":
    import yaml
    
    # Load paths from config
    project_root = Path(__file__).resolve().parents[2]
    with open(project_root / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    csv_path = project_root / config["data"]["clean_products_csv"]
    
    retriever = ProductRetriever(csv_path)
    
    needed = ["salicylic_acid", "niacinamide", "zinc"]
    print(f"\nSearching for products with: {needed}")
    
    results = retriever.retrieve(needed, top_k=5)
    
    if not results.empty:
        # Print nicely
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 150)
        print("\nTop 5 Matches:")
        cols = ['brand_name', 'product_name', 'match_score_pct', 'matched_ingredients']
        print(results[cols])
    else:
        print("No matches found or dataset not generated yet.")
