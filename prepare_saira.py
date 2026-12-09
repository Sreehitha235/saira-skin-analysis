"""
SAIRA — Data Preparation Script
===============================
This script handles the minimal processing required to generate 
the 'products_clean.csv' file needed for product retrieval.

Run this before starting the API if you haven't run the EDA notebook.
"""

import pandas as pd
import json
from pathlib import Path
import sys
import yaml

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from src.knowledge.ingredient_kb import IngredientKB

def main():
    print("Starting SAIRA Data Preparation...")
    
    # Load config
    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    # Paths
    raw_csv = Path(config["data"]["raw_products_csv"])
    clean_csv = Path(config["data"]["clean_products_csv"])
    kb_path = Path(config["data"]["ingredient_kb_path"])
    
    if not raw_csv.exists():
        # Try finding it relative to project root if running from saira/
        raw_csv = Path("..") / "Ingrediants" / "product_info.csv"
        
    if not raw_csv.exists():
        print(f"Error: Raw product CSV not found at {raw_csv}")
        return
        
    print(f"Loading raw product data from {raw_csv}...")
    df = pd.read_csv(raw_csv)
    
    # Basic cleaning
    print("Cleaning data...")
    # Drop rows without ingredients
    df = df.dropna(subset=['ingredients'])
    
    # Initialize KB for fuzzy matching
    kb = IngredientKB(kb_path)
    
    def parse_ings_to_json(ing_text):
        if not isinstance(ing_text, str): return "[]"
        # Simple split
        raw_ings = [i.strip() for i in ing_text.replace('\n', ',').split(',')]
        # We save raw ingredients as JSON as the ProductRetriever expects
        # it will normalize them itself during build_index()
        return json.dumps(raw_ings)

    print("Preparing ingredients for retrieval...")
    # The ProductRetriever expects a column 'parsed_ingredients' containing a JSON list
    df['parsed_ingredients'] = df['ingredients'].apply(parse_ings_to_json)
    
    # Create directory if not exists
    clean_csv.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving cleaned data to {clean_csv}...")
    df.to_csv(clean_csv, index=False)
    
    print("Data preparation complete! The Product Retriever is now ready.")

if __name__ == "__main__":
    main()
