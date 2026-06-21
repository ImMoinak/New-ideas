"""Configuration and data loading for the recommendation system."""

import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

#----------------------------------------------------------------
#Path Configurations
#----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT/ "examples"/ "data"/ "sample_clothes"

STYLES_CSV = DATA_DIR/ "sample_styles.csv"
STYLES_WITH_EMBEDDINGS_CSV = DATA_DIR / "sample_styles_with_embeddings.csv"
IMAGES_DIR = DATA_DIR/"sample_images"

#----------------------------------------------------------------
#OpenAI Configurations
#----------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

GPT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_COST_PER_1K_TOKENS = 0.00013

#----------------------------------------------------------------
#Data Loading Functions
#----------------------------------------------------------------

def load_styles_df(with_embeddings: bool = True) -> pd.DataFrame:
    """Load the styles dataset with or without embeddings."""
    if with_embeddings and STYLES_WITH_EMBEDDINGS_CSV.exists():
        df = pd.read_csv(STYLES_WITH_EMBEDDINGS_CSV, on_bad_lines='skip')
        #Convert embedding from string to list
        if 'embeddings' in df.columns:
            import ast
            df["embeddings"] = df["embeddings"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        return df
    else:
        return pd.read_csv(STYLES_CSV, on_bad_lines='skip')

def load_image_path(item_id:str) -> str:
    """Get the path to an image for a given item ID."""
    return str(IMAGES_DIR / f"{item_id}.jpg")

def validate_data_files() -> bool:
    """Validate that all required data files exist."""
    if not STYLES_WITH_EMBEDDINGS_CSV.exists():
        print(f"Warnings: {STYLES_WITH_EMBEDDINGS_CSV} not found, Using base styles CSV.")
        if not STYLES_CSV.exists():
            raise FileNotFoundError(f"Data file not found: {STYLES_CSV}")
    return True