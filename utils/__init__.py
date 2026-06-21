"""Clothing Recommendation Engine - Utils Package

Provides utilities for image analysis, embedding generation, and product recommendations
using GPT-4o Mini and OpenAi embeddings.
"""
from .recommendation_engine import RecommendationEngine
from .embedding_utils import (
    get_embeddings,
    cosine_similarity_manual,
    find_similar_items,
    find_matching_items_with_rag
)

from .image_analyzer import (
    analyze_clothing_image,
    check_match_compatibility,
    encode_image_to_base64,
)

from .config import (
    load_styles_df,
    load_image_path,
    validate_data_files
)

__version__ = "1.0.0"
__author__ = "OpenAI Cookbook"

__all__ = [
    'RecommendationEngine',
    'get_embeddings',
    'cosine_similarity_manual',
    'find_similar_items',
    'find_matching_items_with_rag',
    'analyze_clothing_image',
    'check_match_compatibility',
    'encode_image_to_base64',
    'load_styles_df',
    'load_image_path',
    'validate_data_files'
]