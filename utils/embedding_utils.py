"""Embedding and similarity matching utilities."""

import numpy as np
from typing import List, Tuple
from tenacity import retry, wait_random_exponential, stop_after_attempt
from openai import OpenAI
from config import OPENAI_API_KEY, EMBEDDING_MODEL
import pandas as pd

client = OpenAI(api_key=OPENAI_API_KEY)

@retry(wait=wait_random_exponential(min=1,max=40), stop=stop_after_attempt(10))
def get_embeddings(input_list: List[str]) -> List[List[float]]:
    """Get embeddings for a list of texts using OpenAI API."""
    response = client.embeddings.create(
        input = input_list,
        model = EMBEDDING_MODEL
    ).data
    return [data.embedding for data in response]

def cosine_similarity_manual(vec1: List[float], vec2: List[float]) -> float:
    """Calculate the cosine similarity between two vectors."""
    vec1 = np.array(vec1, dtype=float)
    vec2 = np.array(vec2, dtype=float)

    dot_product = np.dot(vec1,vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)

    if norm_vec1 == 0 or norm_vec2 ==0:
        return 0.0
    return dot_product/ (norm_vec1* norm_vec2)

def find_similar_items(
        input_embedding: List[float],
        embeddings: List[List[float]],
        threshold: float =0.5,
        top_k: int =2 
) -> List[Tuple[int, float]]:
    """
    Find the most similar items based on cosine similarity.

    Returns:
        List of tuples (index, similarity_score) sorted by similarity descending.
    """
    similarities = [
        (index, cosine_similarity_manual(input_embedding, vec))
        for index, vec in enumerate(embeddings)
    ]

    # Filter by threshold
    filtered = [(idx, sim) for idx, sim in similarities if sim >= threshold]

    # Sort and return top_k
    return sorted(filtered, key=lambda x: x[1], reverse=True)[:top_k]

def find_matching_items_with_rag(
        df_items: pd.DataFrame,
        item_descriptions: List[str],
        threshold: float =0.6,
        top_k: int =2
) -> List[pd.Series]:
    """
    Find items matching the given descriptions using RAG with embeddings.

    Args:
        df_items: DataFrame with items including 'embeddings' column
        item_descriptions: List of items description to match
        threshold: Similarity threshold (0-1)
        top_k: Number of matches per description
    
    Returns:
        List of matching items as DataFrame rows
    """
    if 'embeddings' not in df_items.columns:
        raise ValueError("DataFrame must contain 'embeddings' column")
    
    embeddings = df_items["embeddings"].tolist()
    matching_items = []

    for desc in item_descriptions:
        try:
            #Generate embedding for description
            input_embedding = get_embeddings([desc])[0]

            #Find similar items
            similar_indices = find_similar_items(
                input_embedding,
                embeddings,
                threshold=threshold,
                top_k=top_k
            )

            #Collect matching items
            for idx, score in similar_indices:
                item = df_items.iloc[idx].copy()
                item["match_score"] = score
                matching_items.append(item)
        except Exception as e:
            print(f"Error processing description '{desc}': {e}")
            continue
    
    return matching_items