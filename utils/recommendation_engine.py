"""Core recommendation rengine for clothing matching."""

import pandas as pd
from typing import List, Dict, Optional
from embedding_utils import find_matching_items_with_rag
from image_analyzer import analyze_clothing_image, check_match_compatibility, encode_image_to_base64
from config import load_styles_df, load_image_path
import logging

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Main recommendation engine using embeddings and image analysis."""
    def __init__(self):
        """Initialize the recommendation engine with data."""
        self.styles_df = load_styles_df(with_embeddings=True)
        self.logger = logger

        if 'embeddings' not in self.styles_df.columns:
            raise ValueError("Loaded data must contain embeddings column. Please use embeddings CSV." )
    
    def get_article_info(self, article_id: str) -> Optional[pd.Series]:
        """Get information about specific article."""
        matches = self.styles_df[self.styles_df["id"].astype(str) == str(article_id)]
        if matches.empty:
            return None
        return matches.iloc[0]
    
    def analyze_and_recommend(
            self,
            image_path:str,
            max_results: int =6,
            similarity_threshold: float= 0.6
            ) -> Dict:
        """
        Analyze a clothing image and generate recommendations.

        Args:
            image_path:Path to the clothing image
            max_results: Maximum number of recommendations to return
            similarity_threshold: Minimum similarity score (0-1)

        Returns:
            Dictionary with:
            - analysis: Image analysis results
            - recommendations: List of recommended items
            - metadata: Processing metadata
        """
        try:
            #Step 1: Encode image
            self.logger.info(f"Analyzing image: {image_path}")
            image_base64 = encode_image_to_base64(image_path)

            #Step 2: Analyze image with GPT-4o mini
            unique_categories = self.styles_df['articleType'].unique().tolist()
            analysis = analyze_clothing_image(image_base64, unique_categories)

            #Extract analysis results
            item_descriptions = analysis.get('items',[])
            analysis_category = analysis.get('category', '')
            analysis_gender = analysis.get('gender','')

            self.logger.info(f"Analysis: {len(item_descriptions)} items, gender={analysis_gender}, category = {analysis_category}")

            #Step 3: Filter dataset (same gender + different category)
            filtered_df = self.styles_df[
                self.styles_df['gender'].isin([analysis_gender, 'Unisex'])
            ]
            filtered_df = filtered_df[filtered_df['articleType'] != analysis_category]
            self.logger.info(f"Filtered to {len(filtered_df)} items")

            #Step 4: Find matching items using embeddings
            if filtered_df.empty:
                self.logger.warning("No items match filtering criteria")
                return {
                    'analysis': analysis,
                    'recommendations': [],
                    'metadata': {'error': 'No matching items found'}
                }
            matching_items = find_matching_items_with_rag(
                filtered_df,
                item_descriptions,
                threshold= similarity_threshold,
                top_k=max_results
            )

            self.logger.info(f"Found {len(matching_items)} matches")

            #Step 5: Verify matches with guardrails (optional- can verify top matches)
            verified_recommendations = []
            for item in matching_items[:max_results]:
                verified_recommendations.append(item)
            
            return {
                'analysis': analysis,
                'recommendations': verified_recommendations,
                'metadata': {
                    'total_matches': len(matching_items),
                    'returned': len(verified_recommendations),
                    'filtered_pool_size': len(filtered_df)
                }
            }

        except Exception as e:
            self.logger.error(f"Error in analysis and recommendation: {e}", exc_info= True)
            return{
                'analysis': None,
                'recommendations': [],
                'metadata': {'error': str(e)}   
            }
    
    def filter_by_criteria(
            self,
            items: List[pd.Series],
            criteria: Dict
    ) -> List[pd.Series]:
        """
        Filter recommendation results by various criteria.

        Supported criteria:
        - max_price: Maximum price
        - min_rating: Minimum rating
        - color: Specfic color
        - material: Specific material
        """
        filtered = items.copy()

        if 'max_price' in criteria:
            filtered = [i for i in filtered if i.get('price', float('inf')) <= criteria["max_price"]]

        if 'min_rating' in criteria:
            filtered = [i for i in filtered if i.get('rating',0) >= criteria["min_rating"]]
        
        if 'color' in criteria:
            target_color = str(criteria['color']).lower()
            filtered = [i for i in filtered if str(i.get('color','')).lower() == target_color]
        
        if 'material' in criteria:
            target_material = str(criteria['material']).lower()
            filtered = [i for i in filtered if str(i.get('material','')).lower() == target_material]
        
        return filtered
    
    def get_colors(self, items: List[pd.Series]) -> List[str]:
        """get unique colors from items."""
        colors = set()
        for item in items:
            if 'color' in item:
                colors.add(str(item['color']).title())
        return sorted(list(colors))

    def get_price_range(self, items: List[pd.Series]) -> tuple:
        """Get min and max price from items."""
        prices = [item.get('price',0) for item in items if 'price' in item]
        if not prices:
            return (0,0)
        return (min(prices), max(prices))
