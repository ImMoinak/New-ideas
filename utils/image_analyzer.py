"""Image analysis using GPT-4o mini vision capabilities."""

import json
from typing import List, Dict
import base64
from openai import OpenAI
from config import OPENAI_API_KEY, GPT_MODEL

client = OpenAI(api_key= OPENAI_API_KEY)

def encode_image_to_base64(image_path:str) -> str:
    """Encode an image file to base64 string."""
    try:
        with open(image_path, 'rb') as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        raise FileNotFoundError(f"Image not found: {image_path}")
    except Exception as e:
        raise RuntimeError(f"Error encoding image: {e}")

def analyze_clothing_image(
        image_base64: str,
        subcategories: List[str]
) -> Dict:
    """
    Analyze a clothing image using GPT-4o mini vision.

    Return a dictionary with:
    - items: List of suggested complementary items
    - category: Article category
    - gender: Target gender
    """
    try:
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"""Analyze this clothing image and suggest complementary items.
                        Generate a JSON output with fields: "items", "category", and "gender",

                        Instructions:
                        - items: List of 3-4 complementary clothing items (style, color, gender each).
                        - category: Choose from: {','.join(subcategories)}
                        - gender: Choose from: [Men, Women, Boys, Girls, Unisex]
                        - Do NOT include the item in the picture itself.
                        - Do NOT include ```json``` tags in the output.

                        Example Output: {{"items": ["Fitted White Women's T-shirt", "White Canvas Sneakers", "Women's Black Skinny Jeans"], "category": "Jackets", "gender": "Women"}}
                                """,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}",
                            },
                        }
                    ],
                }
            ],
            temperature=0.7,
            max_tokens=300,
        )
        # Extract relevant features from the response
        content = response.choices[0].message.content
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse API response as JSON: {e}")
    except Exception as e:
        raise RuntimeError(f"Error analyzing image: {e}")

def check_match_compatibility(
        reference_image_base64: str,
        suggested_image_base64: str
) -> Dict:
    """
    Check if two clothing items would work well together.

    Returns a dictionary with:
    - answer: "yes" or "no"
    - reason: Experimentation of the decision
    """
    try:
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": """You will compare two clothing items to determine compatibility

                            Task: Decide if these items would work well together in an outfit.
                            - First image: Reference item (what the user is trying to match)
                            - Second image: Suggested item(potential match)

                            Output JSON with:
                            - answer: "yes" or "no"
                            - reason: Brief explanation (no image descriptions)

                            Do not include ```json``` tags.

                            Example: {"answer": "yes", "reason": "Neutral color palettes complement each other well"}""",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{reference_image_base64}",
                            },
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{suggested_image_base64}",
                            },
                        }
                    ]
                }
            ],
            temperature=0.5,
            max_tokens=200,
        )

        # Extract relevant features from the response and return parsed JSON
        content = response.choices[0].message.content
        return json.loads(content)

    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse API response as JSON: {e}")
    except Exception as e:
        raise RuntimeError(f"Error checking match compatibility: {e}")
