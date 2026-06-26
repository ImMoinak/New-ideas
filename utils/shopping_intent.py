# shopping_intent.py

from pydantic import BaseModel
from typing import Optional
from openai import OpenAI
import json
import os
from dotenv import load_dotenv


# ----------------------------------------------------
# Intent Schema
# ----------------------------------------------------

class ShoppingIntent(BaseModel):

    gender: Optional[str] = None
    occasion: Optional[str] = None
    style: Optional[str] = None
    category: Optional[str] = None
    colour: Optional[str] = None
    season: Optional[str] = None
    formality: Optional[str] = None
    original_query: Optional[str] = None


# ----------------------------------------------------
# OpenAI Client
# ----------------------------------------------------

# Load .env file
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


# ----------------------------------------------------
# Intent Extraction
# ----------------------------------------------------

def extract_shopping_intent(user_query: str) -> ShoppingIntent:

    system_prompt = """
You are a fashion shopping assistant.

Extract shopping intent from the user's query.

Return ONLY valid JSON.

Available catalog values:

Usage:
- Casual
- Ethnic
- Formal
- Smart Casual
- Sports

Seasons:
- Fall
- Spring
- Summer
- Winter

Common Article Types:
- Shirts
- Tshirts
- Jeans
- Trousers
- Shorts
- Casual Shoes
- Formal Shoes
- Sports Shoes
- Jackets
- Sweatshirts
- Dresses
- Tops
- Kurtas

Schema:

{
  "gender": null,
  "occasion": null,
  "style": null,
  "category": null,
  "colour": null,
  "season": null,
  "formality": null
}

Rules:

- "office friday" -> formality="Smart Casual"
- "office meeting" -> formality="Formal"
- "beach vacation" -> style="Casual", season="Summer"
- "gym" or "workout" -> formality="Sports"
- "wedding" or "festive" -> formality="Ethnic"
- category should match article types where possible
- colour should be a simple colour name

Return JSON only.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_query
            }
        ]
    )

    content = response.choices[0].message.content

    try:
        data = json.loads(content)
        data["original_query"] = user_query
        return ShoppingIntent(**data)

    except Exception:
        return ShoppingIntent()



def build_catalog_filters(intent):

    filters = {}

    if intent.gender:
        filters["gender"] = intent.gender

    if intent.colour:
        filters["baseColour"] = intent.colour.title()

    if intent.season:
        filters["season"] = intent.season.title()

    if intent.formality:

        if intent.formality.lower() == "formal":
            filters["usage"] = "Formal"

        elif intent.formality.lower() == "casual":
            filters["usage"] = "Casual"

    return filters

def build_search_descriptions(intent):

    descriptions = []

    if intent.original_query:
        descriptions.append(intent.original_query)

    if intent.category:
        descriptions.append(intent.category)

    if intent.formality and intent.category:
        descriptions.append(
            f"{intent.formality} {intent.category}"
        )

    if intent.formality:
        descriptions.append(
            f"{intent.formality} clothing"
        )

    if intent.occasion:
        descriptions.append(
            f"{intent.occasion} outfit"
        )

    if intent.style:
        descriptions.append(
            f"{intent.style} fashion"
        )

    if intent.colour and intent.category:
        descriptions.append(
            f"{intent.colour} {intent.category}"
        )

    if intent.season:
        descriptions.append(
            f"{intent.season} clothing"
        )

    # Remove duplicates
    descriptions = list(dict.fromkeys(descriptions))

    return descriptions

# ----------------------------------------------------
# Local Test
# ----------------------------------------------------

if __name__ == "__main__":

    query = "Show me formal blue shirts"

    intent = extract_shopping_intent(query)

    print(intent.model_dump())

    print(
        build_search_descriptions(intent)
    )
