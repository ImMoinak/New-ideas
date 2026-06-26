"""Streamlit UI- recommendation engine

Interactive chatbot for product recommendations using article IDs and embeddings.
"""
import logging
import re
import streamlit as st
from pathlib import Path
import pandas as pd
from PIL import Image as PILImage

from config import validate_data_files, load_image_path, load_styles_df
from embedding_utils import find_matching_items_with_rag
from recommendation_engine import RecommendationEngine
from shopping_intent import (
    extract_shopping_intent,
    build_search_descriptions
)

import tempfile
import os



#----------------------------------------------------------------
#Logging Setup
#----------------------------------------------------------------
logging.basicConfig(
    level  = logging.INFO,
    format="%(asctime)s %(name)-22s %(levelname)-7s %(message)s"
)
logger = logging.getLogger(__name__)

#----------------------------------------------------------------
#Page Configuration
#----------------------------------------------------------------
st.set_page_config(
    page_title="RetailNext Fashion Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

/* --------------------------------------------------
   Global Theme
-------------------------------------------------- */

.stApp {
    background-color: #060B14;
    color: white;
}

/* Main content width */
.block-container {
    max-width: 1400px;
    padding-top: 1rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0D1523;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Buttons */
div.stButton > button {

    width: 100%;
    border-radius: 14px;
    padding: 0.55rem 0.9rem;

    font-weight: 600;
    color: white;

    border: none;

    background: linear-gradient(
        135deg,
        #2563EB 0%,
        #FF7A3D 100%
    );

    transition: all 0.25s ease;
}

div.stButton > button:hover {

    transform: translateY(-1px);

    background: linear-gradient(
        135deg,
        #3B82F6 0%,
        #FF9654 100%
    );

    box-shadow:
        0 4px 12px rgba(37,99,235,0.25),
        0 4px 12px rgba(255,122,61,0.25);
}

/* Text input */
div[data-baseweb="input"] input {
    border-radius: 12px !important;
}

/* Upload area */
[data-testid="stFileUploader"] {
    border: 1px dashed rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 1rem;
    background: #111827;
}

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111827;
    border-radius: 16px;
}

/* Remove Streamlit top spacing */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Better typography */
h1, h2, h3 {
    color: white;
}

p {
    color: #C5C5C5;
}

</style>
""", unsafe_allow_html=True)

#----------------------------------------------------------------
#Hero Section
#----------------------------------------------------------------

LOGO_PATH = Path(__file__).parent / "retailnext_logo.png"

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.image(
        str(LOGO_PATH),
        width=450
    )

st.markdown(
    """
    <h1 style='text-align:center; margin-bottom:0;'>
        RetailNext Fashion Assistant
    </h1>

    <p style='text-align:center; color:#A3A3A3; font-size:18px;'>
        Tell us your style, occasion, or outfit needs, and let AI find the perfect match
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <hr style="
        border: none;
        height: 1px;
        background: rgba(255,255,255,0.08);
        margin-top: 20px;
        margin-bottom: 25px;
    ">
    """,
    unsafe_allow_html=True
)

#----------------------------------------------------------------
# Search Bar
#----------------------------------------------------------------

chat_col1, chat_col2 = st.columns([5,1])

with chat_col1:
    user_input = st.text_input(
        "",
        placeholder="Describe what you're looking for...",
        label_visibility="collapsed",
        key="chat_prompt_input"
    )

with chat_col2:
    send_clicked = st.button(
        "Search",
        use_container_width=True,
        type="primary"
    )


#----------------------------------------------------------------
#Session State Initialization
#----------------------------------------------------------------
def init_session_state():
    """Initialize session state defaults."""
    defaults = {
        'messages':[],
        'current_article': None,
        'current_recs': None,
        'current_analysis': None,
        'current_outfit': None,
        'journey': None,
        'similarity_threshold': 0.6,
        'reco_k': 6,
        'engine': None,
        'styles_df': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

#----------------------------------------------------------------
#Load Data
#----------------------------------------------------------------
@st.cache_resource
def load_data():
    
    """Load styles dataframe with embeddings."""
    try:
        validate_data_files()
        df = load_styles_df(with_embeddings=True)
        return df
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        return None

@st.cache_resource
def load_engine():
    """Load recommendation engine."""
    try:
        return RecommendationEngine()
    except Exception as e:
        st.error(f"Failed to initialize recommendation engine: {e}")
        return None

#----------------------------------------------------------------
#Utility Functions
#----------------------------------------------------------------
def get_article_by_id(article_id:str, df:pd.DataFrame):
    """Get article from dataframe by ID."""
    try:
        matches = df[df['id'].astype(str) == str(article_id)]
        if matches.empty:
            return None
        return matches.iloc[0]
    except Exception as e:
        logger.error(f"Error getting article: {e}")
        return None

def parse_article_id(prompt:str, df:pd.DataFrame):
    """Exact article ID from prompt and fall back to first valid ID in text"""
    prompt = str(prompt)
    article_id = None

    match = re.search(r"\b\d{3,}\b", prompt)
    if match:
        candidate = match.group(0)
        if not df[df['id'].astype(str) == candidate].empty:
            article_id = candidate
    
    return article_id

def is_conversational_query(prompt: str, df: pd.DataFrame):
    """
    Returns True when the user is asking in natural language
    and not referencing a catalog article ID.
    """

    article_id = parse_article_id(prompt, df)

    return article_id is None

def build_item_descriptions(article: pd.Series, prompt:str):
    """Build notebook-style item descriptions for retrival."""
    descriptions = []

    primary_name = article.get('productDisplayName')
    if primary_name and not pd.isna(primary_name):
        descriptions.append(str(primary_name))
    
    article_type = str(article.get('articleType','')).strip()
    color = str(article.get('color','')).strip()
    material = str(article.get('material','')).strip()
    gender = str(article.get('gender','')).strip()

    variants = [
        f"{color} {article_type} {material}".strip(),
        f"{article_type} for {gender}".strip(),
        f"{color} {article_type}".strip(),
    ]

    for variant in variants:
        if variant and variant not in descriptions:
            descriptions.append(variant)
    
    prompt_lower = str(prompt).lower()
    if "cheaper" in prompt_lower:
        descriptions.append(f"budget {article_type}".strip())
    if "color" in prompt_lower:
        descriptions.append(f"{color} tone {article_type}".strip())
    
    return descriptions

def _first_present_value(row:pd.Series, field_names):
    """Return the first non-empty value from a list of candidate field names."""
    for field_name in field_names:
        if field_name in row.index and pd.notna(row[field_name]) and str(row[field_name]).strip():
            return str(row[field_name]).strip()
    return ""

def build_match_reason(article: pd.Series, item: pd.Series, prompt:str) -> str:
    """Build a short explanation for why a recommendation was returned."""
    reasons = []

    article_gender = _first_present_value(article,["gender"])
    item_gender = _first_present_value(item,["gender"])
    if article_gender and item_gender and article_gender == item_gender:
        reasons.append(f"same gender focus ({article_gender})")
    elif item_gender == "Unisex":
        reasons.append("unisex fit")
    
    article_colour  = _first_present_value(article, ["baseColour", "color","colour"])
    item_colour  = _first_present_value(item, ["baseColour", "color","colour"])
    if article_colour and item_colour and article_colour.lower() == item_colour.lower():
        reasons.append(f"matching colour ({article_colour})")

    article_usage = _first_present_value(article, ["usage"])
    item_usage = _first_present_value(item, ["usage"])
    if article_usage and item_usage and article_usage.lower() == item_usage.lower():
        reasons.append(f"same usage ({article_usage})")
    
    article_season = _first_present_value(article, ["season"])
    item_season = _first_present_value(item, ["season"])
    if article_season and item_season and article_season.lower() == item_season.lower():
        reasons.append(f"same season ({article_season})")

    article_category = _first_present_value(article, ["masterCategory", "subCategory", "articleType"])
    item_category = _first_present_value(item, ["masterCategory", "subCategory", "articleType"])
    if article_category and item_category and article_category.lower() == item_category.lower():
        reasons.append(f"aligned category ({item_category})")
    
    score = float(item.get("match_score",0.0))
    if score >=0.8:
        reasons.append("very strong semantic similarity")
    elif score >=0.6:
        reasons.append("strong semantic similarity")
    else:
        reasons.append("moderate semantic similarity")
    
    prompt_lower = str(prompt).lower()
    if "cheaper" in prompt_lower and 'price' in item.index:
        reasons.append("selected with cheaper-alternative intent")
    elif "color" in prompt_lower:
        reasons.append("prompt asked for colour-based suggestions")
    
    return "; ".join(reasons[:3])

def recommed_similar(article: pd.Series,df: pd.DataFrame, prompt: str, k:int = 6, threshold: float =0.6):
    """Find Similar items using notebook-style RAG flow."""
    try:
        item_descs = build_item_descriptions(article,prompt)

        #Filter by gender and exclude same category, notebook flow.
        filtered_df = df[df["gender"].isin([article.get('gender',''), "Unisex"])]
        filtered_df = filtered_df[filtered_df['articleType']!= article.get("articleType",'')]
        filtered_df = filtered_df[filtered_df['id'].astype(str) != str(article['id'])]

        if filtered_df.empty:
            return []
        #Find matching items using all candidate descriptions.
        matching = find_matching_items_with_rag(filtered_df, item_descs, threshold= threshold, top_k=k)

        #Dedup by article and keep best score article.
        best_by_id = {}
        for item in matching:
            item_id = str(item.get("id"))
            item_score = float(item.get("match_score", 0.0))
            current_best = best_by_id.get(item_id)
            if current_best is None or item_score > float(current_best.get('match_score',0.0)):
                item = item.copy()
                item['match_reason'] = build_match_reason(article, item, prompt)
                best_by_id[item_id] = item
        
        #Recommndation cap after combining all descriptions.
        ranked_items = sorted(
            best_by_id.values(),
            key= lambda row: float(row.get("match_score", 0.0)),
            reverse= True
        )
        return ranked_items[:k]
    except Exception as e:
        logger.error(f"Error in recommendation: {e}")
        return []

def build_outfit_candidates(article: pd.Series,
                            df: pd.DataFrame):

    """
    Build outfit recommendations around a product.
    """

    try:

        gender = article.get("gender", "")

        outfit = {}
        working_df = df.copy()

        # Keep same gender / unisex items
        if gender:
            working_df = working_df[
                working_df["gender"].isin(
                    [gender, "Unisex"]
                )
            ]
        # Exclude same item
        working_df = working_df[
            working_df["id"].astype(str) != str(article["id"])
        ]

        outfit_groups = {

        "bottomwear": [
            "Jeans",
            "Shorts",
            "Trousers",
            "Track Pants",
            "Leggings",
            "Capris",
            "Patiala",
            "Churidar",
            "Rain Trousers"
        ],

        "outerwear": [
            "Jackets",
            "Sweatshirts",
            "Sweaters"
        ],

        "footwear": [
            "Casual Shoes",
            "Sports Shoes",
            "Formal Shoes",
            "Heels",
            "Sandals",
            "Flats",
            "Flip Flops"
        ],

        "accessories": [
            "Ties"
        ]
    }

        anchor_usage = article.get("usage", "")
        anchor_season = article.get("season", "")
        anchor_colour = article.get("baseColour", "")
        
        colour_map = {
            "Grey Melange": ["Grey Melange", "Grey", "Black", "White"],
            "Grey": ["Grey", "Black", "White"],
            "Black": ["Black", "Grey", "White"],
            "White": ["White", "Black", "Grey", "Blue"],
            "Blue": ["Blue", "Navy Blue", "White", "Grey"],
            "Navy Blue": ["Navy Blue", "Blue", "White", "Grey"]
        }

        for section, categories in outfit_groups.items():

            candidates = working_df[
                working_df["articleType"].isin(categories)
        ].copy()

        # Prefer same usage
            if (
                anchor_usage
                and "usage" in candidates.columns
            ):
                usage_matches = candidates[
                    candidates["usage"] == anchor_usage
                ]

                if not usage_matches.empty:
                    candidates = usage_matches
            
            # Prefer same season
            if (
                anchor_season
                and "season" in candidates.columns
            ):
                season_matches = candidates[
                    candidates["season"] == anchor_season
                ]

                if not season_matches.empty:
                    candidates = season_matches

            if (
                anchor_colour
                and "baseColour" in candidates.columns
                and anchor_colour in colour_map
            ):

                colour_matches = candidates[
                    candidates["baseColour"].isin(
                        colour_map[anchor_colour]
                    )
                ]

                if not colour_matches.empty:
                    candidates = colour_matches


            
            
            if candidates.empty:
                outfit[section] = []
                continue

            outfit[section] = (
                candidates
                .head(3)
                .to_dict("records")
            )

        return outfit

    except Exception as e:

        logger.error(
            f"Outfit builder failed: {e}"
    )

        return {}        

def render_product_cards(items, items_per_row: int =3):
    """Render producr cards in a grid."""
    if not items:
        st.info("No items to display")
        return
    for i in range(0, len(items), items_per_row):
        cols = st.columns(items_per_row)
        row_items = items[i:i+ items_per_row]

        for col,item in zip(cols, row_items):
            with col:
                with st.container(border=True):
                    #load image
                    try:
                        image_path = load_image_path(str(item['id']))
                        img = PILImage.open(image_path)
                        st.image(img, use_container_width= True)
                    except Exception:
                        st.markdown(
                            "<div style='height:160px;backfround:#f0f0f0;display:flex;"
                            "align-items:center;justify-content:center;border-radius:8-px;'>"
                            "<span style = 'fornt-size:2rem;'>👟</span></div>",
                            unsafe_allow_html= True
                        )
                    
                    #Article ID
                    st.markdown(f"**#{item['id']}**")

                    #Name (truncated)
                    if 'productDisplayName' in item:
                        st.caption(str(item['productDisplayName'])[:70])
                    
                    #pricing and rating
                    col1, col2 = st.columns(2)
                    with col1:
                        if 'price' in item:
                            st.markdown(f"**${int(item['price']):,}**")
                    with col2:
                        if 'rating' in item and item['rating'] >0:
                            st.caption(f"⭐️ {item['rating']:.1f}")
                    
                    #details
                    details = []
                    if 'color' in item:
                        details.append(f"🎨 {str(item['color']).title()}")
                    if 'material' in item:
                        details.append(f"📦 {str(item['material']).title()}")
                    
                    if details:
                        st.caption(" | ".join(details))
                    
                    #Match score
                    if 'match_score' in item:
                        score= item['match_score']
                        if score >=0.7:
                            st.caption(f"🟢 Strong match ({score:.0%})")
                        elif score >=0.5:
                            st.caption(f"🟡 Good match ({score:.0%})")
                        else:
                            st.caption(f"🟠 Fair match ({score:.0%})")
                    

def render_found_article(article: pd.Series):
    """Render the selected product with its image and csv fields."""
    st.markdown('### 📦 Found product')
    with st.container(border= True):
        left_col, right_col = st.columns([1,2])
        with left_col:
            try:
                image_path = load_image_path(str(article['id']))
                img = PILImage.open(image_path)
                st.image(img, use_container_width=True)
            except Exception:
                st.markdown(
                    "<div style='height:160px;backfround:#f0f0f0;display:flex;"
                    "align-items:center;justify-content:center;border-radius:8-px;'>"
                    "<span style = 'fornt-size:2rem;'>👟</span></div>",
                    unsafe_allow_html= True
        )
        
        with right_col:
            st.markdown(f"**#{article['id']}**")
            st.caption(str(article.get('productDisplayName','N/A')))
        
            preferred_fields = [
                ('gender','Gender'),
                ('masterCategory', 'Master Category'),
                ('subCategory', 'Sub Category'),
                ('articleType', 'Article Type'),
                ('baseColour','Base Colour'),
                ('season', 'Season'),
                ('year', 'Year'),
                ('usage', 'Usage')
            ]

            #Keep any exra field that exists in the row, incluing older columns if present.
            extra_fields = []
            for column_name in article.index:
                if column_name in {'id', 'productDisplayName', 'embeddings'}:
                    continue
                if column_name not in [field[0] for field in preferred_fields]:
                    extra_fields.append((column_name, column_name.replace('_',' ').title()))
            
            display_fields = preferred_fields + extra_fields
            for column_name, label in display_fields:
                if column_name in article.index and pd.notna(article[column_name]):
                    st.markdown(f"**{label}:** {article[column_name]}")
            
            if 'price' in article.index and pd.notna(article.get('price')):
                st.markdown(f"**Price:** ${int(article['price']):,}")
            if 'rating' in article.index and pd.notna(article.get('rating')):
                st.markdown(f"**Rating:** ⭐️{float(article['rating']):,}")
            
#----------------------------------------------------------------
#Sidebar
#----------------------------------------------------------------
with st.sidebar:

    left, center, right = st.columns([1, 2, 1])

    with center:
        st.image(
            str(LOGO_PATH),
            use_container_width=True
        )

    st.markdown(
        """
        <h2 style='text-align:center; margin-top:-8px;'>
            RetailNext
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    if st.button("🔄 New Conversation", use_container_width= True, type= "primary"):
        for k in list(st.session_state.keys()):
            if k not in ["styles_df"]:
                del st.session_state[k]
        st.rerun()
    st.caption("Clear chat & start fresh")
    st.markdown("---")

    #Settings
    with st.expander("⚙️ Settings"):
        st.session_state.similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.05,
            max_value = 0.90,
            value = 0.6,
            step=0.01,
            help = "Higher = stricter matching"
        )

        st.session_state.reco_k = st.slider(
            "Number of Recommendations",
            min_value=3,
            max_value=12,
            value=6,
            step = 1
        )

        st.markdown("---")
        st.caption("💡 **How to use:** Search using natural language or upload an image")

#----------------------------------------------------------------
#Main Title
#----------------------------------------------------------------

st.markdown(
    """
    <div style="
        margin-top:25px;
        margin-bottom:25px;
        border-top:1px solid rgba(255,255,255,0.08);
    ">
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("""
<div style='text-align:center; margin-top:20px; margin-bottom:10px;'>
    <h3>Try These Searches</h3>
</div>
""", unsafe_allow_html=True)

chip_cols = st.columns(5)

popular_searches = [
    "Client Meeting",
    "Business Casual",
    "Beach Vacation",
    "Gym Outfit",
    "Wedding Guest"
]

for col, search in zip(chip_cols, popular_searches):

    with col:

        if st.button(
            search,
            key=f"chip_{search}",
            use_container_width=True
        ):
            st.session_state.chat_prompt = search
            st.session_state.chat_prompt_input = search

# Load Data

styles_df = load_data()
engine = load_engine()

if styles_df is None or styles_df.empty:
    st.error("❌ Failed to load product database. Check configuration.")
    st.stop()

st.session_state.styles_df = styles_df


if "chat_prompt" not in st.session_state:
    st.session_state.chat_prompt = ""

# ----------------------------------------------------------------
# Image Upload Recommendation Mode
# ----------------------------------------------------------------

st.markdown("---")

st.subheader("📸 Shop by Image")

uploaded_file = st.file_uploader(
    "Upload a photo and discover similar products from our catalog",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None and engine is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button(
        "🛍️ Shop This Look",
        key="analyze_uploaded_image",
        use_container_width=True
    ):

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".jpg"
            ) as tmp_file:

                tmp_file.write(uploaded_file.getvalue())
                temp_image_path = tmp_file.name

            with st.spinner("Analyzing outfit and finding recommendations..."):

                results = engine.analyze_and_recommend(
                    temp_image_path,
                    max_results=st.session_state.reco_k,
                    similarity_threshold=st.session_state.similarity_threshold
                )

            try:
                if os.path.exists(temp_image_path):
                    os.remove(temp_image_path)
            except Exception:
                pass
            
            analysis = results.get("analysis")
            recommendations = results.get("recommendations", [])

            detected_category = analysis.get("category", "")
            detected_gender = analysis.get("gender", "")

            st.session_state.current_analysis = analysis
            st.session_state.current_recs = recommendations
            st.session_state.current_article = None

            if analysis:

                st.markdown("### 🧠 GPT Analysis")

                st.markdown(
                    f"**Detected Category:** {analysis.get('category', 'Unknown')}"
                )

                st.markdown(
                    f"**Detected Gender:** {analysis.get('gender', 'Unknown')}"
                )

                suggested_items = analysis.get("items", [])

                if suggested_items:

                    st.markdown(
                        "**Suggested Complementary Items:**"
                    )

                    for item in suggested_items:
                        st.markdown(f"- {item}")

            if recommendations:

                st.markdown("### 👔 Complete Outfit Recommendations")

                seed_product = recommendations[0]

                outfit = build_outfit_candidates(
                    pd.Series(seed_product),
                    styles_df
                )


                if outfit.get("bottomwear"):
                    st.markdown("#### 👖 Bottomwear")
                    render_product_cards(
                        outfit["bottomwear"],
                        items_per_row=3
                    )

                if outfit.get("footwear"):
                    st.markdown("#### 👟 Footwear")
                    render_product_cards(
                        outfit["footwear"],
                        items_per_row=3
                    )
                
                if outfit.get("outerwear"):
                    st.markdown("#### 🧥 Outerwear")
                    render_product_cards(
                        outfit["outerwear"],
                        items_per_row=3
                    )

                if outfit.get("accessories"):
                    st.markdown("#### ⌚ Accessories")
                    render_product_cards(
                        outfit["accessories"],
                        items_per_row=3
                    )

            else:

                st.warning(
                    "No recommendations found. Try lowering the similarity threshold."
                )

        except Exception as e:

            st.error(
                f"Image analysis failed: {e}"
            )

#----------------------------------------------------------------
#Display Chat History
#----------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("cards"):
            render_product_cards(msg["cards"])

#-------------------------------------------------------------------
def process_prompt(prompt:str):
    """Process a natural-language prompt and append chat responses."""
    prompt = prompt.strip()
    if not prompt:
        return
    
    st.session_state.messages.append({
        "role":"user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)
    
    article_id = parse_article_id(prompt, styles_df)


# --------------------------------------------------
# Conversational Search Route
# --------------------------------------------------

    if is_conversational_query(prompt, styles_df):

        intent = extract_shopping_intent(prompt)
        search_descriptions = build_search_descriptions(intent)
        filtered_df = styles_df.copy()

# ----------------------------------
# Formality / Usage
# ----------------------------------

        if intent.formality:
            filtered_df = filtered_df[
                filtered_df["usage"] == intent.formality
            ]

# ----------------------------------
# Season
# ----------------------------------

        if intent.season:
            filtered_df = filtered_df[
                filtered_df["season"] == intent.season
            ]

# ----------------------------------
# Colour
# ----------------------------------

        if intent.colour:
            filtered_df = filtered_df[
                filtered_df["baseColour"].fillna("").str.lower()
                == intent.colour.lower()
            ]

# ----------------------------------
# Gender
# ----------------------------------

        if intent.gender:
            filtered_df = filtered_df[
                filtered_df["gender"].fillna("").str.lower()
                == intent.gender.lower()
            ]

# ----------------------------------
# Category
# ----------------------------------

        if intent.category:
            filtered_df = filtered_df[
                filtered_df["articleType"].fillna("").str.lower()
                == intent.category.lower()
            ]
# ----------------------------------
# No matching products after filters
# ----------------------------------

        if filtered_df.empty:

            with st.chat_message("assistant"):
                st.warning(
                    "No products matched the extracted filters."
                )

            return


        #st.write("Search Descriptions:", search_descriptions)
        #st.write("Filtered Products:", len(filtered_df))
        
        # ----------------------------------
# RAG Search
# ----------------------------------

        rag_results = find_matching_items_with_rag(
            filtered_df,
            search_descriptions,
            threshold=0.35,
            top_k=10
        )

# ----------------------------------
# Use RAG results if available
# Otherwise fall back to filters
# ----------------------------------

        if len(rag_results) > 0:

            products = [
                item.to_dict()
                for item in rag_results
            ]

            result_source = "Semantic Search"

        else:

            products = (
                filtered_df
                .head(st.session_state.reco_k)
                .to_dict("records")
            )

            result_source = "Catalog Filters"

# ----------------------------------
# Display
# ----------------------------------

        with st.chat_message("assistant"):

            #st.markdown(f"### Showing products matching: {intent.formality or 'general'}"
            #)

            st.success(
                f"Found {len(products)} matching products"
            )

            #st.caption(
                #f"Results via: {result_source}"
            #)

            render_product_cards(products)

        return

# --------------------------------------------------
# Existing Article-ID Route
# --------------------------------------------------

    if not article_id:

        response = (
            "I could not find a valid article ID "
            "in your prompt."
        )

        with st.chat_message("assistant"):
             st.markdown(response)

        return
    
    article = get_article_by_id(article_id, styles_df)
    if article is None:
        response = f"❌ Product **{article_id}** not found, Please check the ID and try again."
        st.session_state.messages.append({"role":"assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)
        return
    st.session_state.current_article = article

    intro = f"""
    ✨ **Found Product #{article['id']}**

    I am showing the image and full product details below, then I'll search for complementary items based on your prompt.
    """
    st.session_state.messages.append({"role": "assistant", "content": intro})

    with st.chat_message("assistant"):
        st.markdown(intro)
        render_found_article(article)
        with st.spinner("🔍 Searching for similar items..."):
            recs = recommed_similar(
                article,
                styles_df,
                prompt = prompt,
                k = st.session_state.reco_k,
                threshold= st.session_state.similarity_threshold,
            )
        
        if recs:
            st.session_state.current_recs = recs
            recs_msg = f"✅ **Found {len(recs)} recommendations!**"
            st.session_state.messages.append({"role":"assistant", "content": recs_msg, "cards": recs})
            st.markdown(recs_msg)
            render_product_cards(recs)
            logger.info("Found %s recommendations for product %s", len(recs), article_id)
        else:
            no_recs_msg = "❌ No similar items found with current settings. Try lowering the similarity threshold or using a different prompt."
            st.session_state.messages.append({"role":"assistant", "content": no_recs_msg})
            st.markdown(no_recs_msg)


if send_clicked:
    st.session_state.chat_prompt = user_input
    process_prompt(user_input)

#----------------------------------------------------------------
#Filtering Options (show after first recommendaation)
#----------------------------------------------------------------
if st.session_state.current_recs and st.session_state.current_article is not None:
    st.markdown("---")
    st.markdown("### 📁 Filter and Refine")

# ---------------------------------------------------
# TEMPORARY OUTFIT BUILDER TEST
# ---------------------------------------------------

    if st.button(
        "🪄 Curate My Perfect Outfit ",
        use_container_width=True
    ):

        outfit = build_outfit_candidates(
            st.session_state.current_article,
            styles_df
        )

        st.markdown("## 👔 Complete Outfit")

        if outfit.get("bottomwear"):
            st.markdown("### 👖 Bottomwear")
            render_product_cards(
                outfit["bottomwear"],
                items_per_row=3
            )

        if outfit.get("footwear"):
            st.markdown("### 👟 Footwear")
            render_product_cards(
                outfit["footwear"],
                items_per_row=3
            )

        if outfit.get("accessories"):
            st.markdown("### 🕶️ Accessories")
            render_product_cards(
                outfit["accessories"],
                items_per_row=3
            )
    
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("💰 Cheaper Options", use_container_width= True):
            base_price = st.session_state.current_article.get('price',0)
            cheaper = [r for r in st.session_state.current_recs if r.get('price',0) < base_price]
            if cheaper:
                with st.chat_message("assistant"):
                    st.markdown(f"**💰 Cheaper Options** ({len(cheaper)}) found")
                    render_product_cards(cheaper)
            else:
                with st.chat_message("assistant"):
                    st.markdown("No Cheaper option found.")
    
    with col2:
        if st.button("⭐️ Highest Rated", use_container_width= True):
            rated = sorted(
                st.session_state.current_recs,
                key = lambda x: x.get('rating', 0),
                reverse = True
            )[:6]
            with st.chat_message("assistant"):
                st.markdown(f"**⭐️ Highest Rated** ({len(rated)}) items")
                render_product_cards(rated)
    
    with col3:
        if st.button("🎨 Pick Colour", use_container_width= True):
            colors = sorted(set(str(r.get('color', 'Unknown')).title() for r in st.session_state.current_recs))
            if colors:
                selected_color = st.selectbox("Select color", colors)
                colored = [ r for r in st.session_state.current_recs  if str(r.get('color','')).lower() == selected_color.lower()]
                if colored:
                    with st.chat_message("assistant"):
                        st.markdown(f"**🎨 {selected_color} Items** ({len(colored)} found)")
                        render_product_cards(colored)
                else:
                    with st.chat_message("assistant"):
                        st.markdown(f"No {selected_color} items found.")
    with col4:
        if st.button("🔄 New Search", use_container_width= True):
            st.session_state.messages = []
            st.session_state.current_article = None
            st.session_state.current_recs = None
            st.rerun()
