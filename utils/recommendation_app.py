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
    page_title= "👕 Clothing Recommendation Bot",
    layout="centered",
    initial_sidebar_state="expanded")

st.markdown("""
<style>
div.stButton > button {
    width: 100%;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    font-weight: 600;
    trasition: all 0.15s;
}
</style>            
""", unsafe_allow_html= True)

#----------------------------------------------------------------
#Session State Initialization
#----------------------------------------------------------------
def init_session_state():
    """Initialize session state defaults."""
    defaults = {
        'messages':[],
        'current_article': None,
        'current_recs': None,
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
                        st.caption(str(item['productDisplayName'])[:40])
                    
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
                    
                    if 'match_reason' in item and item['match_reason']:
                        st.caption(f"Why: {item['match_reason']}")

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
    st.image("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQetvV1iBIKuVJ5dMxTqZbqL9MNsbOde9Y1LnDo3JAXKQ&s=10", width= 120)
    st.markdown("## 👕 Clothing Recommendation Bot")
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
        st.caption("💡 **How to use:** Enter a product ID from the catalog")
        st.caption("📊 **Example IDs:** Any ID from sample_styles_with_embeddings.csv")

#----------------------------------------------------------------
#Main Title
#----------------------------------------------------------------
st.title("👕 Clothing Recommendation Bot")
st.markdown("""
**Example:** Try prompts like:
            
- Show Similar products for 49783
- Find Cheaper alternatives for 10000
- Recommend matching items for article 10000 with color options
""")

example_col1, example_col2, example_col3 = st.columns(3)
example_prompts = [
    "Show Similar products for 49783",
    "Find Cheaper alternatives for 10000",
    "Recommend matching items for article 10000 with color options"
]

for col, example_prompt in zip(
    [example_col1, example_col2, example_col3],
    example_prompts
):
    with col:
        if st.button(
            example_prompt,
            key=f"example_prompt_{example_prompt}",
            use_container_width=True
        ):
            st.session_state.chat_prompt = example_prompt
            st.session_state.chat_prompt_input = example_prompt

#----------------------------------------------------------------
#Load Data
#----------------------------------------------------------------
styles_df = load_data()
if styles_df is None or styles_df.empty:
    st.error("❌ Failed to load product database. Check configuration.")
    st.stop()

st.session_state.styles_df = styles_df

if "chat_prompt" not in st.session_state:
    st.session_state.chat_prompt = ""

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
    if not article_id:
        response = "I could not find a valid article ID in your prompt. Try something like: Show Similar products for 10000"
        st.session_state.messages.append({"role":"assistant", "content": response})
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

chat_col1, chat_col2 = st.columns([5,1])
with chat_col1:
    user_input = st.text_input(
        "Ask for recommendations",
        placeholder= "Show Similar products for 10000",
        label_visibility= "collapsed",
        key = "chat_prompt_input",
    )

with chat_col2:
    send_clicked = st.button("Send", use_container_width=True, type = "primary")

if send_clicked:
    st.session_state.chat_prompt = user_input
    process_prompt(user_input)

#----------------------------------------------------------------
#Filtering Options (show after first recommendaation)
#----------------------------------------------------------------
if st.session_state.current_recs and st.session_state.current_article is not None:
    st.markdown("---")
    st.markdown("### 📁 Filter and Refine")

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
