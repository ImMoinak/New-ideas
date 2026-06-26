# RetailNext: AI-Powered Fashion Shopping Assistant

An end-to-end multimodal retail intelligence platform built using **OpenAI GPT-4o**, **GPT-4o Mini**, **Embeddings**, and **Retrieval-Augmented Generation (RAG)** for personalized fashion discovery and outfit recommendations.

This project extends the OpenAI Clothing Matchmaker Cookbook by introducing a modular application architecture, conversational shopping, and complete outfit generation.

---

## Features

* 👕 Image-based fashion recommendations using GPT-4o Vision
* 💬 Conversational shopping assistant powered by GPT-4o Mini
* 🔍 Semantic product retrieval using OpenAI Embeddings
* 🧠 Retrieval-Augmented Generation (RAG) over a fashion catalog
* 👔 Complete outfit generation (bottomwear, footwear, outerwear, accessories)
* 🎨 Color-aware and usage-aware outfit curation
* 📱 Streamlit-based shopping experience

---

## Architecture

```
                Customer

          Image          Text
             │             │
             ▼             ▼
      GPT-4o Vision   GPT-4o Mini
             │             │
             └──────┬──────┘
                    ▼
        Structured Shopping Intent
                    ▼
         Catalog Filtering Layer
                    ▼
       OpenAI Embedding Generation
                    ▼
      Vector Similarity Retrieval
                    ▼
        Recommendation Engine
                    ▼
          Outfit Builder
                    ▼
             Streamlit UI
```

---

## Project Structure

```
utils/
│
├── recommendation_app.py
├── recommendation_engine.py
├── embedding_utils.py
├── image_analyzer.py
├── shopping_intent.py
├── config.py
└── __init__.py

runs/
└── run_recommendation.ipynb

examples/
└── data/
```

---

## Technologies

* OpenAI GPT-4o Vision
* OpenAI GPT-4o Mini
* OpenAI Embeddings
* Retrieval-Augmented Generation (RAG)
* Streamlit
* Python

---

## Running the Project

1. Clone the repository.

2. Install dependencies.

3. Create a `.env` file:

```text
OPENAI_API_KEY=your_api_key
```

4. Launch the application.

---

## Acknowledgements

This project is inspired by the OpenAI Clothing Matchmaker Cookbook and extends it with:

* Modular application architecture
* Conversational shopping assistant
* Complete outfit generation
* Enhanced recommendation workflows
* Streamlit-based customer experience
