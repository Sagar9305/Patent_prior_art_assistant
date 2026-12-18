# Patent Prior-Art and Novelty Screening Assistant

## Run
1. python -m venv venv, then activate it (Windows: venv\Scripts\activate)
2. pip install -r requirements.txt
3. Copy .env.example to .env and add keys (console.groq.com, serpapi.com)
4. streamlit run app.py

The first search downloads ChromaDB's embedding model, so it takes longer.

## Flow (LangGraph)
Idea Input -> Search -> Novelty Comparison -> Gap -> Report

## Sources
Google Patents (via SerpAPI), arXiv, Crossref. PatentsView is not used: its search API was paused in March 2026.

## Limits
Small keyword search; results can miss prior work. Not a legal opinion.
