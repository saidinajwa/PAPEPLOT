# PaperPilot — Agentic RAG multi-sources

Sources : documents (Chroma), SQL (SQLite, 3 tables liées, lecture seule), Web (DuckDuckGo).
Architectures : Single Agent et Multi-Agent (orchestrateur + Documents, SQL, Web, Analyste). Outil SQL exposé via MCP.

## Installation (Python 3.10 à 3.12)
    python -m venv venv
    venv\Scripts\activate          # Linux/Mac : source venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env         # Linux/Mac : cp ; puis mettre la clé Groq
    python ingest.py
    python -m db.sql_tool
    streamlit run app.py
    python evaluate.py             # evaluation.csv / .md / .png

## Évaluation courte (quota gratuit)
    python evaluate.py rapide

## Rapport
rapport/Rapport_PaperPilot.pdf
