"""Les outils : Documents, SQL (via MCP), Web, Graphique."""
import os, sys
from langchain_core.tools import tool
from rag_pipeline import retrieve, MIN_SCORE

CHARTS = []

@tool
def search_documents(query: str) -> str:
    """Cherche dans les articles Transformer, RAG et Sentence-BERT (requête en anglais de préférence)."""
    hits = [c for c in retrieve(query) if c["score"] >= MIN_SCORE]
    if not hits:
        return "AUCUN_RESULTAT : reformule la requête."
    return "\n\n".join(f"[{c['metadata']['source']}, p.{c['metadata']['page']}] {c['text']}" for c in hits)

@tool
def web_search(query: str) -> str:
    """Recherche Web pour les informations récentes ou externes aux articles. Retourne les URL."""
    from ddgs import DDGS
    res = list(DDGS().text(query, max_results=4))
    return "\n".join(f"- {r['title']} | {r['href']} | {r['body'][:300]}" for r in res) or "AUCUN_RESULTAT"

@tool
def make_chart(title: str, labels: list[str], values: list[float]) -> str:
    """Affiche un graphique en barres à partir de valeurs déjà obtenues."""
    if len(labels) != len(values):
        return "ERREUR : labels et values doivent avoir la même taille."
    CHARTS.append({"title": title, "data": dict(zip(labels, values))})
    return "Graphique affiché."

async def get_sql_tools():
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient({"db": {"command": sys.executable, "args": ["mcp_server.py"], "transport": "stdio", "env": dict(os.environ)}})
    return await client.get_tools()
