"""Serveur MCP (bonus) : expose l'outil SQL."""
from mcp.server.fastmcp import FastMCP
from db.sql_tool import run_sql

mcp = FastMCP("research-db")

@mcp.tool()
def sql_query(query: str) -> str:
    """Requête SELECT (SQLite, lecture seule). Tables :
    papers(id,title,year,file) ; models(id,paper_id,name,params_millions) ;
    results(id,model_id,dataset,metric,value).
    datasets : 'WMT14 EN-DE','WMT14 EN-FR','Natural Questions','TriviaQA','STS benchmark'."""
    return run_sql(query)

if __name__ == "__main__":
    mcp.run()
