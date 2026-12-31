"""Base SQLite : création et accès en LECTURE SEULE."""
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent
DB = HERE / "research.db"

def create_db():
    DB.unlink(missing_ok=True)
    c = sqlite3.connect(DB)
    c.executescript((HERE / "schema.sql").read_text() + (HERE / "seed.sql").read_text())
    c.commit(); c.close()

def run_sql(query: str) -> str:
    if not query.strip().lower().startswith(("select", "with")):
        return "ERREUR : seules les requêtes SELECT sont autorisées."
    if not DB.exists():
        create_db()
    c = sqlite3.connect(f"{DB.resolve().as_uri()}?mode=ro", uri=True)
    try:
        cur = c.execute(query)
        rows = cur.fetchmany(30)
        if not rows:
            return "AUCUN_RESULTAT : reformule la requête."
        return str([dict(zip([d[0] for d in cur.description], r)) for r in rows])
    except (sqlite3.Error, sqlite3.Warning) as e:
        return f"ERREUR SQL : {e}. Corrige la requête."
    finally:
        c.close()

if __name__ == "__main__":
    create_db(); print("Base créée :", DB)
