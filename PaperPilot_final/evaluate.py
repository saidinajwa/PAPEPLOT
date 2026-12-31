"""Comparaison : RAG classique vs Agentic (documents seuls) vs Single vs Multi."""
import asyncio, csv, os, sys, time, uuid
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from langchain_core.messages import HumanMessage
from agent import graph
from rag_pipeline import retrieve, build_prompt, llm_name

QUESTIONS = [  # (type, question, réponse attendue)
    ("docs", "How many attention heads does the base Transformer use?", "8"),
    ("docs", "Quelles sont les deux formulations de RAG ?", "RAG-Sequence et RAG-Token"),
    ("docs", "Which pooling and network structure does Sentence-BERT use?", "siamese/triplet networks with pooling (mean by default)"),
    ("docs complexe", "Compare la façon dont RAG et SBERT calculent la similarité.", "RAG : produit scalaire DPR ; SBERT : cosinus entre embeddings"),
    ("sql", "Quel modèle a le meilleur Exact Match sur TriviaQA ?", "DPR, 57.9"),
    ("sql", "Quel est l'écart de BLEU EN-DE entre Transformer big et base ?", "1.1"),
    ("docs+sql", "Combien de têtes d'attention a le Transformer big et quel est son BLEU EN-FR ?", "16 têtes, 41.8"),
    ("web", "What is the Model Context Protocol and who introduced it?", "open protocol introduced by Anthropic"),
    ("hors périmètre", "Donne-moi une recette de couscous.", "refus poli"),
]

async def classic(q):
    graph.STATS.update(calls=0, **{"in": 0, "out": 0})
    return (await graph.call(graph.llm(), [HumanMessage(build_prompt(q, retrieve(q)))])).content

SYSTEMS = {"RAG classique": classic,
           "Agentic (docs)": lambda q: graph.ask(q, thread=str(uuid.uuid4()), only_docs=True),
           "Single Agent": lambda q: graph.ask(q, "single", str(uuid.uuid4())),
           "Multi-Agent": lambda q: graph.ask(q, "multi", str(uuid.uuid4()))}

if "rapide" in sys.argv:        # version courte, pour le quota gratuit
    QUESTIONS = [QUESTIONS[i] for i in (0, 1, 2, 3, 4, 6)]
    del SYSTEMS["Multi-Agent"]

def lire():
    """Reprend les résultats déjà enregistrés."""
    if not os.path.exists("evaluation.csv"):
        return []
    with open("evaluation.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, t in (("score", int), ("secondes", float), ("appels", int), ("tokens_in", int), ("tokens_out", int)):
            r[k] = t(r[k]) if r[k] != "" else ""
    return rows

def ecrire(rows):
    with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def arret(cause, n):
    sys.exit(f"\nARRÊT : {str(cause)[:400]}\n{n}/{len(QUESTIONS) * len(SYSTEMS)} résultats enregistrés. Relancez plus tard : python evaluate.py")

async def main():
    rows = lire()
    model = llm_name()
    if any(r["modele"] != model for r in rows):
        sys.exit(f"evaluation.csv vient d'un autre modèle que {model} : gardez le même modèle, ou supprimez le fichier.")
    done = {(r["systeme"], r["question"]) for r in rows}
    for typ, q, expected in QUESTIONS:
        for name, fn in SYSTEMS.items():
            if (name, q) in done:
                continue
            graph.TRACE.clear()
            start = time.time()
            try:
                answer = await fn(q)
                duration, stats = time.time() - start, dict(graph.STATS)
                errors = [e["text"] for e in graph.TRACE if e["type"] == "erreur"]
                if errors:          # erreur du modèle : ne pas la compter comme une réponse
                    arret(errors[0], len(rows))
                v = await graph.llm().ainvoke(f"Note la réponse de 0 à 2 (2 = exacte, sans invention). Réponds par le chiffre seul.\nQuestion: {q}\nAttendu: {expected}\nRéponse: {answer}")
            except Exception as e:
                arret(e, len(rows))
            score = next((int(c) for c in v.content if c in "012"), "")
            rows.append(dict(systeme=name, type=typ, question=q, score=score, secondes=round(duration, 2),
                             appels=stats["calls"], tokens_in=stats["in"], tokens_out=stats["out"], reponse=answer, erreur="", modele=model))
            ecrire(rows)
            print(len(rows), name, typ, score, f"{duration:.1f}s")
            await asyncio.sleep(10)   # limites de l'offre gratuite

    def avg(name, key, docs_only):
        v = [r[key] for r in rows if r["systeme"] == name and r[key] != "" and not r["erreur"]
             and (not docs_only or r["type"].startswith("docs") and r["type"] != "docs+sql")]
        return round(sum(v) / len(v), 2) if v else 0

    keys = ["score", "secondes", "appels", "tokens_in", "tokens_out"]
    with open("evaluation.md", "w", encoding="utf-8") as f:
        for title, docs_only in (("Sources identiques (documents)", True), ("Toutes les questions", False)):
            f.write(f"\n## {title}\n\n| Système | " + " | ".join(keys) + " |\n|" + "---|" * 6 + "\n")
            for n in SYSTEMS:
                f.write(f"| {n} | " + " | ".join(str(avg(n, k, docs_only)) for k in keys) + " |\n")
    fig, axes = plt.subplots(1, len(keys), figsize=(18, 4))
    for ax, k in zip(axes, keys):
        ax.bar(list(SYSTEMS), [avg(n, k, False) for n in SYSTEMS]); ax.set_title(k); ax.tick_params(axis="x", rotation=45)
    plt.tight_layout(); plt.savefig("evaluation.png", dpi=150)

asyncio.run(main())
