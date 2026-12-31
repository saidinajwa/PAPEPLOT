import asyncio, uuid
import streamlit as st
from agent import graph
from agent.tools import CHARTS

st.set_page_config(page_title="PaperPilot", page_icon="🧭", layout="wide")
st.title("🧭 PaperPilot — Agentic RAG multi-sources")
ss = st.session_state
ss.setdefault("history", []); ss.setdefault("thread", str(uuid.uuid4()))
with st.sidebar:
    mode = st.radio("Architecture", ["single", "multi"], format_func=lambda m: "Single Agent" if m == "single" else "Multi-Agent")
    if st.button("Nouvelle conversation") or ss.get("mode", mode) != mode:
        ss.history, ss.thread = [], str(uuid.uuid4())
    ss.mode = mode
    st.markdown("**Exemples**\n- Quel BLEU obtient le Transformer big ?\n- Compare RAG-Token, RAG-Sequence et DPR avec un graphique\n- Explique l'attention, donne le BLEU et les nouveautés sur le Web")

ICONS = {"search_documents": "📄 Documents", "agent_documents": "📄 Documents", "sql_query": "🗄️ SQL",
         "agent_sql": "🗄️ SQL", "web_search": "🌐 Web", "agent_web": "🌐 Web"}

def show(h):
    st.chat_message("user").write(h["q"])
    with st.chat_message("assistant"):
        st.write(h["a"])
        used = sorted({v for e in h["trace"] if e["type"] == "action" for k, v in ICONS.items() if e["text"].startswith(k + "(")})
        st.caption(f"{' · '.join(used)}  |  {h['stats']['calls']} appels LLM · {h['stats']['in']}+{h['stats']['out']} tokens")
        for c in h["charts"]:
            st.caption(c["title"]); st.bar_chart(c["data"])
        with st.expander("Trace : actions, observations, sources"):
            for e in h["trace"]:
                st.markdown(f"**{e['agent']}** · {e['type']}"); st.code(e["text"], language=None, wrap_lines=True)

for h in ss.history:
    show(h)
if q := st.chat_input("Posez votre question..."):
    box = st.status("Les agents travaillent...", expanded=True)
    graph.HOOK["fn"] = lambda e: box.write(f"**{e['agent']}** · {e['type']} : {e['text'][:150]}")
    try:
        a = asyncio.run(graph.ask(q, mode, ss.thread))
        ss.history.append({"q": q, "a": a, "trace": list(graph.TRACE), "stats": dict(graph.STATS), "charts": list(CHARTS)})
        box.update(label="Terminé", state="complete", expanded=False)
        show(ss.history[-1])
    except Exception as e:
        st.error(f"Erreur : {e}")
