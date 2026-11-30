"""Knowledge Base page: search the RAG index and inspect the retrieved sources."""
from __future__ import annotations

import streamlit as st

from src.ui.components import (
    esc, no_source_state, page_header, relevance_label, relevance_of, render_sources, section_header, typing_indicator_html,
)

EXAMPLES = ["What is an emergency fund?", "How does the 50/30/20 rule work?", "How do I build a budget?", "What is compound interest?"]


@st.cache_data(show_spinner=False)
def _topics() -> list[str]:
    from src.rag_engine import load_markdown_documents
    seen: list[str] = []
    for chunk in load_markdown_documents():
        if chunk.section and chunk.section not in seen and chunk.section != "General":
            seen.append(chunk.section)
    return seen


def _set_query(text: str) -> None:
    st.session_state["kb_query"] = text
    st.session_state["kb_run"] = text


def _submit() -> None:
    st.session_state["kb_run"] = st.session_state.get("kb_query", "").strip()


def render() -> None:
    page_header("Knowledge Base", "Search the finance knowledge base and see exactly which passages support an answer.",
                kicker="FINLYTIC AI • RETRIEVAL (RAG)", chip="CITED SOURCES")
    try:
        topics = _topics()
    except Exception:
        topics = []

    with st.form("kb_form"):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        c1.text_input("Search the knowledge base", key="kb_query", placeholder="e.g. How much should I keep in an emergency fund?")
        c2.form_submit_button("🔎 Search", width="stretch", type="primary", on_click=_submit)

    with st.expander("⚙️ Retrieval settings"):
        s1, s2 = st.columns(2)
        method = s1.selectbox("Ranking method", ["hybrid", "bm25", "dense"], key="kb_method",
                              format_func=lambda m: {"hybrid": "Hybrid (recommended)", "bm25": "Keyword (BM25)", "dense": "Semantic / TF-IDF"}[m])
        top_k = s2.slider("Passages to retrieve", 1, 6, 3, key="kb_topk")

    st.caption("Try:")
    cols = st.columns(len(EXAMPLES), gap="small")
    for i, text in enumerate(EXAMPLES):
        cols[i].button(text, key=f"kb_ex_{i}", on_click=_set_query, args=(text,), width="stretch")

    query = st.session_state.get("kb_run", "")
    if not query:
        if topics:
            section_header("📖 Topics covered", "Ask about any of these — or something related.")
            st.markdown('<div class="topic-row" style="justify-content:flex-start">' + "".join(f'<span class="pill info">{esc(t)}</span>' for t in topics) + "</div>",
                        unsafe_allow_html=True)
        return

    slot = st.empty()
    slot.markdown(typing_indicator_html("Retrieving relevant passages"), unsafe_allow_html=True)
    try:
        from src.rag_engine import get_retriever, retrieve_chunks
        results = retrieve_chunks(query, top_k=top_k, method=method)
        mode = get_retriever().retrieval_mode
    except Exception as exc:
        slot.empty()
        st.error(f"Retrieval is unavailable right now: {exc}")
        return
    slot.empty()

    if not results:
        no_source_state(query, topics)
        return

    passages = [{"cite": n, **r} for n, r in enumerate(results, start=1)]
    best_label, best_kind = relevance_label(max(relevance_of(p) or 0 for p in passages))
    section_header(f"📚 {len(passages)} relevant passage{'s' if len(passages) != 1 else ''} found",
                   f"Best match: {best_label.lower()} · retrieval mode: {mode.replace('_', ' ')}. Cite a passage in your notes as [n].")
    render_sources(passages, "kb")
    with st.expander("🔬 Scoring details"):
        st.dataframe(
            [{"Cite": p["cite"], "Section": p["section"], "Source": p["source"], "Keyword score": round(p["bm25_score"], 3),
              "Semantic score": round(p["dense_score"], 3), "Fused rank score": round(p["fused_score"], 4)} for p in passages],
            width="stretch", hide_index=True)
