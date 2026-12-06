import tempfile
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from langchain_community.vectorstores import FAISS

from ingest import build_vector_store
from rag import DEFAULT_MODEL, generate_grounded_answer

st.set_page_config(
    page_title="DocuMind AI · Grounded RAG Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global layout & typography */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 1050px;
    }

    /* Hide default Streamlit deploy/menu clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #0B0F19 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    /* Hero header card */
    .hero-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.16) 0%, rgba(14, 165, 233, 0.10) 100%);
        border: 1px solid rgba(99, 102, 241, 0.32);
        border-radius: 16px;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #A5B4FC;
        background: rgba(99, 102, 241, 0.18);
        border: 1px solid rgba(99, 102, 241, 0.35);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Status metric pills */
    .stat-card {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 1.25rem;
    }
    .stat-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.2rem;
    }
    .stat-value {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F1F5F9;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Source citation cards inside expander */
    .source-pill {
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-left: 3px solid #6366F1;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.65rem;
    }
    .source-header {
        font-size: 0.84rem;
        font-weight: 600;
        color: #C7D2FE;
        margin-bottom: 0.35rem;
    }
    .source-text {
        font-size: 0.82rem;
        color: #CBD5E1;
        line-height: 1.45;
    }

    /* Chat message container polish */
    [data-testid="stChatMessage"] {
        background: rgba(17, 24, 39, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
</style>
"""


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_doc_name" not in st.session_state:
        st.session_state.indexed_doc_name = None
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render styled source citation cards for an assistant response."""
    if not sources:
        return

    with st.expander(f"📎 Verified Sources ({len(sources)} chunks retrieved)"):
        for idx, src in enumerate(sources, start=1):
            source_name = src.get("source", "Document")
            page_num = src.get("page", "N/A")
            score = src.get("distance_score", "N/A")
            excerpt = src.get("excerpt", "").replace("<", "&lt;").replace(">", "&gt;")
            st.markdown(
                f"""
                <div class="source-pill">
                    <div class="source-header">#{idx} · {source_name} — Page {page_num} · L2 Distance: {score}</div>
                    <div class="source-text">{excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def process_uploaded_pdf(uploaded_file: Any, chunk_size: int = 800, chunk_overlap: int = 150) -> FAISS:
    """Save uploaded PDF to a temporary file and build an in-memory FAISS index."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = Path(tmp_file.name)

    try:
        return build_vector_store(
            pdf_path=tmp_path,
            display_name=uploaded_file.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def handle_question(
    question: str,
    top_k: int,
    max_distance: float | None,
) -> None:
    """Run RAG pipeline for a user question and append both turns to chat history."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages & verifying citations..."):
            try:
                result = generate_grounded_answer(
                    vector_store=st.session_state.vector_store,
                    question=question,
                    k=top_k,
                    max_distance=max_distance,
                    model_name=DEFAULT_MODEL,
                )
                answer = result["answer"]
                sources = result["sources"]
                st.markdown(answer)
                render_sources(sources)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")


def main() -> None:
    init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ✦ DocuMind AI")
        st.caption("Grounded PDF Q&A with FAISS & Page Citations")
        st.divider()

        st.markdown("#### 1 · Document Ingestion")
        uploaded_pdf = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            label_visibility="collapsed",
        )

        col1, col2 = st.columns(2)
        with col1:
            process_clicked = st.button("Index PDF", type="primary", use_container_width=True)
        with col2:
            clear_clicked = st.button("Clear", use_container_width=True)

        if clear_clicked:
            st.session_state.vector_store = None
            st.session_state.indexed_doc_name = None
            st.session_state.chunk_count = 0
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.divider()
        st.markdown("#### 2 · Retrieval Tuning")
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=5)
        strict_filter = st.checkbox("Filter low-similarity chunks", value=True)
        max_distance = (
            st.slider("Max L2 Distance", min_value=0.5, max_value=2.0, value=1.60, step=0.05)
            if strict_filter
            else None
        )

    # Handle indexing immediately so UI updates on first click
    if process_clicked:
        if uploaded_pdf is None:
            st.toast("Upload a PDF file in the sidebar first.", icon="⚠️")
        else:
            with st.spinner(f"Chunking and indexing '{uploaded_pdf.name}'..."):
                try:
                    vector_store = process_uploaded_pdf(uploaded_pdf)
                    st.session_state.vector_store = vector_store
                    st.session_state.indexed_doc_name = uploaded_pdf.name
                    st.session_state.chunk_count = vector_store.index.ntotal
                    st.session_state.messages = []
                    st.session_state.pending_prompt = None
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Failed to process PDF: {exc}")

    # Hero Header
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">FAISS · Sentence-Transformers · Gemini</div>
            <h1 class="hero-title">Grounded Document Q&amp;A Assistant</h1>
            <p class="hero-subtitle">
                Ask questions across your uploaded PDF with verifiable page citations and strict out-of-context refusal.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Status Cards Row
    doc_status = st.session_state.indexed_doc_name or "No PDF indexed yet"
    chunk_status = f"{st.session_state.chunk_count} vector chunks" if st.session_state.chunk_count else "0 chunks"
    threshold_status = f"≤ {max_distance:.2f} L2" if max_distance is not None else "Off"

    m1, m2, m3 = st.columns([2, 1, 1])
    with m1:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Active Document</div><div class="stat-value">📄 {doc_status}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Vector Index</div><div class="stat-value">⚡ {chunk_status}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="stat-card"><div class="stat-label">Similarity Gate</div><div class="stat-value">🎯 {threshold_status}</div></div>',
            unsafe_allow_html=True,
        )

    # Quick-action prompt starters when document is loaded & chat is empty
    if st.session_state.vector_store is not None and not st.session_state.messages:
        st.markdown("##### Quick Prompts")
        q1, q2, q3 = st.columns(3)
        with q1:
            if st.button("✨ Summarize this document", use_container_width=True):
                st.session_state.pending_prompt = "Provide a concise overview of what this document covers, citing page numbers."
        with q2:
            if st.button("🛠️ List key skills & projects", use_container_width=True):
                st.session_state.pending_prompt = "List the main skills, tools, or projects mentioned in this document."
        with q3:
            if st.button("📌 Highlight core takeaways", use_container_width=True):
                st.session_state.pending_prompt = "What are the most important points or achievements in this document?"

    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources", []))

    # Handle Quick Prompt click or Chat Input
    typed_prompt = st.chat_input("Ask anything about your indexed PDF...")
    active_question = st.session_state.pending_prompt or typed_prompt
    st.session_state.pending_prompt = None

    if active_question:
        if st.session_state.vector_store is None:
            st.warning("Upload and click **Index PDF** in the sidebar before asking questions.")
            return
        # For broad summary quick-button, relax distance filter so whole-doc overview succeeds
        effective_distance = (
            None
            if active_question.startswith("Provide a concise overview")
            else max_distance
        )
        handle_question(
            question=active_question,
            top_k=top_k,
            max_distance=effective_distance,
        )


if __name__ == "__main__":
    main()