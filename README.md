# DocuMind AI — Grounded RAG Document Q&A Assistant

A Retrieval-Augmented Generation (RAG) web application built with Python, Streamlit, FAISS, LangChain, Sentence-Transformers, and Google Gemini. Upload a PDF, index its pages into an in-memory vector store, ask grounded questions, and inspect page-level source citations with out-of-context refusal.

- **Live App:** https://rag-doc-app-kfdqbqo5gtdugcjrcfxaiv.streamlit.app/
- **Repository:** https://github.com/ishantthakur1005-sys/rag-doc-qa

## Features
- **PDF Ingestion with Page Metadata:** Extracts text per page using `pypdf`, splits into overlapping chunks, and attaches source filename and page numbers.
- **Vector Indexing & Retrieval:** Generates embeddings with `sentence-transformers/all-MiniLM-L6-v2` and searches via FAISS.
- **Similarity Gate & Refusal:** Optional L2 distance filtering and strict grounding prompts to refuse out-of-context questions instead of hallucinating.
- **Source Citation Cards:** Expandable chunk excerpts showing filename, page number, and L2 distance score.
- **Modern UI & Quick Prompts:** Custom dark slate/indigo theme (`.streamlit/config.toml`), session-cached index, and one-click starter prompts.

## Tech Stack
- **UI:** Streamlit
- **Parsing:** `pypdf`
- **Orchestration:** `langchain-core`, `langchain-community`, `langchain-text-splitters`
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Store:** `faiss-cpu`
- **LLM:** `gemini-3.5-flash-lite` (`google-genai`)

  Live App: rag-doc-app-kfdqbqo5gtdugcjrcfxaiv.streamlit.app

## Project Structure
```text
rag-doc-qa/
├── .streamlit/
│   └── config.toml
├── app.py
├── ingest.py
├── rag.py
└── requirements.txt
