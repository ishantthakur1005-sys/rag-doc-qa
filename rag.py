import os
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are a strict, accurate document Q&A assistant.
Follow these rules carefully:
1. Answer ONLY using the provided context excerpts. Do not use outside knowledge or assumptions.
2. Every claim or fact from the context must include an inline citation in the exact format: (Source Name, Page X).
3. If the context does not contain enough information to answer the question, respond clearly with:
   "I couldn't find that information in the provided document."
4. Keep responses concise, factual, and well-structured.
"""


def get_genai_client() -> genai.Client:
    """Create a GenAI client using GEMINI_API_KEY from environment/.env."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=your_key to your .env file."
        )
    return genai.Client(api_key=api_key)


def retrieve_relevant_chunks(
    vector_store: FAISS,
    question: str,
    k: int = 4,
    max_distance: float | None = 1.35,
) -> List[Tuple[Document, float]]:
    """Retrieve top-k chunks and optionally filter out high-distance (low-similarity) matches.

    Note: In FAISS L2 distance, lower scores mean closer/more similar vectors.
    """
    results = vector_store.similarity_search_with_score(question, k=k)
    if max_distance is None:
        return results

    filtered = [(doc, score) for doc, score in results if score <= max_distance]
    return filtered


def format_context_block(retrieved_items: List[Tuple[Document, float]]) -> str:
    """Format retrieved chunks into a labeled prompt block with source and page metadata."""
    blocks: List[str] = []
    for idx, (doc, score) in enumerate(retrieved_items, start=1):
        source = doc.metadata.get("source", "Document")
        page = doc.metadata.get("page", "N/A")
        blocks.append(
            f"[Excerpt {idx} | Source: {source} | Page: {page} | L2 Distance: {score:.3f}]\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_grounded_answer(
    vector_store: FAISS,
    question: str,
    k: int = 4,
    max_distance: float | None = 1.35,
    model_name: str = DEFAULT_MODEL,
) -> Dict[str, Any]:
    """Run retrieval + grounded generation and return answer + source metadata."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return {
            "answer": "Please enter a question about your document.",
            "sources": [],
        }

    retrieved = retrieve_relevant_chunks(
        vector_store=vector_store,
        question=cleaned_question,
        k=k,
        max_distance=max_distance,
    )

    if not retrieved:
        return {
            "answer": "I couldn't find relevant context for that question in the provided document.",
            "sources": [],
        }

    context_text = format_context_block(retrieved)
    prompt = (
        f"Context Excerpts:\n{context_text}\n\n"
        f"User Question:\n{cleaned_question}\n\n"
        "Provide a grounded answer with inline (Source Name, Page X) citations."
    )

    client = get_genai_client()
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
    finally:
        client.close()

    answer_text = (response.text or "").strip() or (
        "I couldn't find that information in the provided document."
    )

    sources = [
        {
            "source": doc.metadata.get("source", "Document"),
            "page": doc.metadata.get("page", "N/A"),
            "chunk_id": doc.metadata.get("chunk_id"),
            "distance_score": round(float(score), 4),
            "excerpt": doc.page_content.strip(),
        }
        for doc, score in retrieved
    ]

    return {
        "answer": answer_text,
        "sources": sources,
    }