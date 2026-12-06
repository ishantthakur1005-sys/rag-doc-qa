from pathlib import Path
from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_pdf_pages(pdf_path: str | Path, display_name: str | None = None) -> List[Document]:
    """Extract text from each page of a PDF and attach source + page metadata."""
    path = Path(pdf_path)
    source_name = display_name or path.name
    reader = PdfReader(str(path))

    pages: List[Document] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source_name,
                        "page": idx,
                    },
                )
            )

    if not pages:
        raise ValueError(
            f"No extractable text found in '{source_name}'. It may be a scanned/image-only PDF."
        )

    return pages


def chunk_documents(
    pages: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """Split page documents into chunks while preserving page and source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    # Add a chunk index per page/document for easier debugging and citation inspection
    for chunk_idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_idx

    return chunks


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Return the embedding model used for indexing and querying."""
    return HuggingFaceEmbeddings(model_name=model_name)


def build_vector_store(
    pdf_path: str | Path,
    display_name: str | None = None,
    persist_dir: str | Path | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> FAISS:
    """Ingest a PDF, split into chunks, and build a FAISS vector store."""
    pages = load_pdf_pages(pdf_path=pdf_path, display_name=display_name)
    chunks = chunk_documents(pages=pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = get_embedding_model()

    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    if persist_dir:
        persist_path = Path(persist_dir)
        persist_path.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(persist_path))

    return vector_store


def load_vector_store(persist_dir: str | Path) -> FAISS:
    """Load a previously saved FAISS index from disk."""
    embeddings = get_embedding_model()
    return FAISS.load_local(
        str(persist_dir),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )