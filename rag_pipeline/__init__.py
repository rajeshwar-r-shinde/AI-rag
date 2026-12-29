"""rag_pipeline package.

Exposes the primary classes and functions of the RAG pipeline so they
can be imported directly from the package root, e.g.
`from rag_pipeline import VectorStore, EmbeddingManager`.
"""

from .gpu_utils import GPUMonitor
from .document_cleaner import HeaderFooterCleaner
from .embeddings import EmbeddingManager
from .vector_store import VectorStore
from .retriever import RAGRetriever
from .manifest import FileManifest, FileStatus
from .pdf_loader import discover_pdf_paths, file_hash, load_single_pdf, load_documents_parallel
from .text_splitter import split_documents_parallel
from .rag_chains import rag_exe
from .llm import get_llm, OllamaNotRunningError
from .logging_config import configure_logging, get_logger

__all__ = [
    "GPUMonitor",
    "HeaderFooterCleaner",
    "EmbeddingManager",
    "VectorStore",
    "RAGRetriever",
    "FileManifest",
    "FileStatus",
    "discover_pdf_paths",
    "file_hash",
    "load_single_pdf",
    "load_documents_parallel",
    "split_documents_parallel",
    "rag_exe",
    "get_llm",
    "OllamaNotRunningError",
    "configure_logging",
    "get_logger",
]
