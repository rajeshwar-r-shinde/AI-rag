"""Parallel discovery and loading of PDF files into LangChain Document
objects, plus raw-byte file hashing used for file-level delta indexing.

"""

import hashlib
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from .logging_config import get_logger

logger = get_logger(__name__)


def file_hash(file_path: str) -> str:
    """Compute a SHA-256 hash of a file's raw bytes.

    Args:
        file_path: Location of the file on disk.

    Returns:
        Lowercase hex-encoded SHA-256 digest (64 characters).

    Raises:
        FileNotFoundError: If the file does not exist.
        IOError: If the file cannot be read.
    """
    sha256_hash = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            # Read in 64KB chunks (memory efficient for large PDFs).
            for chunk in iter(lambda: f.read(65536), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except IOError as e:
        raise IOError(f"Cannot read file {file_path}: {e}")


def discover_pdf_paths(directory: str) -> List[Path]:
    """Recursively discover every PDF under a directory.

    Args:
        directory: Directory to scan recursively.

    Returns:
        Sorted list of Path objects for every `*.pdf` file found.
    """
    return sorted(set(Path(directory).glob("**/*.pdf")))


def load_single_pdf(pdf_path: str) -> List[Document]:
    """Load a single PDF file into a list of page-level Documents.

    This is a plain, picklable module-level function so it can be the
    target of a ProcessPoolExecutor submission. It does ONLY parsing
    no hashing, no manifest/vector-store logic, so file-level delta
    classification (which needs just the raw-byte hash) never has to
    pay for this call on unchanged files.

    Args:
        pdf_path: Filesystem path to the PDF file.

    Returns:
        List of Document objects (one per page), each tagged with
        `source_file` and `file_type` metadata. Returns an empty list
        if the file fails to load.
    """
    worker_logger = logging.getLogger(__name__)
    try:
        pdf_file = Path(pdf_path)
        loader = PyPDFLoader(str(pdf_file))
        documents = loader.load()
        for doc in documents:
            doc.metadata["source_file"] = pdf_file.name
            doc.metadata["file_type"] = "pdf"
        worker_logger.info("Loaded %d page(s) from %s", len(documents), pdf_file.name)
        return documents
    except Exception as e:
        worker_logger.error("Failed to load %s: %s", pdf_path, e)
        return []


def load_documents_parallel(
    paths: List[Path],
    max_workers: Optional[int] = None,
) -> Dict[str, List[Document]]:
    """Load a specific, named set of PDFs in parallel, grouped by filename.

    Only the files the caller passes in are loaded. The caller is
    expected to have already filtered out unchanged files using
    `file_hash()` + the manifest, so parsing is only ever paid for
    new/changed files.

    Args:
        paths: PDF paths to load.
        max_workers: Maximum number of worker processes; defaults to
            the number of available CPU cores.

    Returns:
        Dict mapping filename (basename) -> its list of page-level
        Documents. A file that failed to load is simply absent from
        the result rather than mapping to an empty list.
    """
    if not paths:
        return {}

    n_cores = multiprocessing.cpu_count()
    max_workers = max_workers or n_cores

    logger.info("Loading %d PDF(s) using up to %d worker process(es).", len(paths), max_workers)

    documents_by_file: Dict[str, List[Document]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(load_single_pdf, str(p)): p for p in paths}
        for future in as_completed(futures):
            path = futures[future]
            docs = future.result()
            if docs:
                documents_by_file[path.name] = docs

    logger.info("Loaded %d/%d PDF(s) successfully.", len(documents_by_file), len(paths))
    return documents_by_file
