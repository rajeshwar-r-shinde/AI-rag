"""Parallel chunking of page-level Documents into smaller pieces.

Uses LangChain's RecursiveCharacterTextSplitter and fans the per-page
split work out across a thread pool, since splitting is largely
I/O-light and benefits from concurrency.
"""

import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .logging_config import get_logger

logger = get_logger(__name__)


def split_documents_parallel(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Split a list of page-level Documents into smaller overlapping
    chunks, in parallel.

    Args:
        documents: List of page-level Document objects to split.
        chunk_size: Maximum character length of each output chunk.
        chunk_overlap: Number of overlapping characters between
            consecutive chunks.

    Returns:
        Flat list of chunked Document objects.
    """
    n_cores = multiprocessing.cpu_count()
    logger.info("Splitting %d page(s) using %d thread(s).", len(documents), n_cores)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    def split_one(doc: Document) -> List[Document]:
        """Split a single Document into chunks."""
        return text_splitter.split_documents([doc])

    split_docs: List[Document] = []
    with ThreadPoolExecutor(max_workers=n_cores) as executor:
        for result in executor.map(split_one, documents):
            split_docs.extend(result)

    logger.info("Split into %d chunk(s).", len(split_docs))
    return split_docs
