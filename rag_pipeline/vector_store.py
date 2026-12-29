"""Thin wrapper around a persistent ChromaDB collection.

Handles collection initialization and insertion/removal of document
chunks. File-level indexing decisions (new / unchanged / updated /
deleted) live in manifest.py; this module only ever does what it's
told by main.py.
"""

import os
import uuid
from typing import Any, List

import numpy as np
from langchain_core.documents import Document

from .config import COLLECTION_NAME, VECTOR_STORE_DIR
from .logging_config import get_logger

import chromadb

logger = get_logger(__name__)


class VectorStore:
    """Manages a persistent ChromaDB collection of document chunks."""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        persist_directory: str = VECTOR_STORE_DIR,
    ) -> None:
        """
        Args:
            collection_name: Name of the ChromaDB collection to use.
            persist_directory: Filesystem path where ChromaDB persists
                its data.
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None

        self._initialize_store()

    def _initialize_store(self) -> None:
        """Create the persistence directory and open/create the ChromaDB collection.

        Raises:
            Exception: Re-raises any initialization error after logging it.
        """
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "description": "PDF embeddings for RAG",
                    "hnsw:space": "cosine",
                },
            )
            logger.info(
                "Vector store ready. Collection: '%s' (%d existing chunk(s)).",
                self.collection_name,
                self.collection.count(),
            )
        except Exception as e:
            logger.error("Failed to initialize vector store: %s", e)
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray) -> None:
        """Add a batch of document chunks and their embeddings to the collection.

        Each chunk gets a random id there is no chunk-level content
        hashing in this pipeline. Delta indexing is handled entirely at
        the file level (see manifest.py / main.py): an UPDATED file has
        all of its previous chunks purged via delete_by_source() before
        its new chunks are added here, so no chunk-level id scheme is
        needed to avoid duplicates.

        Args:
            documents: List of Document chunks (page_content + metadata).
            embeddings: NumPy array of embeddings, aligned 1:1 with `documents`.

        Raises:
            ValueError: If the number of documents and embeddings differ.
            Exception: Re-raises any ChromaDB insertion error after logging it.
        """
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings count mismatch")

        if not documents:
            logger.info("Nothing to add - empty document list.")
            return

        logger.info("Adding %d chunk(s) to vector store.", len(documents))
        ids, metadatas, documents_text, embeddings_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)
            metadata = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)
            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text,
            )
            logger.info(
                "Added %d chunk(s). Total in store: %d.",
                len(documents),
                self.collection.count(),
            )
        except Exception as e:
            logger.error("Failed to add documents to vector store: %s", e)
            raise

    def delete_by_source(self, source_file: str) -> int:
        """Delete every chunk belonging to a given source file.

        Used for both delta-indexing cases that require a full purge:
        a file whose content changed (old chunks are purged here
        before the new revision is added), and a file removed from
        disk entirely (purged with nothing re-added).

        Args:
            source_file: Filename (basename) to purge.

        Returns:
            Number of chunks deleted.
        """
        existing = self.collection.get(where={"source_file": source_file}, include=[])
        ids = existing.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        logger.info("Deleted %d chunk(s) for source file '%s'.", len(ids), source_file)
        return len(ids)

    def rename_source(self, old_source_file: str, new_source_file: str) -> int:
        """Re-tag every chunk belonging to old_source_file with a new
        filename, in place no re-embedding.

        Used when a file on disk is renamed but its content (and
        therefore its hash) is unchanged: the existing chunks are
        still valid, they just need their `source_file` metadata
        updated to match the new filename.

        Args:
            old_source_file: Filename the chunks are currently tagged with.
            new_source_file: Filename to re-tag them with.

        Returns:
            Number of chunks re-tagged.
        """
        existing = self.collection.get(where={"source_file": old_source_file}, include=["metadatas"])
        ids = existing.get("ids", [])
        if not ids:
            return 0

        metadatas = existing.get("metadatas", [])
        for metadata in metadatas:
            metadata["source_file"] = new_source_file

        self.collection.update(ids=ids, metadatas=metadatas)
        logger.info("Re-tagged %d chunk(s) from '%s' to '%s'.", len(ids), old_source_file, new_source_file)
        return len(ids)
