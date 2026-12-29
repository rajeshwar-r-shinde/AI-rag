"""Similarity-based retrieval of document chunks for a query.

Embeds an incoming query with the same EmbeddingManager used during
indexing, queries the vector store for nearest neighbours, and filters
results by a minimum similarity score.
"""

from typing import Any, Dict, List

from .config import DEFAULT_SCORE_THRESHOLD, DEFAULT_TOP_K
from .embeddings import EmbeddingManager
from .logging_config import get_logger
from .vector_store import VectorStore

logger = get_logger(__name__)


class RAGRetriever:
    """Retrieves the most relevant document chunks for a given query."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager) -> None:
        """
        Args:
            vector_store: VectorStore instance to query against.
            embedding_manager: EmbeddingManager used to embed queries.
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k most similar document chunks for a query.

        Args:
            query: Natural-language query string.
            top_k: Maximum number of chunks to retrieve.
            score_threshold: Minimum similarity score (1 - distance) a
                chunk must meet to be included in the results.

        Returns:
            List of dicts, each containing: id, content, metadata,
            similarity_score, distance. Returns an empty list on
            failure or if nothing meets the threshold.
        """
        logger.info(
            "Retrieving for query: '%s' (top_k=%d, threshold=%.2f)",
            query,
            top_k,
            score_threshold,
        )
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()], n_results=top_k
            )
            retrieved_docs: List[Dict[str, Any]] = []
            if results["documents"] and results["documents"][0]:
                for doc_id, document, metadata, distance in zip(
                    results["ids"][0],
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                ):
                    similarity_score = 1 - distance
                    if similarity_score >= score_threshold:
                        retrieved_docs.append(
                            {
                                "id": doc_id,
                                "content": document,
                                "metadata": metadata,
                                "similarity_score": similarity_score,
                                "distance": distance,
                            }
                        )
            logger.info("Retrieved %d document(s) after filtering.", len(retrieved_docs))
            return retrieved_docs
        except Exception as e:
            logger.error("Retrieval failed: %s", e)
            return []
