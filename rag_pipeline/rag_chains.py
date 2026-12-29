"""High-level RAG pipelines that combine retrieval with LLM generation.

Provides the `rag_exe` pipeline, which answers a query and returns
source attribution plus a confidence score.
"""

from typing import Any, Dict

from .llm import OllamaNotRunningError
from .logging_config import get_logger
from .retriever import RAGRetriever

logger = get_logger(__name__)


def _invoke_llm(llm: Any, prompt: str) -> str:
    """Invoke the LLM on a prompt, converting low-level connection
    failures into a clear OllamaNotRunningError.

    Args:
        llm: Chat LLM instance to invoke.
        prompt: Fully-formed prompt string.

    Returns:
        The generated response content as a string.

    Raises:
        OllamaNotRunningError: If the Ollama server is unreachable
            (e.g. it was stopped after the pipeline started, or is not
            running at all and check_connection was skipped upstream).
    """
    try:
        return llm.invoke(prompt).content
    except Exception as e:
        message = str(e).lower()
        if "connection" in message or "connect" in message:
            raise OllamaNotRunningError(
                "Could not reach the Ollama server while generating an answer. "
                "Ollama serve is not running (or was stopped mid-run). "
                "Start it with `ollama serve` in another terminal and try again."
            ) from e
        raise


def rag_exe(
    query: str,
    retriever: RAGRetriever,
    llm: Any,
    top_k: int = 5,
    min_score: float = 0.1,
    return_context: bool = False,
) -> Dict[str, Any]:
    """Answer a query with source attribution and a confidence score.

    Args:
        query: Natural-language question.
        retriever: RAGRetriever used to fetch relevant context.
        llm: Chat LLM instance used to generate the final answer.
        top_k: Number of chunks to retrieve as context.
        min_score: Minimum similarity score a chunk must meet to be
            used as context.
        return_context: If True, includes the raw concatenated context
            string in the returned dict under the "context" key.

    Returns:
        Dict with keys: answer (str), sources (list of dicts with
        source, page, score, preview), confidence (float, the highest
        similarity score among retrieved chunks). If nothing relevant
        is found, answer is a fallback message, sources is empty, and
        confidence is 0.0.

    Raises:
        OllamaNotRunningError: If the Ollama server is unreachable.
    """
    results = retriever.retrieve(query, top_k=top_k, score_threshold=min_score)
    if not results:
        logger.warning("No relevant context found for query: '%s'", query)
        return {"answer": "No relevant context found.", "sources": [], "confidence": 0.0}

    # Label each chunk with source for citation
    labeled_chunks = []
    for doc in results:
        source_file = doc["metadata"].get("source_file", doc["metadata"].get("source", "unknown"))
        page = doc["metadata"].get("page", "unknown")
        label = f"[Source: {source_file}, page {page}]"
        labeled_content = f"{label}\n{doc['content']}"
        labeled_chunks.append(labeled_content)

    context = "\n\n".join(labeled_chunks)

    sources = [
        {
            "source": doc["metadata"].get("source_file", doc["metadata"].get("source", "unknown")),
            "page": doc["metadata"].get("page", "unknown"),
            "score": doc["similarity_score"],
            "preview": doc["content"][:100] + "...",
        }
        for doc in results
    ]
    confidence = max(doc["similarity_score"] for doc in results)

    prompt = f"""You are answering questions using document excerpts.

    IMPORTANT: Every fact in your answer MUST cite its source using the [Source: ...] 
    labels found in the context excerpts. Do not invent sources. If a fact does not 
    have a source label in the context, do not claim it.

    Context:
    {context}

    Question:
    {query}

    If the answer is stated or implied in the context, answer it with citations.
    If the context contains only a title or incomplete information,
    say that the available document content is insufficient.

    Answer:"""

    answer = _invoke_llm(llm, prompt)
    output: Dict[str, Any] = {"answer": answer, "sources": sources, "confidence": confidence}
    if return_context:
        output["context"] = context
    return output
