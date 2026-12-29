"""Factory for constructing the Ollama-backed chat LLM.

Isolating LLM construction behind a factory function keeps
configuration in one place and makes it easy to swap models or
providers without touching pipeline logic. Because Ollama runs as a
separate local server process, this module also checks that the
server is reachable before returning the LLM, so failures surface as
a single clear message instead of a raw httpx/httpcore traceback deep
inside LangChain.
"""

import socket
from urllib.parse import urlparse

from langchain_ollama import ChatOllama

from .config import LLM_MODEL_NAME, LLM_NUM_PREDICT, LLM_OLLAMA_HOST, LLM_TEMPERATURE
from .logging_config import get_logger

logger = get_logger(__name__)


class OllamaNotRunningError(RuntimeError):
    """Raised when the Ollama server is not reachable at the configured host/port."""
    pass


def _is_ollama_reachable(host: str = LLM_OLLAMA_HOST, timeout: float = 2.0) -> bool:
    """Check whether the Ollama server is accepting TCP connections.

    Args:
        host: Ollama server URL, e.g. "http://127.0.0.1:11434".
        timeout: Connection timeout in seconds.

    Returns:
        True if a TCP connection to the server succeeds, False otherwise.
    """
    parsed = urlparse(host)
    hostname = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((hostname, port), timeout=timeout):
            return True
    except OSError:
        return False


def get_llm(
    model_name: str = LLM_MODEL_NAME,
    temperature: float = LLM_TEMPERATURE,
    num_predict: int = LLM_NUM_PREDICT,
    check_connection: bool = True,
) -> ChatOllama:
    """Construct a configured ChatOllama LLM instance.

    Args:
        model_name: Name of the Ollama model to invoke (must already be
            pulled locally, e.g. via `ollama pull qwen3:0.6b`).
        temperature: Sampling temperature (0 = deterministic output).
        num_predict: Maximum number of tokens to generate per response
            (-1 for no limit, i.e. generate until the model's own stop token).
        check_connection: If True (default), verify the Ollama server is
            reachable before returning, raising OllamaNotRunningError
            early with a clear message rather than failing later
            mid-pipeline.

    Returns:
        A ready-to-use ChatOllama instance.

    Raises:
        OllamaNotRunningError: If check_connection is True and the
            Ollama server is not reachable at LLM_OLLAMA_HOST.
    """
    if check_connection and not _is_ollama_reachable():
        raise OllamaNotRunningError(
            f"Could not connect to Ollama at {LLM_OLLAMA_HOST}. Ollama serve is not "
            "running. Start it in another terminal with `ollama serve` (or "
            "`nohup ollama serve &` to run it in the background), then re-run "
            "this pipeline."
        )

    logger.info("Using LLM model '%s' via Ollama at %s.", model_name, LLM_OLLAMA_HOST)
    return ChatOllama(
        model=model_name,
        temperature=temperature,
        num_predict=num_predict,
    )
