"""GPU-aware text embedding generation using SentenceTransformers.

Wraps a SentenceTransformer model and automatically places it on GPU
or CPU based on a supplied GPUMonitor, adjusting batch size
dynamically if VRAM is constrained.
"""

import multiprocessing
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    LOCAL_EMBEDDING_MODEL_PATH,
)
from .gpu_utils import GPUMonitor
from .logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingManager:
    """Loads a SentenceTransformer model and generates text embeddings."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        gpu_monitor: Optional[GPUMonitor] = None,
    ) -> None:
        """
        Args:
            model_name: HuggingFace model identifier to load.
            gpu_monitor: Optional pre-constructed GPUMonitor; a new one
                is created if omitted.
        """
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.gpu_monitor = gpu_monitor or GPUMonitor()
        self.device = self.gpu_monitor.device

        self._load_model()

    def _resolve_model_source(self) -> Tuple[str, bool]:
        """Return (path or name to load, whether to stay offline)."""
        # The local path is only for the configured model, not a custom one.
        if LOCAL_EMBEDDING_MODEL_PATH and self.model_name == EMBEDDING_MODEL_NAME:
            path = Path(LOCAL_EMBEDDING_MODEL_PATH).expanduser()
            if (path / "modules.json").is_file():
                return str(path), True
            logger.warning(
                "No model found at %s; loading %s by name instead.",
                path,
                self.model_name,
            )
        return self.model_name, False

    def _load_model(self) -> None:
        """Load the SentenceTransformer model onto the target device.

        Raises:
            Exception: Re-raises any error encountered while loading
                the model, after logging it.
        """
        try:
            source, offline = self._resolve_model_source()
            logger.info("Loading embedding model: %s", source)
            self.model = SentenceTransformer(
                source, device=self.device, local_files_only=offline
            )

            if self.gpu_monitor.gpu_available:
                logger.info("Moving embedding model to GPU (%s).", self.device)
                self.model = self.model.to(self.device)
                self.gpu_monitor.print_gpu_status("after model load")
            else:
                logger.info("Using CPU for embeddings.")

            logger.info(
                "Embedding model loaded. Dimension: %d", self.get_embedding_dimension()
            )
        except Exception as e:
            logger.error("Failed to load embedding model: %s", e)
            raise

    def generate_embeddings(
        self, texts: List[str], batch_size: int = EMBEDDING_BATCH_SIZE
    ) -> np.ndarray:
        """Encode a list of text strings into normalized embeddings.

        Args:
            texts: List of text chunks to embed.
            batch_size: Requested encoding batch size; may be reduced
                automatically if GPU memory is insufficient.

        Returns:
            NumPy array of shape (len(texts), embedding_dim).

        Raises:
            ValueError: If the model has not been loaded yet.
        """
        if not self.model:
            raise ValueError("Model not loaded")

        n_cores = multiprocessing.cpu_count()
        logger.info(
            "Generating embeddings for %d text(s) (device=%s, batch_size=%d, cpu_cores=%d).",
            len(texts),
            self.device,
            batch_size,
            n_cores,
        )

        if self.gpu_monitor.gpu_available:
            self.gpu_monitor.print_gpu_status("before embedding")
            if not self.gpu_monitor.can_fit_embeddings(len(texts)):
                batch_size = max(16, batch_size // 2)
                logger.warning(
                    "Reduced batch size to %d due to GPU memory constraints.", batch_size
                )

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            device=self.device,
        )

        if self.gpu_monitor.gpu_available:
            self.gpu_monitor.print_gpu_status("after embedding")

        logger.info("Embeddings generated. Shape: %s", embeddings.shape)
        return embeddings

    def get_embedding_dimension(self) -> int:
        """Get the output dimensionality of the loaded embedding model.

        Returns:
            Integer embedding dimension (e.g. 768 for bge-base-en-v1.5).

        Raises:
            ValueError: If the model has not been loaded yet.
        """
        if not self.model:
            raise ValueError("Model not loaded")
        return self.model.get_sentence_embedding_dimension()
