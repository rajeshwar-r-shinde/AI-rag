"""GPU detection and monitoring utilities.

Provides the GPUMonitor class, which detects whether a CUDA-capable
GPU is available via PyTorch, and offers helper methods to inspect
live VRAM usage through `nvidia-smi`.
"""

import subprocess
from typing import Any, Dict, Optional

from .config import USE_GPU
from .logging_config import get_logger

logger = get_logger(__name__)


class GPUMonitor:
    """Detects and monitors NVIDIA GPU availability for embeddings.

    Falls back gracefully to CPU if no GPU is available, if PyTorch
    cannot access CUDA, or if `nvidia-smi` is missing.
    """

    def __init__(self) -> None:
        self.gpu_available: bool = self._check_gpu()
        self.device: str = "cuda" if self.gpu_available else "cpu"

    def _check_gpu(self) -> bool:
        """Check whether PyTorch can access a CUDA device.

        Any exception (e.g. torch not installed, driver issue) is
        caught and treated as "no GPU available" rather than raised.

        Returns:
            True if a CUDA GPU is available, False otherwise.
        """
        if USE_GPU is False:
            logger.info("USE_GPU is False in config.py; using CPU.")
            return False

        try:
            import torch
            if torch.cuda.is_available():
                logger.info("GPU available: %s", torch.cuda.get_device_name(0))
                return True
        except Exception as e:
            logger.warning("GPU check failed: %s", e)
        if USE_GPU:
            logger.warning("USE_GPU is True in config.py, but no GPU was found; using CPU.")
        else:
            logger.info("GPU not available; using CPU.")
        return False

    def get_gpu_info(self) -> Optional[Dict[str, Any]]:
        """Query current GPU memory statistics via nvidia-smi.

        Returns:
            A dict with keys total_mb, used_mb, free_mb, utilization_pct,
            or None if nvidia-smi is unavailable or fails.
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                    "--format=csv,nounits,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return None

            parts = result.stdout.strip().split(", ")
            return {
                "total_mb": int(parts[0]),
                "used_mb": int(parts[1]),
                "free_mb": int(parts[2]),
                "utilization_pct": int(parts[3]),
            }
        except Exception as e:
            logger.warning("nvidia-smi query failed: %s", e)
            return None

    def print_gpu_status(self, label: str = "") -> None:
        """Log the current GPU memory status.

        Args:
            label: Optional label prefixed to the log line, useful for
                tagging output at different pipeline stages (e.g.
                "before embedding", "after embedding"). Does nothing if
                GPU info is unavailable.
        """
        info = self.get_gpu_info()
        if not info:
            return

        used_pct = (info["used_mb"] / info["total_mb"]) * 100
        free_pct = (info["free_mb"] / info["total_mb"]) * 100

        prefix = f"[{label}] " if label else ""
        logger.info(
            "%sGPU memory: total=%d MB used=%d MB (%.1f%%) free=%d MB (%.1f%%) util=%d%%",
            prefix,
            info["total_mb"],
            info["used_mb"],
            used_pct,
            info["free_mb"],
            free_pct,
            info["utilization_pct"],
        )

    def can_fit_embeddings(self, num_chunks: int, embedding_dim: int = 768) -> bool:
        """Estimate whether the GPU has enough free VRAM for a batch of embeddings.

        Args:
            num_chunks: Number of text chunks to be embedded.
            embedding_dim: Dimensionality of each embedding vector
                (defaults to 768, matching BAAI/bge-base-en-v1.5).

        Returns:
            True if the estimated memory requirement fits within the
            currently free VRAM, False otherwise (or if GPU info is
            unavailable).
        """
        info = self.get_gpu_info()
        if not info:
            return False

        bytes_per_embedding = embedding_dim * 4
        required_mb = (num_chunks * bytes_per_embedding) / (1024 * 1024)
        required_mb += 500

        fits = info["free_mb"] > required_mb
        logger.info(
            "GPU memory check: required=%.1f MB available=%d MB result=%s",
            required_mb,
            info["free_mb"],
            "fits" if fits else "does not fit (falling back to CPU)",
        )
        return fits
