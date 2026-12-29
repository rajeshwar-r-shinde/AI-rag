"""Centralised logging configuration for the RAG pipeline.

Provides a single `configure_logging()` entry point and a
`get_logger()` helper so every module logs through the standard
library `logging` framework with a consistent, professional format
instead of ad-hoc print statements.
"""

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging handlers and formatting for the pipeline.

    Safe to call multiple times; configuration is applied once.

    Args:
        level: Minimum log level to emit (default: logging.INFO).
    """
    global _configured
    if _configured:
        return

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = [handler]

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Get a module-scoped logger, configuring logging on first use.

    Args:
        name: Logger name, typically `__name__` of the calling module.

    Returns:
        A configured `logging.Logger` instance.
    """
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
