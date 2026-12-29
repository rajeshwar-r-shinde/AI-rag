"""Detects and strips repeated headers/footers from PDF pages.

Repeated boilerplate lines (page headers, footers, running titles) add
noise to embeddings and retrieval. This module detects lines that
repeat across a configurable fraction of pages and removes them prior
to chunking.
"""

import re
from collections import Counter
from typing import List, Set, Tuple, Dict

from langchain_core.documents import Document

from .config import (
    HEADER_FOOTER_MIN_PAGES,
    HEADER_FOOTER_N_LINES,
    HEADER_FOOTER_THRESHOLD,
)
from .logging_config import get_logger

logger = get_logger(__name__)


class HeaderFooterCleaner:
    """Detects and removes recurring header/footer lines from a
    collection of page-level Documents."""

    def __init__(
        self,
        n_lines: int = HEADER_FOOTER_N_LINES,
        threshold: float = HEADER_FOOTER_THRESHOLD,
        min_pages: int = HEADER_FOOTER_MIN_PAGES,
    ) -> None:
        """
        Args:
            n_lines: Number of leading/trailing lines per page inspected
                as header/footer candidates.
            threshold: Fraction of pages (0-1) a normalized line must
                appear on to be classified as a header/footer.
            min_pages: Minimum number of pages required before detection
                is attempted; below this, cleaning is skipped entirely.
        """
        self.n_lines = n_lines
        self.threshold = threshold
        self.min_pages = min_pages

    def _normalize(self, line: str) -> str:
        """Lowercase, replace digit runs with a placeholder, and collapse whitespace."""
        line = line.strip().lower()
        line = re.sub(r"\d+", "<NUM>", line)
        line = re.sub(r"\s+", " ", line)
        return line

    def _candidate_lines(self, text: str, position: str) -> List[str]:
        """Extract candidate header or footer lines from a page's text.

        Args:
            text: Full text content of a single page.
            position: Either "header" (first n_lines) or "footer"
                (last n_lines).

        Returns:
            List of non-empty candidate lines.
        """
        lines = [l for l in text.splitlines() if l.strip()]
        if position == "header":
            return lines[: self.n_lines]
        return lines[-self.n_lines:] if len(lines) >= self.n_lines else lines

    def detect_patterns(self, documents: List[Document]) -> Tuple[Set[str], Set[str]]:
        """Detect header and footer line patterns across all pages.

        Args:
            documents: List of page-level Document objects.

        Returns:
            Tuple of (header_patterns, footer_patterns), each a set of
            normalized strings that repeat frequently enough to be
            considered boilerplate. Returns two empty sets if the page
            count is below min_pages.
        """
        # Group documents by source file
        docs_by_source: Dict[str, List[Document]] = {}
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            if source not in docs_by_source:
                docs_by_source[source] = []
            docs_by_source[source].append(doc)

        all_header_patterns: Set[str] = set()
        all_footer_patterns: Set[str] = set()

        # Process each source file separately
        for source, source_docs in docs_by_source.items():
            total_pages = len(source_docs)
            if total_pages < self.min_pages:
                logger.info(
                    "Source '%s': Only %d page(s); skipping detection (minimum %d required).",
                    source,
                    total_pages,
                    self.min_pages,
                )
                continue

            header_counter: Counter = Counter()
            footer_counter: Counter = Counter()

            for doc in source_docs:
                for line in self._candidate_lines(doc.page_content, "header"):
                    norm = self._normalize(line)
                    if norm:
                        header_counter[norm] += 1
                for line in self._candidate_lines(doc.page_content, "footer"):
                    norm = self._normalize(line)
                    if norm:
                        footer_counter[norm] += 1

            min_count = int(self.threshold * total_pages)
            source_headers = {l for l, c in header_counter.items() if c >= min_count}
            source_footers = {l for l, c in footer_counter.items() if c >= min_count}

            all_header_patterns.update(source_headers)
            all_footer_patterns.update(source_footers)

            logger.info(
                "Source '%s': Detected %d header pattern(s) and %d footer pattern(s) across %d page(s).",
                source,
                len(source_headers),
                len(source_footers),
                total_pages,
            )

        return all_header_patterns, all_footer_patterns

    def clean(self, documents: List[Document]) -> List[Document]:
        """Remove detected header/footer lines from every page.

        Args:
            documents: List of page-level Document objects to clean.

        Returns:
            New list of Document objects with boilerplate lines removed
            and excess blank lines collapsed. If no patterns are
            detected, the original list is returned unmodified.
        """
        header_patterns, footer_patterns = self.detect_patterns(documents)
        if not header_patterns and not footer_patterns:
            return documents

        cleaned: List[Document] = []
        for doc in documents:
            lines = doc.page_content.splitlines()
            filtered = [
                l
                for l in lines
                if self._normalize(l) not in header_patterns
                and self._normalize(l) not in footer_patterns
            ]
            text = re.sub(r"\n{3,}", "\n\n", "\n".join(filtered)).strip()
            cleaned.append(Document(page_content=text, metadata=doc.metadata))

        logger.info("Cleaned %d page(s).", len(cleaned))
        return cleaned
