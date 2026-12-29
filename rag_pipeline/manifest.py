"""File-level manifest tracking for delta indexing.

Maintains a small JSON file (file_manifest.json) mapping each source
PDF's filename to the raw-byte SHA-256 hash it had the last time it
was successfully indexed (see pdf_loader.file_hash). Comparing a
freshly-computed hash against this manifest lets the pipeline
classify every file as new, unchanged, or updated WITHOUT parsing it
-- parsing only happens for files that turn out to need it.

Note on commit timing: classification (`check_status`) never mutates
the manifest by itself. The caller must explicitly call
`commit(filename, file_hash)` only *after* that file's chunks have
been successfully diffed/embedded/upserted into ChromaDB. This avoids
a class of bug where a file gets marked "indexed" in the manifest but
the pipeline crashed before its chunks actually made it into the
vector store -- which would cause it to be silently skipped forever
afterwards.
"""

import json
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Set

from .config import MANIFEST_PATH
from .logging_config import get_logger

logger = get_logger(__name__)


class FileStatus(Enum):
    """Status of a PDF file compared to the manifest."""
    NEW = "new"              # Not in manifest -> must index
    UNCHANGED = "unchanged"  # Hash matches -> skip entirely (no parse, no embed)
    UPDATED = "updated"      # Hash differs -> old chunks purged, file re-indexed


class FileManifest:
    """Lightweight JSON-backed record of each source PDF's last-indexed
    raw-byte hash."""

    def __init__(self, path: str = MANIFEST_PATH) -> None:
        """
        Args:
            path: Filesystem path to the manifest JSON file.
        """
        self.path = path
        self._data: Dict[str, str] = self._load()

    def _load(self) -> Dict[str, str]:
        manifest_path = Path(self.path)
        if not manifest_path.exists():
            logger.debug("Manifest file not found: %s (starting fresh)", self.path)
            return {}
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.error("Manifest is not a dict (got %s), resetting", type(data).__name__)
                return {}
            logger.info("Manifest loaded: %d file(s) tracked", len(data))
            return data
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not read manifest %s (%s); starting fresh.", self.path, e)
            return {}

    def save(self) -> bool:
        """Persist the in-memory manifest to disk as JSON (atomic write).

        Returns:
            True if successful, False otherwise.
        """
        try:
            manifest_path = Path(self.path)
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            temp_file = manifest_path.with_suffix(".json.tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)
            temp_file.replace(manifest_path)
            logger.info("Manifest saved: %d file(s) tracked -> %s", len(self._data), self.path)
            return True
        except OSError as e:
            logger.error("Cannot write manifest (%s): %s", self.path, e)
            return False

    def check_status(self, filename: str, current_hash: str) -> FileStatus:
        """Classify a file's status against the manifest. Read-only --
        does NOT write to the manifest. Call `commit()` after the file
        has actually been (re-)indexed successfully.

        Args:
            filename: Basename of the PDF file.
            current_hash: Freshly computed raw-byte SHA-256 hash.

        Returns:
            FileStatus.NEW, FileStatus.UNCHANGED, or FileStatus.UPDATED.
        """
        stored_hash = self._data.get(filename)
        if stored_hash is None:
            return FileStatus.NEW
        if stored_hash == current_hash:
            return FileStatus.UNCHANGED
        return FileStatus.UPDATED

    def commit(self, filename: str, file_hash: str) -> None:
        """Record a file's latest indexed hash. Call only after its
        chunks have been successfully processed into ChromaDB.

        Args:
            filename: Basename of the file just processed.
            file_hash: Freshly computed raw-byte hash for that file.
        """
        self._data[filename] = file_hash

    def remove(self, filename: str) -> None:
        """Remove a filename from the manifest (e.g. after deletion from disk).

        Args:
            filename: Basename of the source file to forget.
        """
        self._data.pop(filename, None)

    def known_files(self) -> Set[str]:
        """All filenames the manifest currently has a record for."""
        return set(self._data.keys())

    def find_by_hash(self, target_hash: str) -> Optional[str]:
        """Look up a filename already tracked under a given content hash.

        Used to recognize a "new" filename whose content is actually
        already indexed under a different filename (e.g. a rename, or
        a duplicate file), so it can be handled without re-chunking.

        Args:
            target_hash: Raw-byte SHA-256 hash to search for.

        Returns:
            The first filename found with that hash, or None if no
            tracked file currently has it.
        """
        for filename, stored_hash in self._data.items():
            if stored_hash == target_hash:
                return filename
        return None
