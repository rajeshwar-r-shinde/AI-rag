"""Entry point that wires together the full GPU-accelerated RAG
pipeline: PDF ingestion, cleaning, chunking, embedding, vector-store
persistence, and query answering.

Run with:
    python main.py -q "<question>"

Indexing is delta-based, driven entirely by a file-level manifest
(rag_pipeline/manifest.py) that tracks a SHA-256 hash of each PDF's
raw bytes in ./data/file_manifest.json.
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, List, Set

from dotenv import load_dotenv
from langchain_core.documents import Document

from rag_pipeline.config import PDF_DIR
from rag_pipeline.document_cleaner import HeaderFooterCleaner
from rag_pipeline.embeddings import EmbeddingManager
from rag_pipeline.gpu_utils import GPUMonitor
from rag_pipeline.llm import OllamaNotRunningError, get_llm
from rag_pipeline.logging_config import configure_logging, get_logger
from rag_pipeline.manifest import FileManifest, FileStatus
from rag_pipeline.pdf_loader import discover_pdf_paths, file_hash, load_documents_parallel
from rag_pipeline.rag_chains import rag_exe
from rag_pipeline.retriever import RAGRetriever
from rag_pipeline.text_splitter import split_documents_parallel
from rag_pipeline.vector_store import VectorStore

load_dotenv()
configure_logging()
logger = get_logger(__name__)


def classify_files(manifest: FileManifest, pdf_paths: List[Path]) -> Dict[str, dict]:
    """Compute each file's raw-byte hash and classify it against the
    manifest by filename, without parsing anything.

    Args:
        manifest: The loaded FileManifest.
        pdf_paths: Every PDF path currently on disk.

    Returns:
        Dict keyed by filename -> {"path", "hash", "status"}.
    """
    classification: Dict[str, dict] = {}
    for path in pdf_paths:
        h = file_hash(str(path))
        status = manifest.check_status(path.name, h)
        classification[path.name] = {"path": path, "hash": h, "status": status}
    return classification


def resolve_duplicates(
    manifest: FileManifest,
    vectorstore: VectorStore,
    classification: Dict[str, dict],
    deleted_candidates: Set[str],
) -> None:
    """For every NEW filename, check whether its content hash is
    already tracked under a different filename in the manifest. If so,
    resolve it without chunking. 

    Args:
        manifest: The loaded FileManifest.
        vectorstore: VectorStore to re-tag chunks in, for renames.
        classification: Output of classify_files(), mutated in place.
        deleted_candidates: Filenames in the manifest but missing from
            disk, mutated in place as renames are resolved.
    """
    for fname, info in classification.items():
        if info["status"] != FileStatus.NEW:
            continue

        original_fname = manifest.find_by_hash(info["hash"])
        if original_fname is None:
            continue

        if original_fname in deleted_candidates:
            vectorstore.rename_source(original_fname, fname)
            manifest.remove(original_fname)
            deleted_candidates.discard(original_fname)
            logger.info("'%s' is a rename of '%s' -- chunks re-tagged, no re-embedding.", fname, original_fname)
        else:
            logger.info("'%s' is a duplicate of '%s' -- skipping chunking.", fname, original_fname)

        manifest.commit(fname, info["hash"])
        manifest.save()
        info["status"] = FileStatus.UNCHANGED


def purge_deleted_files(manifest: FileManifest, vectorstore: VectorStore, deleted_filenames: Set[str]) -> None:
    """Remove chunks and manifest entries for files that were indexed
    previously, are no longer present on disk, and were not claimed by
    a rename in resolve_duplicates().

    Args:
        manifest: The loaded FileManifest.
        vectorstore: VectorStore to purge chunks from.
        deleted_filenames: Filenames to purge.
    """
    for fname in deleted_filenames:
        removed = vectorstore.delete_by_source(fname)
        manifest.remove(fname)
        manifest.save()
        logger.info("Deleted from disk: '%s' -- purged %d chunk(s) and removed from manifest.", fname, removed)


def process_file(
    fname: str,
    file_chunks: List[Document],
    status: FileStatus,
    vectorstore: VectorStore,
    embedding_manager: EmbeddingManager,
) -> None:
    """Index a single new/updated file's chunks into ChromaDB.

    Args:
        fname: Basename of the file being processed.
        file_chunks: This file's freshly split chunks.
        status: FileStatus.NEW or FileStatus.UPDATED.
        vectorstore: VectorStore to write into.
        embedding_manager: EmbeddingManager used to embed the chunks.
    """
    if status == FileStatus.UPDATED:
        removed = vectorstore.delete_by_source(fname)
        logger.info("'%s' changed -- purged %d chunk(s) from its previous version.", fname, removed)

    if not file_chunks:
        logger.warning("'%s': produced no chunks (empty or unreadable content).", fname)
        return

    texts = [chunk.page_content for chunk in file_chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vectorstore.add_documents(file_chunks, embeddings)
    logger.info("'%s': %d chunk(s) embedded and added.", fname, len(file_chunks))


def main() -> None:
    """Run the end-to-end delta-indexing and query pipeline."""

    parser = argparse.ArgumentParser(description="Ct-agent 1.0 AI Assistant")
    parser.add_argument("-q", "--question", required=True, help="The question to ask")
    args = parser.parse_args()

    logger.info("Starting RAG pipeline.")

    gpu_monitor = GPUMonitor()
    gpu_monitor.print_gpu_status("startup")

    vectorstore = VectorStore()
    embedding_manager = EmbeddingManager(gpu_monitor=gpu_monitor)
    manifest = FileManifest()

    pdf_paths = discover_pdf_paths(PDF_DIR)
    current_filenames = {p.name for p in pdf_paths}
    deleted_candidates = manifest.known_files() - current_filenames

    classification = classify_files(manifest, pdf_paths)
    resolve_duplicates(manifest, vectorstore, classification, deleted_candidates)
    purge_deleted_files(manifest, vectorstore, deleted_candidates)

    files_to_process = {
        fname: info for fname, info in classification.items()
        if info["status"] != FileStatus.UNCHANGED
    }

    logger.info(
        "Discovered %d PDF(s) on disk (%d deleted since last run). "
        "%d unchanged/duplicate (skipped), %d new/changed (will be processed).",
        len(pdf_paths), len(deleted_candidates),
        len(pdf_paths) - len(files_to_process), len(files_to_process),
    )

    if files_to_process:
        paths_to_load = [info["path"] for info in files_to_process.values()]
        documents_by_file = load_documents_parallel(paths_to_load)

        pooled_documents = [doc for docs in documents_by_file.values() for doc in docs]
        pooled_documents = HeaderFooterCleaner().clean(pooled_documents)
        chunks = split_documents_parallel(pooled_documents)

        chunks_by_file: Dict[str, List[Document]] = {}
        for chunk in chunks:
            chunks_by_file.setdefault(chunk.metadata["source_file"], []).append(chunk)

        for fname, info in files_to_process.items():
            process_file(
                fname=fname,
                file_chunks=chunks_by_file.get(fname, []),
                status=info["status"],
                vectorstore=vectorstore,
                embedding_manager=embedding_manager,
            )
            # Commit only after this file's chunks are safely in
            # ChromaDB, so a crash mid-run leaves it correctly marked
            # for retry rather than falsely "up to date".
            manifest.commit(fname, info["hash"])
            manifest.save()
    else:
        logger.info("No new or changed files; reusing existing embeddings.")

    gpu_monitor.print_gpu_status("after indexing")

    try:
        llm = get_llm()
        rag_retriever = RAGRetriever(vectorstore, embedding_manager)
        result = rag_exe(args.question, rag_retriever, llm, top_k=5, min_score=0.1, return_context=True)
    except OllamaNotRunningError as e:
        logger.error(str(e))
        sys.exit(1)

    logger.info("Query answered successfully.")
    print("\n--- RAG Answer ---")
    print(result["answer"])

    gpu_monitor.print_gpu_status("final")


if __name__ == "__main__":
    main()
