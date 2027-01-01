"""Centralised configuration constants for the RAG pipeline.

Keeping configuration in a single module avoids magic numbers and
string literals scattered across the codebase, and makes the pipeline
easy to tune without touching business logic.
"""

# Source and storage paths
PDF_DIR: str = "./pdf_files"
VECTOR_STORE_DIR: str = "./data/vector_store"
COLLECTION_NAME: str = "pdf_documents"

# Embedding model
EMBEDDING_MODEL_NAME: str = "BAAI/bge-base-en-v1.5"
EMBEDDING_BATCH_SIZE: int = 64

# Folder holding a local copy of the model above, e.g. "./models/bge-base-en-v1.5"
# (on Windows use r"C:\models\bge-base-en-v1.5"). Leave as "" to load by name
# from the Hugging Face cache, downloading it on first use.
LOCAL_EMBEDDING_MODEL_PATH: str = ""

# GPU for embeddings:
#   None  = auto-detect (default): GPU if available, otherwise CPU
#   True  = use the GPU; falls back to CPU with a warning if none is found
#   False = always use the CPU
USE_GPU: bool | None = None

# LLM (Ollama)
LLM_MODEL_NAME: str = "qwen3.5-4b "
LLM_OLLAMA_HOST: str = "http://127.0.0.1:11434"
LLM_TEMPERATURE: float = 0.0
LLM_NUM_PREDICT: int = 1024 

# Chunking
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200

# Header/footer detection
HEADER_FOOTER_N_LINES: int = 3
HEADER_FOOTER_THRESHOLD: float = 0.4
HEADER_FOOTER_MIN_PAGES: int = 5

# Retrieval
DEFAULT_TOP_K: int = 5
DEFAULT_SCORE_THRESHOLD: float = 0.0

# Delta indexing (file-level manifest)
MANIFEST_PATH: str = "./data/file_manifest.json"
