# RAG Pipeline (GPU-accelerated)

A modular Retrieval-Augmented Generation (RAG) pipeline that indexes PDF
documents into a persistent ChromaDB vector store and answers questions
against them using a local Ollama LLM.

## Project Layout

```text
ct-agent/
├── main.py                         # Entry point — wires the full pipeline together
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── pdf_files/                      # Place source PDFs here
└── rag_pipeline/                   # Installable package
    ├── __init__.py                 # Package exports
    ├── config.py                   # Central configuration constants
    ├── logging_config.py           # Centralized logging setup
    ├── gpu_utils.py                # GPU detection & VRAM statistics
    ├── document_cleaner.py         # Header/Footer cleanup
    ├── pdf_loader.py               # Parallel PDF loading
    ├── text_splitter.py            # Parallel chunking
    ├── embeddings.py               # SentenceTransformer embeddings
    ├── vector_store.py             # ChromaDB wrapper
    ├── retriever.py                # Similarity search retriever
    ├── llm.py                      # ChatOllama configuration
    └── rag_chains.py               # RAG execution pipeline
```

## Features

- GPU-accelerated embeddings using Sentence Transformers
- Persistent ChromaDB vector storage
- Automatic PDF ingestion and indexing
- Incremental indexing (skips already indexed PDFs)
- Local inference using Ollama
- Modular and extensible architecture
- Structured logging throughout the application

## Prerequisites

- Ubuntu-24.04
- Python 3.12+
- NVIDIA GPU (optional but recommended)
- CUDA-compatible drivers (for GPU acceleration)
- Internet connectivity for initial model downloads 

## Setup

### 1. Clone and enter the project

```bash
git clone --branch=feat_65088_ct-agent git@ssh.dev.azure.com:v3/ABB-PAMA-BVL/GCPro%20Config%20Tool/ct-agent 
cd ct-agent
```

### 2. Install the python package manager

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 3. Create a virtual environment

```bash
uv venv
```

### 4. Activate the virtual environment

```bash
source .venv/bin/activate
```

### 5. Install Python dependencies

```bash
uv sync
```

### 6. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### 7. Download the Qwen model

```bash
ollama run qwen3:0.6b
```

The first run downloads the model locally.

### 8. Start the Ollama service

```bash
ollama serve
```

Leave this terminal running.

### 9. Run the RAG pipeline

Open a new terminal:

```bash
cd ct-agent
source .venv/bin/activate

python3 main.py
```

## Usage

1. Place PDF files inside:

```text
pdf_files/
```

2. Run the pipeline:

```bash
python3 main.py
```

The pipeline will:

1. Detect GPU availability.
2. Load PDF documents.
3. Clean extracted content.
4. Split documents into chunks.
5. Generate embeddings.
6. Store embeddings in ChromaDB.
7. Retrieve relevant chunks for queries.
8. Generate answers using Ollama + Qwen.

## Configuration

All configurable values are maintained in:

```text
rag_pipeline/config.py
```

Examples include:

- Embedding model
- Chunk size
- Chunk overlap
- ChromaDB paths
- Retrieval parameters
- LLM configuration

## Programmatic Usage

```python
python main.py -q "What is a process gas chromatograph?"
```

## Troubleshooting

### Ollama command not found after reinstall

If Ollama was previously installed using Snap and later installed using:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

clear Bash's cached command location:

```bash
hash -r
```

Verify:

```bash
type ollama
```

Expected:

```text
ollama is /usr/local/bin/ollama
```

### Verify Ollama Service

```bash
systemctl status ollama
```

### Verify Installed Model

```bash
ollama list
```

### Verify Ollama API

```bash
curl http://localhost:11434/api/tags
```

## Logging

The application uses Python's standard logging framework with a consistent format:

```text
timestamp | level | logger | message
```

All modules log through the centralized configuration in:

```text
rag_pipeline/logging_config.py
```

## Configuration

For using Custom Qwen model, download a local copy of .GGUF file (ex.Qwen_Qwen3.5-4B-Q6_K_L.gguf) and create a Modelfile with below contents

```Modelfile
FROM Qwen_Qwen3.5-4B-Q6_K_L.gguf
#PARAMETER num_ctx 32768
```
And run the model using

```text

```

For offline use, download a local copy of the model with the command below, then set the path to ./models/bge-base-en-v1.5

```text
python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-base-en-v1.5').save('./models/bge-base-en-v1.5')"
```
