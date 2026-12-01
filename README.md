# Speculative Binary-Quantized RAG Server (`rag-in-goa`)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Framework-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Low-latency Retrieval-Augmented Generation (RAG) inference service engineered for **memory-efficient binary vector retrieval**, **Indic/multilingual Unicode robustness**, and **bounded-latency fallback control**.

---

## Architecture & Engineering Design

### 1. Offline Indexing & 1-Bit Binary Vector Compression (`backend/ingest.py`)
- **Embedding Model:** Local ONNX Runtime inference (`Xenova/all-MiniLM-L6-v2` with explicit `CPUExecutionProvider`) computing attention-masked mean pooling and $L_2$ normalization.
- **Unicode Normalization:** Applies `unicodedata.normalize('NFC', ...)` prior to tokenization to eliminate Indic/multilingual diacritic normalization mismatches.
- **Binary Quantization (`32x` vector compression):** Converts 384-D FP32 embeddings via `(emb > 0).astype(np.uint8)` + `np.packbits` into compact binary codes indexed in **`faiss.IndexBinaryFlat(384)`**, alongside `orjson`-serialized metadata.
- **Dataset:** Indexes passages streamed from `ai4bharat/MSMARCO-XI`.

### 2. Asynchronous Inference & Speculative Prefetch (`backend/server.py`)
- **Warmup Lifecycle:** Uses FastAPI `lifespan` management to preload ONNX Runtime sessions, `faiss_index.bin`, and shared `httpx.AsyncClient` connection pools (`winloop` supported when available).
- **Speculative Partial-Query Retrieval:** Supports `is_partial` streaming context prefetch alongside STT hallucination filtering.
- **Parallel Safety & Timeout Circuit Breaker:** Dispatches non-blocking `asyncio.create_task(check_toxicity(...))` in parallel with retrieval/generation (`llama3-8b-8192` via `GROQ_API_KEY` environment variable) and enforces a strict 2-second timeout fallback.

---

## Project Structure

```plaintext
rag-in-goa/
├── backend/
│   ├── ingest.py         # ONNX embedding, NFC normalization & 1-bit FAISS binary indexer
│   ├── server.py         # FastAPI lifespan server, speculative prefetch & async toxicity/circuit-breaker
│   ├── main.py           # Service entrypoint
│   └── requirements.txt  # Python runtime dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/ahkharsha/rag-in-goa.git
cd rag-in-goa/backend
pip install -r requirements.txt

# 1. Build 1-bit binary FAISS index
python ingest.py

# 2. Configure API key via environment variable and start server
export GROQ_API_KEY="your_key_here"
python main.py
```

---

## License

Released under the [MIT License](./LICENSE).
