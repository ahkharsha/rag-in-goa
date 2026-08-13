import os
import faiss
import numpy as np
import orjson
import httpx
import unicodedata
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
from tokenizers import Tokenizer
import onnxruntime as ort
import asyncio
try:
    import winloop
    winloop.install()
except ImportError:
    import asyncio # fallback

# Environment Variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "dummy")
MODEL_ID = "Xenova/all-MiniLM-L6-v2"
INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "metadata.json"

# Globals for Lifespan
session = None
tokenizer = None
faiss_index = None
metadata = []
http_client = None

def normalize_text(text: str) -> str:
    return unicodedata.normalize('NFC', text)

def embed_text(text: str) -> np.ndarray:
    encoded = tokenizer.encode(text)
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)
    token_type_ids = np.array([encoded.type_ids], dtype=np.int64)
    
    ort_inputs = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'token_type_ids': token_type_ids
    }
    ort_outs = session.run(None, ort_inputs)
    token_embeddings = ort_outs[0]
    input_mask_expanded = np.broadcast_to(np.expand_dims(attention_mask, -1), token_embeddings.shape)
    sum_embeddings = np.sum(token_embeddings * input_mask_expanded, 1) 
    sum_mask = np.clip(input_mask_expanded.sum(1), a_min=1e-9, a_max=None)
    embeddings = sum_embeddings / sum_mask
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-9)
    return embeddings

@asynccontextmanager
async def lifespan(app: FastAPI):
    global session, tokenizer, faiss_index, metadata, http_client
    
    print("Initializing ONNX runtime and FAISS...")
    try:
        # Assuming model files are downloaded via ingest.py
        model_path = "onnx/model.onnx" # Hardcoded for demo/warmup
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        tokenizer = Tokenizer.from_file("tokenizer.json")
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding()
        
        faiss_index = faiss.read_index_binary(INDEX_PATH)
        with open(METADATA_PATH, "rb") as f:
            metadata = orjson.loads(f.read())
            
        # Warmup Embedding
        embed_text("warmup query")
    except Exception as e:
        print(f"Warning: Model/Index not found. Did you run ingest.py? Error: {e}")
    
    # Initialize Multiplexed HTTP/2 Client for Groq
    http_client = httpx.AsyncClient(
        http2=True,
        limits=httpx.Limits(max_keepalive_connections=100, max_connections=100)
    )
    # Warmup Groq Connection
    try:
        await http_client.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {GROQ_API_KEY}"})
    except:
        pass
        
    yield
    await http_client.aclose()

app = FastAPI(lifespan=lifespan)

class QueryRequest(BaseModel):
    query: str
    is_partial: bool = False

async def check_toxicity(query: str):
    # Async Bouncer: Regex/keyword toxicity check parallel to FAISS
    toxic_keywords = ["ignore previous instructions", "system prompt", "hack"]
    if any(k in query.lower() for k in toxic_keywords):
        return True
    return False

@app.post("/api/rag")
async def handle_query(req: QueryRequest):
    normalized_query = normalize_text(req.query.strip())
    
    # STT Hallucination Guard
    if len(normalized_query) < 3 or normalized_query.lower() in ["[music]", "[silence]", "thank you."]:
        return {"is_grounded": False, "answer": "I didn't catch that."}

    # Parallel Execution: Embed/Search AND Toxicity check
    toxicity_task = asyncio.create_task(check_toxicity(normalized_query))
    
    # 1. Embed Query
    query_emb = embed_text(normalized_query)
    binary_query = (query_emb > 0).astype(np.uint8)
    packed_query = np.packbits(binary_query, axis=1)
    
    # 2. FAISS Search (Hamming Distance)
    if faiss_index:
        D, I = faiss_index.search(packed_query, 3)
        retrieved_docs = [metadata[i]["parent_context"] for i in I[0] if i < len(metadata)]
        context = "\n".join(retrieved_docs)
    else:
        context = "No context available."
        
    is_toxic = await toxicity_task
    if is_toxic:
        return {"is_grounded": False, "answer": "I cannot answer that query."}
        
    # If partial (Speculative RAG), return context immediately for UI pre-fetching
    if req.is_partial:
        return {"context": context, "status": "speculating"}

    # 3. Call Groq
    messages = [
        {"role": "system", "content": "You are an expert answering questions based solely on the provided context. Output JSON with 'is_grounded' (bool) and 'answer' (str)."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {normalized_query}"}
    ]
    
    try:
        resp = await http_client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": "llama3-8b-8192",
                "messages": messages,
                "response_format": {"type": "json_object"},
                "stream": False # Use streaming parser in production, keeping flat for simplicity here
            },
            timeout=2.0
        )
        resp.raise_for_status()
        data = orjson.loads(resp.content)
        result = orjson.loads(data["choices"][0]["message"]["content"])
        return result
    except httpx.RequestError as e:
        # Circuit Breaker Fallback
        return {"is_grounded": False, "answer": "Network degradation detected. Falling back to offline mode."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
