import os
import faiss
import numpy as np
import orjson
import unicodedata
from datasets import load_dataset
from tokenizers import Tokenizer
import onnxruntime as ort
from huggingface_hub import hf_hub_download

INDEX_PATH = "faiss_index.bin"
METADATA_PATH = "metadata.json"
MODEL_ID = "Xenova/all-MiniLM-L6-v2"

def download_onnx_model():
    print("Downloading ONNX model and tokenizer...")
    model_path = hf_hub_download(repo_id=MODEL_ID, filename="onnx/model.onnx")
    tokenizer_path = hf_hub_download(repo_id=MODEL_ID, filename="tokenizer.json")
    return model_path, tokenizer_path

def normalize_text(text: str) -> str:
    """NFC Normalization to avoid Indic script mismatch traps."""
    return unicodedata.normalize('NFC', text)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = np.broadcast_to(np.expand_dims(attention_mask, -1), token_embeddings.shape)
    return np.sum(token_embeddings * input_mask_expanded, 1) / np.clip(input_mask_expanded.sum(1), a_min=1e-9, a_max=None)

def embed_texts(texts: list[str], session, tokenizer):
    encoded = tokenizer.encode_batch(texts)
    input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
    token_type_ids = np.array([e.type_ids for e in encoded], dtype=np.int64)
    
    ort_inputs = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'token_type_ids': token_type_ids
    }
    ort_outs = session.run(None, ort_inputs)
    
    embeddings = mean_pooling(ort_outs, attention_mask)
    # L2 normalization
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-9)
    return embeddings

def build_index():
    model_path, tokenizer_path = download_onnx_model()
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    tokenizer = Tokenizer.from_file(tokenizer_path)
    # Enable truncation & padding
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    
    print("Loading MSMARCO-XI dataset (subset)...")
    # For demo speed, we only load 1000 items from the English/Hindi subset
    ds = load_dataset("ai4bharat/MSMARCO-XI", "en", split="train", streaming=True)
    
    chunks = []
    metadata = []
    
    print("Processing & Embedding with ONNX...")
    batch_texts = []
    batch_meta = []
    
    for i, item in enumerate(ds):
        if i >= 1000:
            break
            
        doc_id = item.get("id", str(i))
        text = normalize_text(f"{item.get('title', '')} {item.get('text', '')}")
        
        # Token-aligned parent-child context preparation
        batch_texts.append(text)
        batch_meta.append({"doc_id": doc_id, "parent_context": text})
        
        if len(batch_texts) == 32:
            embs = embed_texts(batch_texts, session, tokenizer)
            chunks.append(embs)
            metadata.extend(batch_meta)
            batch_texts = []
            batch_meta = []
            print(f"Processed {i+1} documents...")

    if batch_texts:
        embs = embed_texts(batch_texts, session, tokenizer)
        chunks.append(embs)
        metadata.extend(batch_meta)
        
    all_embeddings = np.vstack(chunks)
    
    print("Building FAISS IndexBinaryFlat (Binary Quantization)...")
    # Binary Quantization: Threshold at 0
    binary_embeddings = (all_embeddings > 0).astype(np.uint8)
    packed = np.packbits(binary_embeddings, axis=1)
    
    dimension = packed.shape[1] * 8 # 384 dimensions
    index = faiss.IndexBinaryFlat(dimension)
    index.add(packed)
    
    faiss.write_index_binary(index, INDEX_PATH)
    with open(METADATA_PATH, "wb") as f:
        f.write(orjson.dumps(metadata))
        
    print(f"Index built with {len(metadata)} chunks and saved to {INDEX_PATH}")

if __name__ == "__main__":
    build_index()
