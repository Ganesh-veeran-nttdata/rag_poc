from pathlib import Path
import json
import torch
import numpy as np

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "bge-base-en-v1.5"

CHUNKS_FILE = ROOT / "processed_documents" / "sop_chunks.json"

torch.set_num_threads(2)

# Step 1: Load prepared SOP chunks
chunks = json.loads(
    CHUNKS_FILE.read_text(encoding="utf-8")
)

print("Total chunks loaded:", len(chunks))

# Step 2: Load the embedding model offline
model = SentenceTransformer(
    str(MODEL_PATH),
    device="cpu",
    local_files_only=True,
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

print("Model loaded successfully")

# Step 3: Collect document text
texts = [chunk["text"] for chunk in chunks]

# Step 4: Verify token lengths
for chunk in chunks:
    token_count = len(
        model.tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )
    )

    print(chunk["chunk_id"], "Tokens:", token_count)

    if token_count > model.max_seq_length:
        raise ValueError("Chunk exceeds model token limit")

# Step 5: Generate embeddings
embeddings = model.encode(
    texts,
    batch_size=3,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# Step 6: Validate embeddings
assert embeddings.shape == (len(chunks), 768)
assert np.isfinite(embeddings).all()
assert np.allclose(
    np.linalg.norm(embeddings, axis=1),
    1.0,
    atol=1e-5
)

print("Embedding shape:", embeddings.shape)

for chunk, embedding in zip(chunks, embeddings):
    print("-" * 50)
    print("Chunk ID:", chunk["chunk_id"])
    print("Process:", chunk["process"])
    print("Dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])

print("All SOP embeddings generated successfully")
import chromadb
from chromadb.config import Settings

DB_PATH = ROOT / "vector_store"

client = chromadb.PersistentClient(
    path=str(DB_PATH),
    settings=Settings(anonymized_telemetry=False)
)

print("ChromaDB initialized successfully")

collection = client.create_collection(
    name="synthetic_sops_bge_v1",
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine",
            "num_threads": 2
        }
    },
    metadata={
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "embedding_dimension": 768,
        "dataset": "synthetic"
    }
)

collection.add(
    ids=[chunk["chunk_id"] for chunk in chunks],
    embeddings=embeddings.tolist(),
    documents=[chunk["text"] for chunk in chunks],
    metadatas=[
        {
            "document_id": chunk["document_id"],
            "source": chunk["source"],
            "process": chunk["process"],
            "version": chunk["version"]
        }
        for chunk in chunks
    ]
)

assert collection.count() == len(chunks)

print("Collection:", collection.name)
print("Total records stored:", collection.count())
print("Database location:", DB_PATH)
print("ChromaDB ingestion completed successfully")