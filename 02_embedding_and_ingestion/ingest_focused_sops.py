from pathlib import Path
import json
import torch
import numpy as np
import chromadb

from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

torch.set_num_threads(2)

# Load prepared SOP chunks
chunks = json.loads(
    (ROOT / "processed_documents" / "sop_chunks.json")
    .read_text(encoding="utf-8")
)

# Load the embedding model offline
model = SentenceTransformer(
    str(ROOT / "models" / "bge-base-en-v1.5"),
    device="cpu",
    local_files_only=True,
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

# Prepare focused search text
focused_texts = []

for chunk in chunks:

    timeline = (
        chunk["text"]
        .split("Section 2", 1)[1]
        .split("Section 3", 1)[0]
        .strip()
    )

    focused_text = (
        f"Process: {chunk['process']}\n"
        f"Section 2{timeline}"
    )

    focused_texts.append(focused_text)

    print("Process:", chunk["process"])
    print("Search text:", focused_text)
    print("-" * 50)

# Generate improved embeddings
embeddings = model.encode(
    focused_texts,
    normalize_embeddings=True,
    convert_to_numpy=True
)

assert embeddings.shape == (len(chunks), 768)
assert np.isfinite(embeddings).all()

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(ROOT / "vector_store"),
    settings=Settings(anonymized_telemetry=False)
)

# Create a separate collection
collection = client.create_collection(
    name="synthetic_sops_bge_v2",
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
        "strategy": "focused_process_timeline",
        "dataset": "synthetic"
    }
)

# Store focused vectors with complete SOP text
collection.add(
    ids=[chunk["chunk_id"] for chunk in chunks],
    embeddings=embeddings.tolist(),
    documents=[chunk["text"] for chunk in chunks],
    metadatas=[
        {
            "document_id": chunk["document_id"],
            "source": chunk["source"],
            "process": chunk["process"],
            "version": chunk["version"],
            "search_text": focused_text
        }
        for chunk, focused_text in zip(
            chunks, focused_texts
        )
    ]
)

assert collection.count() == len(chunks)

print("=" * 50)
print("Collection:", collection.name)
print("Embedding shape:", embeddings.shape)
print("Records stored:", collection.count())
print("Focused SOP ingestion completed successfully")