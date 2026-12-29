import os
import json
import hashlib
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import torch
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

MODEL = Path('F:\\RAG POC\\models') / "bge-base-en-v1.5"
INPUT = ROOT / "processed_documents" / "word_chunks.json"
DB_PATH = ROOT / "vector_store"

BATCH_SIZE = 16
torch.set_num_threads(4)

raw = INPUT.read_bytes()
chunks = json.loads(raw.decode("utf-8-sig"))

if not chunks:
    raise ValueError("No chunks found.")

ids = [c["chunk_id"] for c in chunks]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate chunk IDs found.")

version = hashlib.sha256(raw).hexdigest()[:12]
COLLECTION = f"word_sops_bge_{version}"

print("Total chunks:", len(chunks))
print("Loading BGE model offline...")

model = SentenceTransformer(
    str(MODEL),
    device="cpu",
    local_files_only=True,
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

print("Model loaded successfully")

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name=COLLECTION,
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine",
            "num_threads": 2
        }
    }
)

for start in range(0, len(chunks), BATCH_SIZE):

    batch = chunks[start:start + BATCH_SIZE]

    texts = [c["text"] for c in batch]

    if any(
        len(model.tokenizer.encode(t)) > model.max_seq_length
        for t in texts
    ):
        raise ValueError("Model token limit exceeded.")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    if embeddings.shape != (len(batch), 768):
        raise ValueError("Invalid embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    metadata = []

    for c in batch:
        metadata.append({
            "source": c["source_document"],
            "section": c["section"] or "",
            "chunk_number": c["chunk_number"],
            "content_type": c["content_type"],
            "token_count": c["token_count"],
            "positions": json.dumps(c["positions"]),
            "image_ids": json.dumps(c["image_ids"]),
            "table_number": str(c.get("table_number") or ""),
            "row_number": str(c.get("row_number") or ""),
            "requires_validation": c["requires_validation"]
        })

    collection.upsert(
        ids=[c["chunk_id"] for c in batch],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=metadata
    )

    print(f"Processed: {start + len(batch)}/{len(chunks)}")

stored = collection.count()

if stored != len(chunks):
    raise RuntimeError("Record count mismatch.")

stored_ids = set(collection.get(include=[])["ids"])

if stored_ids != set(ids):
    raise RuntimeError("Stored IDs do not match input.")

config = {
    "collection": COLLECTION,
    "model": MODEL.name,
    "dimensions": 768,
    "records": stored
}

config_path = ROOT / "processed_documents" / "active_collection.json"

temp = config_path.with_suffix(".tmp")
temp.write_text(json.dumps(config, indent=2), encoding="utf-8")
temp.replace(config_path)

print("\n========== INGESTION SUMMARY ==========")
print("Collection:", COLLECTION)
print("Model:", MODEL.name)
print("Dimensions: 768")
print("Total chunks:", len(chunks))
print("Stored records:", stored)
print("Distance metric: cosine")
print("Record validation: PASS")
print("Ingestion completed successfully")