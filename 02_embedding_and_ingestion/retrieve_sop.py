from pathlib import Path

import torch
import chromadb

from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "bge-base-en-v1.5"
DB_PATH = ROOT / "vector_store"

torch.set_num_threads(2)

# Load the same embedding model
model = SentenceTransformer(
    str(MODEL_PATH),
    device="cpu",
    local_files_only=True,
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

# Connect to the existing database
client = chromadb.PersistentClient(
    path=str(DB_PATH),
    settings=Settings(anonymized_telemetry=False)
)

collection = client.get_collection(
    name="synthetic_sops_bge_v1",
    embedding_function=None
)

print("Stored SOP records:", collection.count())

# Sample retrieval question
question = "How long does an address change take?"

# BGE retrieval instruction
query = (
    "Represent this sentence for searching "
    "relevant passages: " + question
)

# Generate question embedding
question_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# Search ChromaDB
results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

print("\nQuestion:", question)

for i in range(len(results["ids"][0])):

    distance = results["distances"][0][i]
    similarity = 1 - distance

    print("-" * 60)
    print("Rank:", i + 1)
    print("Chunk ID:", results["ids"][0][i])
    print("Source:", results["metadatas"][0][i]["source"])
    print("Cosine similarity:", round(similarity, 4))
    print("Retrieved SOP:")
    print(results["documents"][0][i])

print("\nRetrieval completed successfully")