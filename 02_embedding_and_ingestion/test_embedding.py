from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "bge-base-en-v1.5"

torch.set_num_threads(2)

print("Loading embedding model offline...")

model = SentenceTransformer(
    str(MODEL_PATH),
    device="cpu",
    local_files_only=True,
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

text = "Address change takes three working days."

embedding = model.encode(
    text,
    normalize_embeddings=True
)

print("Model loaded successfully")
print("Input text:", text)
print("Embedding dimensions:", embedding.shape)
print("First 10 values:", embedding[:10])