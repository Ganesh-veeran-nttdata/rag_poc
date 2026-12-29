from pathlib import Path
import json
import re
import torch
import chromadb

from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

torch.set_num_threads(2)

model = SentenceTransformer(
    str(ROOT / "models" / "bge-base-en-v1.5"),
    device="cpu",
    local_files_only=True,
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

client = chromadb.PersistentClient(
    path=str(ROOT / "vector_store"),
    settings=Settings(anonymized_telemetry=False)
)

collection = client.get_collection(
    name="synthetic_sops_bge_v2",
    embedding_function=None
)

# Synthetic process identification rules
PROCESS_PATTERNS = {
    "Address Change": r"\baddress\b",
    "Email Update": r"\be[- ]?mail\b",
    "Mobile Number Change": r"\b(mobile|phone|telephone)\s+number\b"
}


def identify_process(question):

    matches = [
        process
        for process, pattern in PROCESS_PATTERNS.items()
        if re.search(pattern, question, re.IGNORECASE)
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def retrieve_sop(question):

    process = identify_process(question)

    if process is None:
        return {
            "status": "REVIEW",
            "reason": "Unknown or ambiguous process",
            "evidence": []
        }

    # Current POC supports timeline questions only
    if not re.search(
        r"\b(how long|turnaround|when|timeline|how many days)\b",
        question,
        re.IGNORECASE
    ):
        return {
            "status": "REVIEW",
            "reason": "Question outside current audit scope",
            "evidence": []
        }

    query = (
        "Represent this sentence for searching "
        "relevant passages: " + question
    )

    embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[embedding.tolist()],
        where={"process": process},
        n_results=1,
        include=["documents", "metadatas", "distances"]
    )

    if not results["ids"][0]:
        return {
            "status": "REVIEW",
            "reason": "No matching SOP found",
            "evidence": []
        }

    metadata = results["metadatas"][0][0]

    return {
        "status": "CANDIDATE_FOUND",
        "process": process,
        "evidence": [
            {
                "chunk_id": results["ids"][0][0],
                "document_id": metadata["document_id"],
                "source": metadata["source"],
                "version": metadata["version"],
                "similarity": round(
                    1 - results["distances"][0][0], 4
                ),
                "text": results["documents"][0][0]
            }
        ]
    }


# Test the retrieval function
if __name__ == "__main__":

    test_file = next(
        (ROOT / "synthetic_data").rglob(
            "retrieval_test_questions.json"
        )
    )

    test_cases = json.loads(
        test_file.read_text(encoding="utf-8-sig")
    )

    passed = 0

    for case in test_cases:

        result = retrieve_sop(case["question"])

        print("=" * 60)
        print("Test:", case["query_id"])
        print("Question:", case["question"])
        print("Status:", result["status"])

        expected = case["expected_document_id"]

        if result["evidence"]:

            evidence = result["evidence"][0]

            print("Process:", result["process"])
            print("Source:", evidence["source"])
            print("Similarity:", evidence["similarity"])

            success = (
                evidence["document_id"] == expected
                and case["expected_answer"] is not None
                and case["expected_answer"].lower()
                in evidence["text"].lower()
            )

        else:

            print("Reason:", result["reason"])

            success = (
                expected is None
                and result["status"] == "REVIEW"
            )

        if success:
            passed += 1
            print("Result: PASS")
        else:
            print("Result: FAIL")

    print("=" * 60)
    print("Tests passed:", passed, "/", len(test_cases))