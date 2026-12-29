import os
import json
import re
from pathlib import Path
from functools import lru_cache

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import torch
import chromadb
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    ROOT / "processed_documents" / "active_collection.json"
)

DB_PATH = ROOT / "vector_store"

SEMANTIC_WEIGHT = 0.75
KEYWORD_WEIGHT = 0.25

MIN_SIMILARITY = 0.60
MIN_KEYWORD_SCORE = 0.025

CANDIDATE_COUNT = 40
DEFAULT_TOP_K = 3

torch.set_num_threads(4)


# ==========================================
# TEXT PROCESSING
# ==========================================

def normalize_text(text):
    return re.sub(
        r"\s+", " ", str(text)
    ).strip().lower()


def extract_body(text):
    parts = text.split("\n\n", 1)
    return parts[-1].strip()


def is_useful_content(text, metadata):

    if metadata.get("content_type") == "heading":
        return False

    body = extract_body(text)

    if not body:
        return False

    # Exclude obvious introductory boilerplate
    if (
        len(body.split()) < 25
        and re.search(
            r"\b(this document|this procedure)\s+"
            r"(contains|describes|outlines|provides)\b",
            body,
            re.IGNORECASE
        )
    ):
        return False

    return True


# ==========================================
# RETRIEVAL ENGINE
# ==========================================

class SOPRetriever:

    def __init__(self):

        if not CONFIG_PATH.exists():
            raise FileNotFoundError(
                "Active collection configuration not found."
            )

        self.config = json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        )

        self.model = SentenceTransformer(
            str(ROOT / "models" / self.config["model"]),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True}
        )

        self.client = chromadb.PersistentClient(
            path=str(DB_PATH)
        )

        self.collection = self.client.get_collection(
            name=self.config["collection"],
            embedding_function=None
        )

        self.record_count = self.collection.count()

        if self.record_count != self.config["records"]:
            raise RuntimeError(
                "Database record count mismatch."
            )

        if self.record_count == 0:
            raise RuntimeError("Collection is empty.")

        self.build_keyword_index()


    # ======================================
    # BUILD LOCAL KEYWORD INDEX
    # ======================================

    def build_keyword_index(self):

        records = self.collection.get(
            include=["documents", "metadatas"]
        )

        self.records = {}
        self.ids = []
        corpus = []

        for chunk_id, text, meta in zip(
            records["ids"],
            records["documents"],
            records["metadatas"]
        ):

            if not is_useful_content(text, meta):
                continue

            self.records[chunk_id] = {
                "text": text,
                "metadata": meta
            }

            self.ids.append(chunk_id)

            corpus.append(
                normalize_text(
                    f"{meta.get('section', '')} "
                    f"{extract_body(text)}"
                )
            )

        if not corpus:
            raise RuntimeError("No searchable content found.")

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b"
        )

        self.keyword_matrix = (
            self.vectorizer.fit_transform(corpus)
        )


    # ======================================
    # GENERATE QUERY EMBEDDING
    # ======================================

    def embed_query(self, question):

        query = (
            "Represent this sentence for searching "
            "relevant passages: " + question
        )

        tokens = self.model.tokenizer.encode(query)

        if len(tokens) > self.model.max_seq_length:
            raise ValueError("Question is too long.")

        vector = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        if not np.isfinite(vector).all():
            raise ValueError("Invalid query embedding.")

        return vector


    # ======================================
    # SEMANTIC SEARCH
    # ======================================

    def semantic_search(self, vector):

        results = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(
                CANDIDATE_COUNT,
                self.record_count
            ),
            where={
                "content_type": {"$ne": "heading"}
            },
            include=["distances"]
        )

        return {
            chunk_id: float(1 - distance)
            for chunk_id, distance in zip(
                results["ids"][0],
                results["distances"][0]
            )
            if chunk_id in self.records
        }


    # ======================================
    # KEYWORD SEARCH
    # ======================================

    def keyword_search(self, question):

        query_vector = self.vectorizer.transform(
            [normalize_text(question)]
        )

        scores = (
            self.keyword_matrix @ query_vector.T
        ).toarray().ravel()

        return {
            chunk_id: float(score)
            for chunk_id, score in zip(self.ids, scores)
        }


    # ======================================
    # HYBRID SEARCH AND RANKING
    # ======================================

    def retrieve(self, question, top_k=DEFAULT_TOP_K):

        question = question.strip()

        if not question:
            raise ValueError("Please enter a question.")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        vector = self.embed_query(question)

        semantic = self.semantic_search(vector)
        keyword = self.keyword_search(question)

        keyword_candidates = sorted(
            (key for key in keyword if keyword[key] > 0),
            key=keyword.get,
            reverse=True
        )[:CANDIDATE_COUNT]

        # Include keyword matches missed by vector search
        missing = [
            key for key in keyword_candidates
            if key not in semantic
        ]

        if missing:

            extra = self.collection.get(
                ids=missing,
                include=["embeddings"]
            )

            for chunk_id, embedding in zip(
                extra["ids"], extra["embeddings"]
            ):

                semantic[chunk_id] = float(
                    np.dot(vector, embedding)
                )

        candidates = []

        for chunk_id, similarity in semantic.items():

            record = self.records[chunk_id]
            meta = record["metadata"]

            keyword_score = keyword.get(chunk_id, 0.0)

            if similarity < MIN_SIMILARITY:
                continue

            if keyword_score < MIN_KEYWORD_SCORE:
                continue

            hybrid_score = (
                SEMANTIC_WEIGHT * similarity
                + KEYWORD_WEIGHT * keyword_score
            )

            requires_review = bool(
                meta.get("requires_validation", True)
            )

            candidates.append({
                "chunk_id": chunk_id,
                "source": meta["source"],
                "section": meta.get("section", ""),
                "content_type": meta["content_type"],
                "chunk_number": meta["chunk_number"],
                "similarity": round(similarity, 4),
                "keyword_score": round(keyword_score, 4),
                "hybrid_score": round(hybrid_score, 4),
                "requires_validation": requires_review,
                "positions": json.loads(
                    meta.get("positions", "[]")
                ),
                "image_ids": json.loads(
                    meta.get("image_ids", "[]")
                ),
                "table_number": meta.get("table_number", ""),
                "row_number": meta.get("row_number", ""),
                "text": record["text"]
            })

        candidates.sort(
            key=lambda x: (
                -x["hybrid_score"],
                x["chunk_id"]
            )
        )

        evidence = []
        review_evidence = []
        seen = set()

        for item in candidates:

            key = (
                item["source"],
                normalize_text(extract_body(item["text"])),
                item["requires_validation"]
            )

            if key in seen:
                continue

            seen.add(key)

            if item["requires_validation"]:
                target = review_evidence
            else:
                target = evidence

            if len(target) < top_k:
                item["rank"] = len(target) + 1
                target.append(item)

        if evidence:
            status = "CANDIDATES_FOUND"
            message = "Relevant candidate passages retrieved."

        elif review_evidence:
            status = "REVIEW"
            message = "Only unverified evidence is available."

        else:
            status = "REVIEW"
            message = "No sufficiently relevant SOP found."

        return {
            "question": question,
            "status": status,
            "message": message,
            "evidence": evidence,
            "review_evidence": review_evidence
        }


# ==========================================
# REUSABLE FUNCTIONS FOR UI AND API
# ==========================================

@lru_cache(maxsize=1)
def get_retriever():
    return SOPRetriever()


def retrieve_sop(question, top_k=DEFAULT_TOP_K):
    return get_retriever().retrieve(question, top_k)


# ==========================================
# TERMINAL DISPLAY
# ==========================================

def display_results(result):

    print("\n" + "=" * 65)
    print("Status:", result["status"])
    print("Message:", result["message"])

    for item in result["evidence"]:

        print("-" * 65)
        print("Rank:", item["rank"])
        print("Source:", item["source"])
        print("Section:", item["section"])
        print("Type:", item["content_type"])
        print("Semantic score:", item["similarity"])
        print("Keyword score:", item["keyword_score"])
        print("Hybrid score:", item["hybrid_score"])

        print("\nRetrieved content:")
        print(item["text"])

    print("-" * 65)

    print(
        "Unverified candidates:",
        len(result["review_evidence"])
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("Loading offline retrieval system...")

    engine = get_retriever()

    print("\n===== SOP HYBRID RETRIEVAL SYSTEM =====")
    print("Collection:", engine.config["collection"])
    print("Total records:", engine.record_count)
    print("Searchable records:", len(engine.records))
    print("Retrieval engine ready.")

    while True:

        try:
            question = input(
                "\nEnter question (or exit): "
            ).strip()

            if question.lower() in ("exit", "quit"):
                break

            if not question:
                continue

            result = retrieve_sop(question)
            display_results(result)

        except KeyboardInterrupt:
            break

        except Exception as error:
            print("Error:", error)