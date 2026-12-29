import re
from time import perf_counter
from functools import lru_cache
from threading import RLock

import numpy as np

from retrieve_word_sops import (
    get_retriever as get_baseline_retriever,
    extract_body,
)

CANDIDATE_POOL_SIZE = 20
HYBRID_WEIGHT = 0.60
BODY_SEMANTIC_WEIGHT = 0.40

PROCEDURE_PATTERN = re.compile(
    r"\b(procedure|steps?|instructions|how to|how do)\b",
    re.IGNORECASE,
)

CONTEXT_SECTIONS = {
    "scope", "introduction", "purpose",
    "overview", "objective",
}


class EvidenceReranker:

    def __init__(self):
        self.base = get_baseline_retriever()
        self.model = self.base.model
        self.config = self.base.config
        self.collection = self.base.collection
        self.records = self.base.records
        self.record_count = self.base.record_count
        self.lock = RLock()

        print("Preparing body embedding cache...")
        started = perf_counter()

        ids = list(self.records)

        if not ids:
            raise ValueError("No searchable records found")

        bodies = [
            extract_body(self.records[cid]["text"]).strip()
            for cid in ids
        ]

        vectors = self.model.encode(
            bodies,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError("Invalid cached embedding shape")

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid cached embeddings")

        self.body_vectors = {
            str(cid): vector
            for cid, vector in zip(ids, vectors)
        }

        print(f"Cached records: {len(self.body_vectors)}")
        print(f"Cache preparation: {perf_counter() - started:.2f} seconds")


    @staticmethod
    def structure_adjustment(question, section, body):

        section = str(section or "").strip().lower()

        if PROCEDURE_PATTERN.search(question):

            if section in CONTEXT_SECTIONS:
                if len(body.split()) < 50:
                    return -0.06

            if re.search(
                r"\b(procedure|procedures|steps|instructions)\b",
                section,
            ):
                return 0.03

        return 0.0

    def rerank_candidates(
        self, question, query_vector, candidates, top_k
    ):

        if not candidates:
            return []

        bodies = [
            extract_body(item["text"]).strip()
            for item in candidates
        ]

        vectors = np.stack([
            self.body_vectors[str(item["chunk_id"])]
            for item in candidates
        ])

        vectors = np.asarray(vectors, dtype=np.float32)
        query_vector = np.asarray(
            query_vector, dtype=np.float32
        ).reshape(-1)

        if vectors.ndim != 2:
            raise ValueError("Invalid embedding shape")

        if vectors.shape[1] != query_vector.size:
            raise ValueError("Embedding dimension mismatch")

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid candidate embeddings")

        if not np.isfinite(query_vector).all():
            raise ValueError("Invalid query embedding")

        similarities = np.clip(
            vectors @ query_vector, -1.0, 1.0
        )

        ranked = []

        for candidate, body, similarity in zip(
            candidates, bodies, similarities
        ):

            item = dict(candidate)

            adjustment = self.structure_adjustment(
                question, item.get("section"), body
            )

            score = (
                HYBRID_WEIGHT * float(item["hybrid_score"])
                + BODY_SEMANTIC_WEIGHT * float(similarity)
                + adjustment
            )

            item["body_similarity"] = round(
                float(similarity), 4
            )
            item["structure_adjustment"] = adjustment
            item["rerank_score"] = round(score, 4)

            ranked.append(item)

        ranked.sort(
            key=lambda item: (
                -item["rerank_score"],
                str(item["chunk_id"]),
            )
        )

        ranked = ranked[:top_k]

        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank

        return ranked

    def retrieve(self, question, top_k=3):

        if not isinstance(question, str):
            raise TypeError("Question must be a string")

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        if type(top_k) is not int:
            raise TypeError("top_k must be an integer")

        if not 1 <= top_k <= CANDIDATE_POOL_SIZE:
            raise ValueError("top_k must be between 1 and 20")

        with self.lock:

            result = dict(
                self.base.retrieve(
                    question,
                    top_k=CANDIDATE_POOL_SIZE,
                )
            )

            result["retriever_version"] = "body_reranking_cached_v2"

            evidence = result.get("evidence", [])
            review_evidence = result.get("review_evidence", [])

            if not evidence and not review_evidence:
                return result

            query_vector = self.base.embed_query(question)

            result["evidence"] = self.rerank_candidates(
                question, query_vector, evidence, top_k
            )

            result["review_evidence"] = self.rerank_candidates(
                question, query_vector, review_evidence, top_k
            )

            return result


@lru_cache(maxsize=1)
def get_retriever():
    return EvidenceReranker()


def retrieve_sop(question, top_k=3):
    return get_retriever().retrieve(question, top_k=top_k)
