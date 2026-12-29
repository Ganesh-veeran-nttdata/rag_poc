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



import hashlib
import json
import os
import tempfile
from pathlib import Path
from importlib.metadata import version
from zipfile import BadZipFile


def load_body_cache(engine):

    started = perf_counter()
    root = Path(__file__).resolve().parents[1]

    cache_dir = root / "cache" / "body_embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_dir = root / "models" / engine.config["model"]

    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)

    ids = sorted(engine.records)

    if not ids:
        raise ValueError("No searchable records found")

    dimensions = int(engine.config["dimensions"])

    bodies = [
        extract_body(engine.records[cid]["text"]).strip()
        for cid in ids
    ]

    digest = hashlib.sha256()

    settings = {
        "schema": "body_cache_v1",
        "model": engine.config["model"],
        "dimensions": dimensions,
        "normalized": True,
        "sentence_transformers": version("sentence-transformers"),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "device": str(engine.model.device),
    }

    digest.update(json.dumps(
        settings, sort_keys=True
    ).encode("utf-8"))

    for path in sorted(model_dir.rglob("*")):

        if not path.is_file():
            continue

        digest.update(
            str(path.relative_to(model_dir)).encode("utf-8")
        )

        with path.open("rb") as file:
            for block in iter(lambda: file.read(1048576), b""):
                digest.update(block)

    for cid, body in zip(ids, bodies):
        digest.update(json.dumps(
            [cid, body], ensure_ascii=False
        ).encode("utf-8"))

    fingerprint = digest.hexdigest()

    cache_file = cache_dir / f"{fingerprint}.npz"

    def validate(vectors):

        if vectors.shape != (len(ids), dimensions):
            raise ValueError("Cache dimension mismatch")

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid cached vectors")

        if not np.allclose(
            np.linalg.norm(vectors, axis=1),
            1.0,
            atol=0.001,
        ):
            raise ValueError("Invalid vector normalization")

    vectors = None

    if cache_file.exists():

        try:
            with np.load(cache_file, allow_pickle=False) as data:

                if data["fingerprint"].item() != fingerprint:
                    raise ValueError("Cache fingerprint mismatch")

                if data["ids"].tolist() != ids:
                    raise ValueError("Cache record mismatch")

                vectors = data["vectors"].astype(np.float32)
                validate(vectors)

            print("Persistent cache loaded successfully")

        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            print("Invalid cache detected. Rebuilding...")
            vectors = None

    if vectors is None:

        print("Creating persistent body embedding cache...")

        vectors = engine.model.encode(
            bodies,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        vectors = np.asarray(vectors, dtype=np.float32)
        validate(vectors)

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir,
                suffix=".npz",
                delete=False,
            ) as file:

                temporary_path = Path(file.name)

                np.savez(
                    file,
                    fingerprint=np.asarray(fingerprint),
                    ids=np.asarray(ids, dtype=str),
                    vectors=vectors,
                )

            os.replace(temporary_path, cache_file)

            print("Persistent cache saved successfully")

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    print(f"Cached records: {len(ids)}")
    print(f"Cache initialization: {perf_counter() - started:.2f}s")

    return dict(zip(ids, vectors))


class EvidenceReranker:

    def __init__(self):
        self.base = get_baseline_retriever()
        self.model = self.base.model
        self.config = self.base.config
        self.collection = self.base.collection
        self.records = self.base.records
        self.record_count = self.base.record_count
        self.lock = RLock()

        self.body_vectors = load_body_cache(self)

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

            result["retriever_version"] = "body_reranking_persistent_v3"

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
