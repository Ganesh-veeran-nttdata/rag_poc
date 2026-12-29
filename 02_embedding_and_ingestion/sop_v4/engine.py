"""Drop-in for get_retriever()/retrieve_sop(), plus retrieve(question, top_k=3)."""
from __future__ import annotations

import json
import math
import threading
from functools import lru_cache

import numpy as np

from .labels import choose, index_fields

import re
from .labels import Fact, clean

_VERSION_VALUE = r"\d+(?:\.\d+)+(?![\w]|\.\d)"
_VERSION_QUERY = re.compile(r"\bversion\s+(" + _VERSION_VALUE + ")", re.I)
_VERSION_ROW = re.compile(r"^Version:\s*(" + _VERSION_VALUE + r")\s*$", re.I | re.M)

def find_version_row(records, question):
    q = clean(question)
    requested = set(_VERSION_QUERY.findall(q))
    if not requested:
        return "delegate", None

    rows = []
    for cid, rec in records.items():
        meta = rec["metadata"]
        source = meta.get("source", "")
        if not isinstance(source, str) or not source:
            continue
        name = clean(re.sub(r"\.docx$", "", source, flags=re.I))
        if not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", q):
            continue
        if meta.get("content_type") != "table":
            continue
        matches = _VERSION_ROW.findall(rec["text"])
        if len(matches) == 1:
            rows.append((cid, rec, matches[0], source))

    if not rows:
        return "delegate", None
    if len(requested) != 1 or len(set(s for _, _, _, s in rows)) != 1:
        return "REVIEW", None
    if len(set(re.findall(_VERSION_VALUE, q))) != 1:
        return "REVIEW", None

    value = next(iter(requested))
    candidates = [(cid, r) for cid, r, v, _ in rows if v == value]
    if not candidates:
        return "REVIEW", None

    # A conflicting or uncertain matching row needs manual review.
    if any(r["metadata"].get("requires_validation") is not False
           for _, r in candidates):
        return "REVIEW", None
    def fields(r):
        return clean(r["text"][r["text"].lower().index("version:"):])
    if len({fields(r) for _, r in candidates}) != 1:
        return "REVIEW", None
    cid, rec = min(candidates, key=lambda x: x[0])
    return "exact_table_key", Fact(cid, rec["text"], value, True)


_VERSION = "sop_structured_retrieval"
_REVIEW = {
    "ambiguous_label": "Several labels match. Please specify the full field name.",
    "conflicting_definitions": "Different definitions were found. Please check the source documents.",
    "unverified_label": "Only unverified definitions were found. Please review the source.",
    "assignment_needs_review": "The definition does not establish one unconditional assignment.",
}


def _list(value):
    if value is None or value == "":
        return []
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, list):
        raise ValueError("Unexpected evidence metadata, expected a list")
    return result


def _cosine(left, right):
    a, b = (np.asarray(v, dtype=np.float32).reshape(-1) for v in (left, right))
    if not len(a) or a.shape != b.shape:
        raise ValueError("Mismatched embedding dimensions")
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not math.isfinite(scale) or scale == 0:
        raise ValueError("Invalid or empty embedding")
    return max(-1.0, min(1.0, float(a @ b) / scale))


class LabelRetriever:
    """Adds a narrow exact lookup in front of the original persistent engine."""

    def __init__(self, original):
        self.original = original
        self.records = getattr(original, "records", None)
        if self.records is None:
            self.records = getattr(getattr(original, "base", None), "records", None)
        if not hasattr(self.records, "items"):
            raise TypeError("Expected searchable records by chunk ID on retriever.records or retriever.base.records. Check the persistent retriever version.")
        self._index = index_fields(self.records)
        self._lock = threading.RLock()
        self._lexical = None

    def __getattr__(self, name):
        # Existing UI helpers may access other public baseline attributes.
        original = object.__getattribute__(self, "original")
        try:
            return getattr(original, name)
        except AttributeError:
            if name not in {"config", "model", "collection", "record_count", "embed_query"}:
                raise
            return getattr(original.base, name)

    def _keyword(self, question, cid):
        # A separate diagnostic TF-IDF index uses the same corpus and settings
        # as the POC. No query-time cutoffs apply to an exact definition.
        if self._lexical is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from .labels import body

            ids = list(self.records)
            texts = [
                str(self.records[k]["metadata"].get("section", "")) + " " +
                body(self.records[k]["text"]) for k in ids
            ]
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  sublinear_tf=True)
            try:
                matrix = vec.fit_transform(texts)
            except ValueError as exc:
                if "empty vocabulary" not in str(exc).lower():
                    raise
                return 0.0
            self._lexical = vec, matrix, {k: i for i, k in enumerate(ids)}
        vec, matrix, rows = self._lexical
        return float((matrix[rows[cid]] @ vec.transform([question]).T)[0, 0])

    def _item(self, question, fact, kind="paragraph", method="exact_label"):
        cid = fact.cid
        record = self.records[cid]
        meta = record["metadata"]
        if (meta.get("requires_validation") is not False or
                meta.get("content_type") != kind or
                fact.line not in record["text"]):
            raise ValueError("Indexed definition failed source validation")
        # Keep actual numeric parent diagnostics for existing Streamlit/FastAPI
        # consumers. Exact selection does not increase these scores.
        query = self.embed_query(question)
        found = self.collection.get(ids=[cid], include=["embeddings"])
        if list(found["ids"]) != [cid]:
            raise ValueError("Source index changed. Reload the retrieval service.")
        semantic = _cosine(query, found["embeddings"][0])
        body_score = _cosine(query, self.original.body_vectors[str(cid)])
        keyword = self._keyword(question, cid)
        hybrid = 0.75 * semantic + 0.25 * keyword
        adjustment = self.original.structure_adjustment(
            question, meta.get("section", ""), fact.line
        )
        score = 0.60 * hybrid + 0.40 * body_score + adjustment
        return {
            "rank": 1, "chunk_id": cid, "source": meta["source"],
            "section": meta.get("section") or "", "content_type": kind,
            "chunk_number": meta.get("chunk_number"), "text": fact.line,
            "requires_validation": False, "positions": _list(meta.get("positions")),
            "image_ids": _list(meta.get("image_ids")),
            "table_number": meta.get("table_number"), "row_number": meta.get("row_number"),
            "similarity": round(semantic, 4), "keyword_score": round(keyword, 4),
            "hybrid_score": round(hybrid, 4), "body_similarity": round(body_score, 4),
            "structure_adjustment": adjustment, "rerank_score": round(score, 4),
            "selection_method": method, "score_scope": "parent_chunk",
            "positions_scope": "parent_chunk",
        }

    def retrieve(self, question, top_k=3):
        if not isinstance(question, str):
            raise TypeError("Question must be text")
        question = question.strip()
        if not 1 <= len(question) <= 2000:
            raise ValueError("Question must contain 1 to 2000 characters")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k must be an integer from 1 to 20")
        table_decision, table_fact = find_version_row(self.records, question)
        if table_decision != "delegate":
            if table_decision == "REVIEW":
                return {
                    "question": question, "status": "REVIEW",
                    "message": "The requested SOP version has missing, conflicting or unverified table evidence.",
                    "retriever_version": _VERSION, "evidence": [],
                    "review_evidence": [], "selection_method": "version_review"
                }
            with self._lock:
                item = self._item(question, table_fact, "table", "exact_table_key")
            return {
                "question": question, "status": "CANDIDATES_FOUND",
                "message": "Exact SOP version row found.",
                "retriever_version": _VERSION, "evidence": [item],
                "review_evidence": [], "selection_method": "exact_table_key"
            }
        decision, fact = choose(self._index, question)
        if decision == "delegate":
            return self.original.retrieve(question, top_k=top_k)
        if decision != "exact_label":
            # Never forward conflicting or unverified text as validated evidence.
            review = []
            if decision == "unverified_label":
                old = self.original.retrieve(question, top_k=top_k)
                review = [x for x in old.get("review_evidence", [])
                          if x.get("requires_validation") is True][:top_k]
            return {
                "question": question, "status": "REVIEW", "message": _REVIEW[decision],
                "retriever_version": _VERSION, "evidence": [], "review_evidence": review,
                "selection_method": decision,
            }
        with self._lock:
            item = self._item(question, fact)
        return {
            "question": question, "status": "CANDIDATES_FOUND",
            "message": "Exact SOP definition found. Scores and positions refer to its parent chunk.",
            "evidence": [item], "review_evidence": [], "retriever_version": _VERSION,
            "selection_method": decision,
        }


@lru_cache(maxsize=1)
def get_retriever():
    from rerank_word_sops_persistent import get_retriever as load_original
    return LabelRetriever(load_original())


def retrieve(question, top_k=3):
    return get_retriever().retrieve(question, top_k=top_k)


retrieve_sop = retrieve
