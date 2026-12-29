import json
import logging
import os
import sys

from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[1]

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

sys.path.insert(
    0, str(ROOT / "02_embedding_and_ingestion")
)

from sop_v4 import get_retriever

logger = logging.getLogger("rag_api")


class RetrievalRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10, strict=True)


class Evidence(BaseModel):

    rank: int
    chunk_id: str
    source: str
    section: str
    content_type: str
    text: str

    similarity: float
    keyword_score: float
    hybrid_score: float
    body_similarity: float
    rerank_score: float

    requires_validation: bool

    positions: list[int] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)

    table_number: int | str | None = None
    row_number: int | str | None = None


class RetrievalResponse(BaseModel):

    request_id: str
    question: str
    status: Literal["CANDIDATES_FOUND", "REVIEW"]
    message: str
    retriever_version: str
    collection: str
    retrieval_time_ms: float

    evidence_count: int
    review_evidence_count: int

    evidence: list[Evidence]
    review_evidence: list[Evidence]


def parse_list(value):

    if value is None or value == "":
        return []

    if isinstance(value, str):
        value = json.loads(value)

    if not isinstance(value, list):
        raise ValueError("Invalid evidence metadata")

    return value


def prepare_evidence(items, requires_validation):

    prepared = []

    for item in items:

        record = dict(item)

        record["positions"] = parse_list(
            record.get("positions")
        )

        record["image_ids"] = parse_list(
            record.get("image_ids")
        )

        evidence = Evidence.model_validate(record)

        if evidence.requires_validation != requires_validation:
            raise ValueError("Evidence validation mismatch")

        prepared.append(evidence)

    return prepared


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Initializing iConverSight retrieval API...")

    engine = get_retriever()

    if engine.collection.count() != engine.record_count:
        raise RuntimeError("Index record count mismatch")

    app.state.engine = engine

    print("Retrieval API ready")

    yield

    app.state.engine = None


app = FastAPI(
    title="iConverSight SOP Retrieval API",
    description=(
        "Offline hybrid SOP retrieval with semantic reranking, "
        "source references and evidence validation."
    ),
    version="1.0.0",
    lifespan=lifespan,
    redoc_url=None,
)


@app.middleware("http")
async def disable_response_cache(request: Request, call_next):

    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"

    return response


@app.get("/health", tags=["System"])
def health(request: Request):

    engine = request.app.state.engine

    return {
        "status": "healthy",
        "service": "iConverSight SOP Retrieval",
        "ready": engine is not None,
    }


@app.get("/api/v1/index", tags=["Index"])
def index_details(request: Request):

    engine = request.app.state.engine

    sources = sorted({
        record["metadata"]["source"]
        for record in engine.records.values()
    })

    return {
        "collection": engine.collection.name,
        "embedding_model": engine.config["model"],
        "embedding_dimensions": engine.config["dimensions"],
        "indexed_chunks": engine.record_count,
        "searchable_chunks": len(engine.records),
        "searchable_documents": len(sources),
        "documents": sources,
        "retrieval_strategy": "hybrid_semantic_reranking",
        "llm_connected": False,
    }


@app.post(
    "/api/v1/retrieve",
    response_model=RetrievalResponse,
    tags=["Retrieval"],
)
def retrieve(payload: RetrievalRequest, request: Request):

    request_id = str(uuid4())
    started = perf_counter()

    try:

        engine = request.app.state.engine

        result = engine.retrieve(
            payload.question,
            top_k=payload.top_k,
        )

        evidence = prepare_evidence(
            result.get("evidence", []),
            requires_validation=False,
        )

        review_evidence = prepare_evidence(
            result.get("review_evidence", []),
            requires_validation=True,
        )

        return RetrievalResponse(
            request_id=request_id,
            question=payload.question,
            status=result["status"],
            message=result["message"],
            retriever_version=result["retriever_version"],
            collection=engine.collection.name,
            retrieval_time_ms=round(
                (perf_counter() - started) * 1000, 2
            ),
            evidence_count=len(evidence),
            review_evidence_count=len(review_evidence),
            evidence=evidence,
            review_evidence=review_evidence,
        )

    except Exception as exc:

        logger.error(
            "Retrieval failed. Request ID: %s. Error type: %s",
            request_id,
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail={
                "message": "SOP retrieval failed",
                "request_id": request_id,
            },
        ) from None

