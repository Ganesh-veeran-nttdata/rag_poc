import os
import sys
import time
from pathlib import Path
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "02_embedding_and_ingestion")
)

from rerank_word_sops_persistent import get_retriever

st.set_page_config(
    page_title="iConverSight - SOP Retrieval",
    page_icon="ðŸ“š",
    layout="wide"
)


@st.cache_resource
def load_engine():

    engine = get_retriever()

    records = engine.collection.get(
        include=["metadatas"]
    )

    metadata = records["metadatas"]

    documents = Counter(
        item["source"] for item in metadata
    )

    review_count = sum(
        bool(item.get("requires_validation", True))
        for item in metadata
    )

    return engine, documents, review_count


def display_evidence(items, review=False):

    for item in items:

        title = (
            f"#{item['rank']} | {item['source']} "
            f"| {item['section'] or 'General'}"
        )

        with st.expander(title, expanded=item["rank"] == 1):

            if review:
                st.warning("Manual validation required.")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Semantic score",
                f"{item['similarity']:.4f}"
            )

            c2.metric(
                "Keyword score",
                f"{item['keyword_score']:.4f}"
            )

            c3.metric(
                "Rerank score",
                f"{item['rerank_score']:.4f}"
            )

            st.text(f"Content type: {item['content_type']}")
            st.text(f"Chunk ID: {item['chunk_id']}")
            st.text(f"Document positions: {item['positions']}")

            if item.get("image_ids"):
                st.text(f"Image IDs: {item['image_ids']}")

            st.code(
                item["text"],
                language=None,
                wrap_lines=True
            )


st.title("iConverSight")

st.subheader("SOP Knowledge Retrieval")

st.caption(
    "Quality Audit | RAG Proof of Concept"
)

try:

    with st.spinner("Loading offline retrieval engine..."):

        engine, documents, review_count = load_engine()

except Exception as error:

    st.error(f"Unable to initialize retrieval: {error}")
    st.stop()


# Sidebar

with st.sidebar:

    st.header("Knowledge Base")

    st.success("Retrieval engine ready")

    st.write("**Indexed documents**")

    for name, count in sorted(documents.items()):
        st.text(f"{name}: {count} chunks")

    st.divider()

    st.write("**Configuration**")
    st.text(f"Model: {engine.config['model']}")
    st.text("Vector database: ChromaDB")
    st.text("Search: Hybrid")
    st.text("Embedding dimensions: 768")
    st.text("Execution: Local CPU")

    st.divider()

    st.info(
        "This is a retrieval testing application. "
        "Final quality audit decisions require "
        "further validation and LLM integration."
    )


# Overview

c1, c2, c3, c4 = st.columns(4)

c1.metric("Documents", len(documents))
c2.metric("Indexed chunks", engine.record_count)
c3.metric("Searchable chunks", len(engine.records))
c4.metric("Needs validation", review_count)

st.divider()


# Search

with st.form("search_form"):

    question = st.text_area(
        "Enter your SOP question",
        placeholder="What is the procedure for changing an agent?",
        height=100
    )

    top_k = st.slider(
        "Number of retrieval results",
        min_value=1,
        max_value=10,
        value=3
    )

    submitted = st.form_submit_button(
        "Search SOP Knowledge Base",
        type="primary"
    )


if submitted:

    st.session_state.pop("search_result", None)

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Searching SOP documents..."):

                start = time.perf_counter()

                result = engine.retrieve(
                    question,
                    top_k=top_k
                )

                elapsed = time.perf_counter() - start

                st.session_state["search_result"] = result
                st.session_state["elapsed"] = elapsed

        except Exception as error:

            st.error(f"Retrieval failed: {error}")


# Results

if "search_result" in st.session_state:

    result = st.session_state["search_result"]

    st.divider()
    st.header("Retrieval Results")

    st.text(result["question"])

    st.caption(
        f"Search completed in "
        f"{st.session_state['elapsed']:.2f} seconds"
    )

    if result["status"] == "CANDIDATES_FOUND":

        st.success("Candidate SOP passages found.")

    else:

        st.warning(result["message"])

    tab1, tab2 = st.tabs([
        f"Candidate evidence ({len(result['evidence'])})",
        f"Unverified evidence ({len(result['review_evidence'])})"
    ])

    with tab1:

        if result["evidence"]:

            display_evidence(result["evidence"])

        else:

            st.info("No candidate evidence available.")

    with tab2:

        if result["review_evidence"]:

            display_evidence(
                result["review_evidence"],
                review=True
            )

        else:

            st.info("No unverified candidates retrieved.")

    st.caption(
        "Retrieval scores indicate relevance. "
        "They are not accuracy percentages or final audit scores."
    )
