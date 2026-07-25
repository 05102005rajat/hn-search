"""
Streamlit frontend for the Hacker News search engine.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os

import streamlit as st

from search import SearchEngine

INDEX_DIR = "index_output"
ANALYTICS_PATH = os.path.join(INDEX_DIR, "analytics.json")
REQUIRED_INDEX_FILES = (
    "inverted_index.pkl",
    "bigram_index.pkl",
    "documents.pkl",
    "postings.bin",
    "bigram_postings.bin",
)


def missing_index_files() -> list[str]:
    return [f for f in REQUIRED_INDEX_FILES if not os.path.exists(os.path.join(INDEX_DIR, f))]


@st.cache_resource(show_spinner="Loading inverted index from disk…")
def load_engine() -> SearchEngine:
    return SearchEngine()


@st.cache_data
def load_analytics() -> dict:
    if not os.path.exists(ANALYTICS_PATH):
        return {}
    with open(ANALYTICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render() -> None:
    st.set_page_config(page_title="HN Search", page_icon="🔎", layout="wide")
    st.title("Hacker News Search")
    st.caption(
        "Inverted index over a snapshot of Hacker News stories. "
        "TF-IDF ranking with field-weighted scoring (title × 3, body × 1), "
        "Porter stemming, bigram phrase support, and disk-backed var-byte postings."
    )

    missing = missing_index_files()
    if missing:
        st.error(
            "Search index not found in `index_output/`. Build it first:\n\n"
            "```\npython3 crawler.py -n 10000 -w 64\npython3 indexer.py --flush-every 500\n```"
        )
        st.stop()

    engine = load_engine()
    analytics = load_analytics()

    if analytics:
        cols = st.columns(4)
        cols[0].metric("Documents", f"{analytics.get('doc_count', 0):,}")
        cols[1].metric("Unique terms", f"{analytics.get('unique_tokens', 0):,}")
        cols[2].metric("Bigrams", f"{analytics.get('unique_bigrams', 0):,}")
        cols[3].metric("Index size", f"{analytics.get('index_size_kb', 0):,.0f} KB")

    with st.form("query_form"):
        col_q, col_k = st.columns([4, 1])
        with col_q:
            query = st.text_input(
                "Query",
                placeholder='try: rust compiler, "machine learning", openai…',
                label_visibility="collapsed",
            )
        with col_k:
            top_k = st.slider("Top K", min_value=1, max_value=50, value=10)
        submitted = st.form_submit_button("Search", use_container_width=True)

    if submitted and query.strip():
        result = engine.search(query.strip(), top_k=top_k)

        meta_cols = st.columns(4)
        meta_cols[0].metric("Latency", f"{result['elapsed_ms']:.2f} ms")
        meta_cols[1].metric("Mode", result.get("mode", "?"))
        meta_cols[2].metric("Candidates", f"{result.get('candidate_count', 0):,}")
        meta_cols[3].metric("Query terms", ", ".join(result.get("query_terms", [])) or "—")

        results = result["results"]
        if not results:
            st.info("No matches.")
            return

        for i, r in enumerate(results, 1):
            with st.container(border=True):
                title_line = f"**#{i}. {r['title'] or '(no title)'}**"
                st.markdown(title_line)
                meta = (
                    f"score `{r['score']:.4f}`  ·  matched `{r['matched_terms']}`  "
                    f"·  hn_score `{r['hn_score']}`  ·  hn_id `{r['hn_id']}`"
                )
                st.caption(meta)
                if r["url"]:
                    st.markdown(f"[{r['url']}]({r['url']})")
                if r["snippet"]:
                    st.markdown(f"> {r['snippet']}")


if __name__ == "__main__":
    render()
