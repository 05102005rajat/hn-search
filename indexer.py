"""
Build an inverted index over the cached Hacker News corpus.

Pipeline
--------
1.  Stream documents from data/stories.json.
2.  Fingerprint each document with MD5 over the normalised title+text and skip
    exact duplicates.
3.  Tokenise title and body separately, lowercase, Porter-stem.
4.  For each document accumulate per-term postings of the form
    (doc_id, tf, weight) where ``weight = 3 * title_count + body_count``.
    Bigrams over the stemmed token stream are accumulated in parallel.
5.  Every ``--flush-every`` docs the in-memory partial indexes are pickled to
    ``index_output/partial_{n}.pkl`` and the in-memory dictionaries are
    cleared. This keeps peak RSS bounded for arbitrarily large corpora.
6.  After ingest, partials are merged with a streaming k-way merge (the
    doc_id ordering across partials is monotonic, so the merge is just a
    concatenation per term).
7.  Final postings are var-byte / delta encoded and written as a packed
    ``postings.bin`` blob; ``inverted_index.pkl`` stores the
    ``term -> (offset, length, df)`` directory. Bigrams use the same layout
    in ``bigram_postings.bin`` / ``bigram_index.pkl``.
8.  ``documents.pkl`` holds the per-doc metadata used for result rendering and
    ``analytics.json`` captures corpus + index statistics.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import html
import json
import logging
import os
import pickle
import re
import time
from collections import defaultdict
from typing import Iterable, Iterator

from nltk.stem import PorterStemmer

DATA_PATH = os.path.join("data", "stories.json")
INDEX_DIR = "index_output"

INVERTED_INDEX_PATH = os.path.join(INDEX_DIR, "inverted_index.pkl")
BIGRAM_INDEX_PATH = os.path.join(INDEX_DIR, "bigram_index.pkl")
DOCUMENTS_PATH = os.path.join(INDEX_DIR, "documents.pkl")
ANALYTICS_PATH = os.path.join(INDEX_DIR, "analytics.json")
POSTINGS_BIN_PATH = os.path.join(INDEX_DIR, "postings.bin")
BIGRAM_BIN_PATH = os.path.join(INDEX_DIR, "bigram_postings.bin")

DEFAULT_FLUSH_EVERY = 10000

TITLE_WEIGHT = 3
BODY_WEIGHT = 1

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'+#]*")
HTML_RE = re.compile(r"<[^>]+>")

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("indexer")


# ---------------------------------------------------------------------------
# Variable-byte encoding (used here and in search.py to keep the format stable)
# ---------------------------------------------------------------------------

def vb_encode(value: int) -> bytes:
    """Encode a non-negative int. The high bit of the final byte is set."""
    if value < 0:
        raise ValueError("vb_encode requires non-negative integers")
    out = bytearray()
    while True:
        out.append(value & 0x7F)
        value >>= 7
        if value == 0:
            break
    out.reverse()
    out[-1] |= 0x80
    return bytes(out)


def vb_encode_list(values: Iterable[int]) -> bytes:
    parts = bytearray()
    for v in values:
        parts.extend(vb_encode(v))
    return bytes(parts)


def encode_postings(postings: list[tuple[int, int, int]]) -> bytes:
    """Encode a postings list as delta-coded var-byte triples (delta, tf, weight)."""
    buf = bytearray()
    prev = 0
    for doc_id, tf, weight in postings:
        buf.extend(vb_encode(doc_id - prev))
        buf.extend(vb_encode(tf))
        buf.extend(vb_encode(weight))
        prev = doc_id
    return bytes(buf)


def encode_doc_ids(doc_ids: Iterable[int]) -> bytes:
    """Delta + var-byte encode a sorted list of doc IDs (used for bigrams)."""
    buf = bytearray()
    prev = 0
    for d in doc_ids:
        buf.extend(vb_encode(d - prev))
        prev = d
    return bytes(buf)


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

_STEMMER = PorterStemmer()


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    text = HTML_RE.sub(" ", text)
    # HN's raw text carries HTML character entities (&#x2F; for '/', &#x27;
    # for apostrophe, &quot;, &amp;, ...) alongside literal tags. Decode them
    # after stripping tags so escaped punctuation doesn't survive as bogus
    # alnum tokens like "x2f" / "x27" / "quot" / "amp".
    text = html.unescape(text)
    text = text.lower()
    return TOKEN_RE.findall(text)


def stem_tokens(tokens: list[str]) -> list[str]:
    return [_STEMMER.stem(t) for t in tokens]


# ---------------------------------------------------------------------------
# Document iteration
# ---------------------------------------------------------------------------

def load_stories(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def doc_fingerprint(title: str, text: str) -> str:
    h = hashlib.md5()
    h.update(title.strip().lower().encode("utf-8", "ignore"))
    h.update(b"\x00")
    h.update(text.strip().lower().encode("utf-8", "ignore"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Partial-index machinery
# ---------------------------------------------------------------------------

class PartialBuilder:
    """In-memory accumulator that flushes to pickle every N docs."""

    def __init__(self, partial_dir: str, flush_every: int) -> None:
        self.partial_dir = partial_dir
        self.flush_every = flush_every
        self.partial_idx = 0
        self.docs_in_partial = 0
        self.unigram: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        self.bigram: dict[str, list[int]] = defaultdict(list)
        self.partial_paths: list[str] = []
        os.makedirs(partial_dir, exist_ok=True)

    def add_doc(self, doc_id: int, title_tokens: list[str], body_tokens: list[str]) -> None:
        title_counts: dict[str, int] = defaultdict(int)
        body_counts: dict[str, int] = defaultdict(int)
        for t in title_tokens:
            title_counts[t] += 1
        for t in body_tokens:
            body_counts[t] += 1

        terms = set(title_counts) | set(body_counts)
        for term in terms:
            tc = title_counts.get(term, 0)
            bc = body_counts.get(term, 0)
            tf = tc + bc
            weight = TITLE_WEIGHT * tc + BODY_WEIGHT * bc
            self.unigram[term].append((doc_id, tf, weight))

        # Bigrams over the concatenated stream so phrases that span title→body still match.
        stream = title_tokens + body_tokens
        seen_bigrams: set[str] = set()
        for a, b in zip(stream, stream[1:]):
            bg = a + " " + b
            if bg in seen_bigrams:
                continue
            seen_bigrams.add(bg)
            self.bigram[bg].append(doc_id)

        self.docs_in_partial += 1
        if self.docs_in_partial >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self.docs_in_partial == 0:
            return
        path = os.path.join(self.partial_dir, f"partial_{self.partial_idx:04d}.pkl")
        with open(path, "wb") as f:
            pickle.dump(
                {"unigram": dict(self.unigram), "bigram": dict(self.bigram)},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        size_kb = os.path.getsize(path) / 1024
        log.info("flushed %s (%d docs, %.1f KB)", path, self.docs_in_partial, size_kb)
        self.partial_paths.append(path)
        self.partial_idx += 1
        self.docs_in_partial = 0
        self.unigram.clear()
        self.bigram.clear()


# ---------------------------------------------------------------------------
# External merge
# ---------------------------------------------------------------------------

def merge_partials(partial_paths: list[str]) -> tuple[dict[str, list[tuple[int, int, int]]], dict[str, list[int]]]:
    """Concatenate per-term posting lists across partials.

    Doc IDs are assigned monotonically in the ingest loop, so per-term postings
    in later partials always have strictly higher IDs than earlier ones — a
    plain concatenation produces a globally sorted postings list per term.
    """
    merged_unigram: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    merged_bigram: dict[str, list[int]] = defaultdict(list)
    for path in partial_paths:
        with open(path, "rb") as f:
            partial = pickle.load(f)
        for term, postings in partial["unigram"].items():
            merged_unigram[term].extend(postings)
        for bg, doc_ids in partial["bigram"].items():
            merged_bigram[bg].extend(doc_ids)
    return merged_unigram, merged_bigram


# ---------------------------------------------------------------------------
# Final encoding
# ---------------------------------------------------------------------------

def write_unigram(merged: dict[str, list[tuple[int, int, int]]]) -> tuple[int, int]:
    """Write postings.bin + inverted_index.pkl. Returns (terms, total_postings)."""
    directory: dict[str, tuple[int, int, int]] = {}
    total_postings = 0
    with open(POSTINGS_BIN_PATH, "wb") as fh:
        offset = 0
        for term in sorted(merged.keys()):
            postings = sorted(merged[term], key=lambda p: p[0])
            df = len(postings)
            total_postings += df
            blob = encode_postings(postings)
            fh.write(blob)
            directory[term] = (offset, len(blob), df)
            offset += len(blob)
    with open(INVERTED_INDEX_PATH, "wb") as fh:
        pickle.dump(directory, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return len(directory), total_postings


def write_bigram(merged: dict[str, list[int]]) -> int:
    directory: dict[str, tuple[int, int, int]] = {}
    with open(BIGRAM_BIN_PATH, "wb") as fh:
        offset = 0
        for bg in sorted(merged.keys()):
            doc_ids = sorted(set(merged[bg]))
            blob = encode_doc_ids(doc_ids)
            fh.write(blob)
            directory[bg] = (offset, len(blob), len(doc_ids))
            offset += len(blob)
    with open(BIGRAM_INDEX_PATH, "wb") as fh:
        pickle.dump(directory, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return len(directory)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build_index(stories_path: str, flush_every: int) -> dict:
    os.makedirs(INDEX_DIR, exist_ok=True)

    # Wipe stale partials so re-runs do not double-count.
    for stale in glob.glob(os.path.join(INDEX_DIR, "partial_*.pkl")):
        os.remove(stale)

    log.info("loading %s", stories_path)
    stories = load_stories(stories_path)
    log.info("%d raw stories loaded", len(stories))

    builder = PartialBuilder(INDEX_DIR, flush_every)
    documents: dict[int, dict] = {}
    seen_fingerprints: set[str] = set()

    duplicates = 0
    empty = 0
    total_tokens = 0
    started = time.time()

    for story in stories:
        title = story.get("title") or ""
        text = story.get("text") or ""
        if not title and not text:
            empty += 1
            continue

        fp = doc_fingerprint(title, text)
        if fp in seen_fingerprints:
            duplicates += 1
            continue
        seen_fingerprints.add(fp)

        title_toks = stem_tokens(tokenize(title))
        body_toks = stem_tokens(tokenize(text))
        if not title_toks and not body_toks:
            empty += 1
            continue
        total_tokens += len(title_toks) + len(body_toks)

        doc_id = len(documents)
        documents[doc_id] = {
            "hn_id": story.get("id"),
            "title": title,
            "url": story.get("url") or f"https://news.ycombinator.com/item?id={story.get('id')}",
            "text_snippet": (text[:240] + "…") if len(text) > 240 else text,
            "score": story.get("score", 0),
            "by": story.get("by"),
            "type": story.get("type"),
            "time": story.get("time"),
        }
        builder.add_doc(doc_id, title_toks, body_toks)

    builder.flush()
    ingest_secs = time.time() - started
    log.info(
        "ingest done: %d unique docs, %d duplicates, %d empty, %.1fs",
        len(documents), duplicates, empty, ingest_secs,
    )

    log.info("merging %d partial(s)", len(builder.partial_paths))
    merged_unigram, merged_bigram = merge_partials(builder.partial_paths)

    log.info("encoding unigram postings")
    unique_terms, total_postings = write_unigram(merged_unigram)

    log.info("encoding bigram postings")
    unique_bigrams = write_bigram(merged_bigram)

    with open(DOCUMENTS_PATH, "wb") as fh:
        pickle.dump(documents, fh, protocol=pickle.HIGHEST_PROTOCOL)

    index_size_kb = sum(
        os.path.getsize(p) for p in (
            INVERTED_INDEX_PATH, BIGRAM_INDEX_PATH,
            POSTINGS_BIN_PATH, BIGRAM_BIN_PATH, DOCUMENTS_PATH,
        )
    ) / 1024

    analytics = {
        "doc_count": len(documents),
        "duplicates_skipped": duplicates,
        "empty_skipped": empty,
        "unique_tokens": unique_terms,
        "unique_bigrams": unique_bigrams,
        "total_tokens": total_tokens,
        "total_postings": total_postings,
        "index_size_kb": round(index_size_kb, 1),
        "partial_files": len(builder.partial_paths),
        "ingest_seconds": round(ingest_secs, 2),
        "total_seconds": round(time.time() - started, 2),
    }
    with open(ANALYTICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(analytics, fh, indent=2)
    log.info("analytics: %s", json.dumps(analytics))
    return analytics


def main() -> None:
    p = argparse.ArgumentParser(description="Build an inverted index over data/stories.json.")
    p.add_argument("-i", "--input", default=DATA_PATH, help="path to stories.json")
    p.add_argument(
        "--flush-every", type=int, default=DEFAULT_FLUSH_EVERY,
        help="flush partial index to disk every N docs",
    )
    args = p.parse_args()
    build_index(args.input, args.flush_every)


if __name__ == "__main__":
    main()
