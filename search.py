"""
Disk-backed TF-IDF search over the inverted index produced by indexer.py.

Highlights
----------
* The on-disk layout is a small directory pickle (``term -> (offset, length, df)``)
  plus a packed binary blob of var-byte / delta-encoded postings. We seek into
  the blob for each query term rather than holding the entire index in RAM.
* An LRU cache memoises decoded postings for hot terms; capacity is configurable
  but defaults to 10k entries, comfortably covering query repeats.
* Ranking is TF-IDF with ``idf = log(1 + N/df)`` over the field-weighted term
  frequency. A small coordination bonus rewards documents that match more
  query terms than just one.
* Boolean AND retrieval is tried first; if it returns nothing we fall back to
  OR over the full candidate set.
* Hard wall-clock timeout (default 2s) and a 1k-document candidate cap keep
  worst-case latency bounded.

The module exposes a single ``SearchEngine`` class plus a tiny CLI for ad-hoc
queries (``python search.py "machine learning"``).
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import pickle
import re
import time
from collections import OrderedDict, defaultdict
from typing import Iterable, Optional

from nltk.stem import PorterStemmer

INDEX_DIR = "index_output"
INVERTED_INDEX_PATH = os.path.join(INDEX_DIR, "inverted_index.pkl")
BIGRAM_INDEX_PATH = os.path.join(INDEX_DIR, "bigram_index.pkl")
DOCUMENTS_PATH = os.path.join(INDEX_DIR, "documents.pkl")
POSTINGS_BIN_PATH = os.path.join(INDEX_DIR, "postings.bin")
BIGRAM_BIN_PATH = os.path.join(INDEX_DIR, "bigram_postings.bin")

DEFAULT_CACHE_SIZE = 10000
DEFAULT_TIMEOUT = 2.0
DEFAULT_CANDIDATE_CAP = 1000
COORDINATION_BONUS = 0.15  # multiplicative-style bonus per extra matched term

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'+#]*")

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("search")


# ---------------------------------------------------------------------------
# Variable-byte decoding (the encoder lives in indexer.py)
# ---------------------------------------------------------------------------

def vb_decode(blob: bytes) -> list[int]:
    """Inverse of indexer.vb_encode_list. Last byte of each integer has its MSB set."""
    out: list[int] = []
    n = 0
    for byte in blob:
        if byte & 0x80:
            n = (n << 7) | (byte & 0x7F)
            out.append(n)
            n = 0
        else:
            n = (n << 7) | byte
    return out


def decode_postings(blob: bytes) -> list[tuple[int, int, int]]:
    """Decode triples (delta, tf, weight) and undo delta coding on doc IDs."""
    flat = vb_decode(blob)
    if len(flat) % 3 != 0:
        raise ValueError("malformed postings blob")
    out: list[tuple[int, int, int]] = []
    prev = 0
    for i in range(0, len(flat), 3):
        prev += flat[i]
        out.append((prev, flat[i + 1], flat[i + 2]))
    return out


def decode_doc_ids(blob: bytes) -> list[int]:
    flat = vb_decode(blob)
    out: list[int] = []
    prev = 0
    for d in flat:
        prev += d
        out.append(prev)
    return out


# ---------------------------------------------------------------------------
# Tiny LRU
# ---------------------------------------------------------------------------

class LRU:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._store: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return self._store[key]
        self.misses += 1
        return None

    def put(self, key, value) -> None:
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = value
            return
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)


# ---------------------------------------------------------------------------
# Tokenisation must mirror the indexer
# ---------------------------------------------------------------------------

_STEMMER = PorterStemmer()


def analyze(text: str) -> list[str]:
    return [_STEMMER.stem(t) for t in TOKEN_RE.findall(text.lower())]


def extract_phrases(query: str) -> list[list[str]]:
    """Return token-stem lists for any quoted substrings in the raw query."""
    phrases: list[list[str]] = []
    for raw in re.findall(r'"([^"]+)"', query):
        toks = analyze(raw)
        if len(toks) >= 2:
            phrases.append(toks)
    return phrases


# ---------------------------------------------------------------------------
# Search engine
# ---------------------------------------------------------------------------

class QueryTimeout(RuntimeError):
    pass


class SearchEngine:
    def __init__(
        self,
        index_dir: str = INDEX_DIR,
        cache_size: int = DEFAULT_CACHE_SIZE,
        timeout: float = DEFAULT_TIMEOUT,
        candidate_cap: int = DEFAULT_CANDIDATE_CAP,
    ) -> None:
        self.index_dir = index_dir
        self.timeout = timeout
        self.candidate_cap = candidate_cap

        with open(os.path.join(index_dir, "inverted_index.pkl"), "rb") as f:
            self.term_dir: dict[str, tuple[int, int, int]] = pickle.load(f)
        with open(os.path.join(index_dir, "bigram_index.pkl"), "rb") as f:
            self.bigram_dir: dict[str, tuple[int, int, int]] = pickle.load(f)
        with open(os.path.join(index_dir, "documents.pkl"), "rb") as f:
            self.documents: dict[int, dict] = pickle.load(f)

        self._postings_fh = open(os.path.join(index_dir, "postings.bin"), "rb")
        self._bigram_fh = open(os.path.join(index_dir, "bigram_postings.bin"), "rb")
        self._cache = LRU(cache_size)
        self._bigram_cache = LRU(cache_size)
        self.N = len(self.documents)

    def close(self) -> None:
        self._postings_fh.close()
        self._bigram_fh.close()

    # --- low-level postings access -----------------------------------------

    def _read_postings(self, term: str) -> list[tuple[int, int, int]]:
        cached = self._cache.get(term)
        if cached is not None:
            return cached
        entry = self.term_dir.get(term)
        if entry is None:
            self._cache.put(term, [])
            return []
        offset, length, _df = entry
        self._postings_fh.seek(offset)
        blob = self._postings_fh.read(length)
        postings = decode_postings(blob)
        self._cache.put(term, postings)
        return postings

    def _read_bigram(self, bigram: str) -> list[int]:
        cached = self._bigram_cache.get(bigram)
        if cached is not None:
            return cached
        entry = self.bigram_dir.get(bigram)
        if entry is None:
            self._bigram_cache.put(bigram, [])
            return []
        offset, length, _df = entry
        self._bigram_fh.seek(offset)
        blob = self._bigram_fh.read(length)
        ids = decode_doc_ids(blob)
        self._bigram_cache.put(bigram, ids)
        return ids

    # --- candidate set ------------------------------------------------------

    def _and_intersect(self, terms: list[str]) -> set[int]:
        """Doc IDs that contain every term."""
        if not terms:
            return set()
        # Probe shortest postings first so the intersection shrinks fastest.
        ordered = sorted(terms, key=lambda t: self.term_dir.get(t, (0, 0, 10**12))[2])
        first = self._read_postings(ordered[0])
        candidates = {p[0] for p in first}
        for term in ordered[1:]:
            if not candidates:
                break
            postings = self._read_postings(term)
            candidates &= {p[0] for p in postings}
        return candidates

    def _or_union(self, terms: list[str], deadline: float) -> set[int]:
        candidates: set[int] = set()
        for term in terms:
            if time.time() > deadline:
                raise QueryTimeout("OR expansion exceeded timeout")
            for doc_id, _tf, _w in self._read_postings(term):
                candidates.add(doc_id)
                if len(candidates) >= self.candidate_cap:
                    return candidates
        return candidates

    # --- ranking ------------------------------------------------------------

    def _score(self, terms: list[str], candidates: Iterable[int]) -> list[tuple[int, float, int]]:
        """Compute TF-IDF score per candidate. Returns (doc_id, score, matched_terms)."""
        candidate_set = set(candidates)
        if not candidate_set:
            return []

        # Aggregate per-doc tf, weight, and number of matching terms.
        agg: dict[int, list[float]] = defaultdict(lambda: [0.0, 0])  # [score, matched_terms]

        for term in terms:
            entry = self.term_dir.get(term)
            if entry is None:
                continue
            df = entry[2]
            idf = math.log(1.0 + self.N / df) if df else 0.0
            for doc_id, tf, weight in self._read_postings(term):
                if doc_id not in candidate_set:
                    continue
                # Weighted tf = title*3 + body; gives titles a heavier hand.
                contribution = (tf + weight) * 0.5 * idf  # average raw tf and weighted tf
                slot = agg[doc_id]
                slot[0] += contribution
                slot[1] += 1

        scored: list[tuple[int, float, int]] = []
        for doc_id, (score, matched) in agg.items():
            if matched > 1:
                score *= (1.0 + COORDINATION_BONUS * (matched - 1))
            scored.append((doc_id, score, matched))
        return scored

    # --- public entry point ------------------------------------------------

    def search(self, query: str, top_k: int = 10) -> dict:
        started = time.time()
        deadline = started + self.timeout

        # Dedupe while preserving order: repeated words in the query must not
        # inflate matched_terms / the coordination bonus in _score().
        terms = list(dict.fromkeys(analyze(query)))
        if not terms:
            return {"results": [], "elapsed_ms": 0.0, "matched_terms": 0, "mode": "empty"}

        # Phrase boost: any quoted phrases must hit each constituent bigram.
        phrases = extract_phrases(query)
        phrase_doc_sets: list[set[int]] = []
        for phrase in phrases:
            phrase_set: Optional[set[int]] = None
            for a, b in zip(phrase, phrase[1:]):
                ids = set(self._read_bigram(a + " " + b))
                if phrase_set is None:
                    phrase_set = ids
                else:
                    phrase_set &= ids
                if not phrase_set:
                    break
            if phrase_set is not None:
                phrase_doc_sets.append(phrase_set)

        try:
            mode = "and"
            candidates = self._and_intersect(terms)
            if not candidates:
                mode = "or"
                candidates = self._or_union(terms, deadline)
        except QueryTimeout:
            return {
                "results": [],
                "elapsed_ms": (time.time() - started) * 1000,
                "matched_terms": 0,
                "mode": "timeout",
                "query_terms": terms,
            }

        # Phrase filter narrows candidates if any phrases were supplied.
        for ps in phrase_doc_sets:
            candidates &= ps

        # Cap before scoring to keep tail latency bounded on torture queries.
        if len(candidates) > self.candidate_cap:
            candidates = set(list(candidates)[: self.candidate_cap])

        scored = self._score(terms, candidates)
        scored.sort(key=lambda r: r[1], reverse=True)
        top = scored[:top_k]

        if time.time() > deadline:
            mode = mode + "+timeout"

        results = []
        for doc_id, score, matched in top:
            doc = self.documents.get(doc_id, {})
            results.append({
                "doc_id": doc_id,
                "score": round(score, 4),
                "matched_terms": matched,
                "title": doc.get("title", ""),
                "url": doc.get("url", ""),
                "snippet": doc.get("text_snippet", ""),
                "hn_id": doc.get("hn_id"),
                "hn_score": doc.get("score", 0),
            })

        return {
            "results": results,
            "elapsed_ms": round((time.time() - started) * 1000, 2),
            "matched_terms": len(terms),
            "candidate_count": len(candidates),
            "mode": mode,
            "query_terms": terms,
            "cache_hits": self._cache.hits,
            "cache_misses": self._cache.misses,
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Run a query against the inverted index.")
    p.add_argument("query", nargs="+", help="query string")
    p.add_argument("-k", "--top-k", type=int, default=10)
    args = p.parse_args()

    engine = SearchEngine()
    try:
        result = engine.search(" ".join(args.query), top_k=args.top_k)
    finally:
        engine.close()

    print(f"mode={result['mode']}  candidates={result.get('candidate_count', 0)}  "
          f"elapsed={result['elapsed_ms']}ms  terms={result.get('query_terms')}")
    for i, r in enumerate(result["results"], 1):
        print(f"\n#{i}  score={r['score']}  matched={r['matched_terms']}  hn_id={r['hn_id']}")
        print(f"    {r['title']}")
        if r["url"]:
            print(f"    {r['url']}")


if __name__ == "__main__":
    main()
