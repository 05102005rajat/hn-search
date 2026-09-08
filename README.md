# Hacker News Search Engine

A small but real information-retrieval pipeline over a snapshot of Hacker News
stories, built from scratch (no Lucene/Elasticsearch/Whoosh): a concurrent
multi-feed crawler, a memory-bounded inverted-index builder with
field-weighted TF-IDF scoring and a bigram phrase index, and a disk-backed
search engine with var-byte / delta-encoded postings, an LRU posting cache,
and a Streamlit frontend.

The whole project is intentionally compact (≈ 1k LOC) so the engineering
choices — encoding format, ranking function, candidate pruning, fallback
strategy — are easy to read end-to-end.

## Key results

- **Fixed 4 correctness bugs during a code-quality pass** (see [`git log`](https://github.com/05102005rajat/hn-search/commits/main)
  for full diffs):
  - A **tokenizer regex bug** that kept `-` as a token-continuation character,
    so hyphenated compounds (`open-source`, `open-weight`) indexed as a single
    unsplittable token instead of two words — unmatchable by anyone typing
    the un-hyphenated query. Affected **9.4% of all indexed terms**.
  - A **scoring bug** where repeated query terms weren't deduped before
    intersection, wrongly re-triggering the multi-term coordination bonus and
    inflating relevance for repeated-term queries by roughly **4x**.
  - A **multi-feed crawler bug**: an early-exit `break` short-circuited the
    feed loop as soon as one feed satisfied the requested count, silently
    skipping **5 of the 6 HN feeds** (new/best/ask/show/job) instead of
    unioning all six as documented.
  - An **HTML-entity leak**: raw HN text has entities (`&#x27;`, `&quot;`,
    `&amp;`) alongside literal tags; only the tags were stripped, so escaped
    punctuation survived as bogus tokens (`x27`, `quot`, `amp`) polluting
    TF-IDF and bigram stats.
- Rebuilding the corpus after the fixes (2026-07-25, all 6 feeds, `-n 10000 -w 64`):
  **1,069 unique stories** crawled in **36.8 s** (~29 stories/s) →
  **1,058 documents indexed** (11 MD5 duplicates skipped) into
  **5,441 unique stemmed terms** and **28,561 unique bigrams** in **0.78 s**
  end-to-end build time.
- Post-fix, zero indexed terms contain a literal hyphen (down from the
  pre-fix index, where hyphenated compounds were unmatchable) and querying
  `open source` now correctly resolves to two AND-able terms (`open`, `sourc`)
  against docs like *"Show HN: GeoChess – open-source geography strategy game"*.
- Search stays sub-millisecond even from a cold process start: ~0.07–0.15 ms
  mean latency across a 10-query benchmark mix, worst case under 0.5 ms
  (see [Performance](#performance-sample-run-2026-07-25) for the full breakdown).

## Architecture

```
            +-----------+        +-----------+        +----------+        +----------+
   HN  -->  | crawler.py| -----> | indexer.py| -----> | search.py| <----> |  app.py  |
 Firebase   +-----------+   1)   +-----------+   2)   +----------+   3)   +----------+
              JSON dump          partial pickles      var-byte/delta        Streamlit UI
                                 + external merge     postings on disk      query + top-K
                                                      + LRU cache
```

1. `crawler.py` pulls IDs from the top / new / best / ask / show / job HN feeds,
   dedupes, and concurrently fetches each item via the public Firebase API.
   Result is cached as `data/stories.json`.
2. `indexer.py` tokenises, Porter-stems, and builds a field-weighted inverted
   index plus a parallel bigram index. Partials are flushed to disk every N
   docs and externally merged at the end. Final postings are var-byte / delta
   encoded into a packed `postings.bin`.
3. `search.py` lazily decodes postings from the on-disk blob, intersects with
   AND (falling back to OR), scores TF-IDF with a coordination bonus, and
   serves results to `app.py`.

## Key techniques

| Technique | Where | One-liner |
|---|---|---|
| **Concurrent fetch with retry/backoff** | `crawler.py` | `ThreadPoolExecutor` + exponential-backoff `requests` for resilience. |
| **Multi-feed coverage** | `crawler.py` | HN's per-feed cap is small; the union of 6 feeds is materially richer. |
| **Porter stemming** | `indexer.py`, `search.py` | NLTK `PorterStemmer`; the same analyzer runs at index and query time. |
| **Field-weighted TF** | `indexer.py` | Each posting stores `(doc_id, tf, weight)` with `weight = 3·title_tf + body_tf`. |
| **Bigram phrase index** | `indexer.py`, `search.py` | Quoted phrases must intersect every adjacent-bigram posting list. |
| **MD5 dedup** | `indexer.py` | Fingerprint normalised `title\0body` and skip exact duplicates. |
| **Memory-bounded indexing** | `indexer.py` | Flush partial pickles every `--flush-every` docs; merge at the end. |
| **External merge** | `indexer.py` | Doc IDs are monotonic across partials, so per-term merge is concatenation. |
| **Variable-byte encoding** | `indexer.py`, `search.py` | Each integer ends in a byte with the high bit set; near-optimal for skewed posting gaps. |
| **Delta-coded doc IDs** | both | Store `Δ` between consecutive IDs, so most fit in 1 byte after var-byte. |
| **LRU posting cache** | `search.py` | `OrderedDict`-backed cache (capacity 10k) for hot terms. |
| **TF-IDF ranking** | `search.py` | `idf = log(1 + N/df)`, `score += avg(tf, weight)·idf`, plus a coordination bonus. |
| **AND-then-OR retrieval** | `search.py` | Strict AND first; fall back to OR if intersection is empty. |
| **Bounded latency** | `search.py` | 2 s wall-clock deadline + 1 000-doc candidate cap. |
| **Stopword filtering** | `analyzer.py` | ~40 common function words dropped before indexing/querying so an all-stopword query can't return arbitrary matches. |
| **Shared analyzer** | `analyzer.py` | One tokenize/stem/stopword pipeline imported by both `indexer.py` and `search.py`, so index-time and query-time analysis can't drift apart. |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# 1) crawl ~1k–2k HN stories (multi-feed dedup; HN feeds cap individually)
python3 crawler.py -n 10000 -w 64

# 2) build the index
python3 indexer.py --flush-every 500

# 3) try a few queries from the CLI
python3 search.py "machine learning" -k 10
python3 search.py '"rust compiler"' -k 10

# 4) launch the Streamlit UI
streamlit run app.py
```

## Testing

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -v
```

23 tests cover the tokenizer/stemmer/stopword pipeline (`analyzer.py`), the
indexer (HTML/entity handling, MD5 dedup, var-byte roundtrips, an end-to-end
build over a fixture corpus), the search engine (AND/OR retrieval, phrase
matching, the duplicate-query-term coordination-bonus fix), and the crawler's
multi-feed union (with HTTP mocked out). Several of the 4 bugs listed above
now have a regression test that fails on the pre-fix code and passes on the
current code — see `tests/test_search.py` and `tests/test_crawler.py`.

## Performance (sample run, 2026-07-25)

Rebuilt from scratch after the correctness fixes above, on the current code.

Crawler, single laptop, 64 worker threads:

| Metric | Value |
|---|---|
| Stories fetched | 1 069 |
| Crawl wall-time | 36.8 s (~29 stories/s) |
| `stories.json` size | 0.47 MB |

> All six feeds are now always queried (the early-exit bug is fixed): `top`
> and `new` returned 500 each (their cap), `best` 200, `ask` 49, `show` 193,
> `job` 31 — deduped union is 1 069 unique IDs (`-n 10000` is well above the
> reachable ceiling, so the full corpus is returned).

Indexer, same machine, `--flush-every 500`:

| Metric | Value |
|---|---|
| Documents indexed | 1 058 (11 MD5 duplicates skipped) |
| Unique stemmed terms | 5 441 |
| Unique bigrams | 28 561 |
| Total tokens | 40 247 |
| Total postings | 26 149 |
| Partial flushes | 3 |
| Total index size on disk | 1 076 KB |
| End-to-end build time | 0.78 s |

Search, cold-start `SearchEngine`, 10 representative queries (`machine
learning`, `rust compiler`, `open source`, `"open source"`, `ai`, `github`,
`python`, `startup`, `security`, `database`):

| Metric | Value |
|---|---|
| Mean latency | **~0.07–0.15 ms / query** (varies run to run; microbenchmark) |
| Worst observed | ~0.3–0.5 ms (`rust compiler`, 32 candidates, OR fallback) |
| Mode mix | 9× AND, 1× OR fallback |
| LRU cache after run | 18 hits / 12 misses |

(Numbers are obviously dominated by the small corpus — the point is that the
encoding and lookup paths are fast enough that they will not be the
bottleneck when scaled.)

## Tech stack

- **Python 3.12**
- **NLTK** — Porter stemming
- **requests** — HN Firebase API client
- **Streamlit** — query frontend

## Project layout

```
crawler.py            # HN multi-feed concurrent crawler
analyzer.py           # shared tokenize/stem/stopword pipeline (indexer + search)
indexer.py            # tokenize → field-weighted inverted index + bigrams (with external merge)
search.py             # disk-backed TF-IDF search engine
app.py                # Streamlit frontend
tests/                # pytest suite (see Testing below)
requirements.txt
requirements-dev.txt  # adds pytest
data/                 # gitignored; populated by crawler.py
index_output/         # gitignored; populated by indexer.py
```
