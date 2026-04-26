# Hacker News Search Engine

A small but real information-retrieval pipeline over a snapshot of Hacker News
stories: a concurrent crawler, a memory-bounded inverted-index builder with
field-weighted scoring and bigram phrase support, and a disk-backed TF-IDF
search engine with var-byte / delta-encoded postings, an LRU posting cache,
and a Streamlit frontend.

The whole project is intentionally compact (≈ 1k LOC) so the engineering
choices — encoding format, ranking function, candidate pruning, fallback
strategy — are easy to read end-to-end.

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

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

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

## Performance (sample run, 2026-04-25)

Crawler, single laptop, 64 worker threads:

| Metric | Value |
|---|---|
| Stories fetched | 1 100 |
| Crawl wall-time | 29.7 s (~37 stories/s) |
| `stories.json` size | 0.4 MB |

> The `top` and `new` feeds returned 500 each (their cap), `best` 200, and
> `ask` / `show` / `job` returned 34 / 139 / 31 today — the union is
> 1 100 unique IDs. The theoretical ceiling across all six feeds is ~2.1k,
> but `top`↔`new`↔`best` overlap heavily in practice.

Indexer, same machine, `--flush-every 500`:

| Metric | Value |
|---|---|
| Documents indexed | 1 089 (11 MD5 duplicates skipped) |
| Unique stemmed terms | 5 215 |
| Unique bigrams | 22 719 |
| Total tokens | 32 366 |
| Total postings | 22 542 |
| Partial flushes | 3 |
| Total index size on disk | 931 KB |
| End-to-end build time | 0.34 s |

Search, cold-start, 10 representative queries averaged:

| Metric | Value |
|---|---|
| Mean latency | **0.13 ms / query** |
| Worst observed | 0.31 ms (`rust compiler`, 2 candidates) |
| Mode mix | 7× AND, 3× OR fallback |
| LRU cache after run | 30 hits / 18 misses |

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
crawler.py         # HN multi-feed concurrent crawler
indexer.py         # tokenize → field-weighted inverted index + bigrams (with external merge)
search.py          # disk-backed TF-IDF search engine
app.py             # Streamlit frontend
requirements.txt
data/              # gitignored; populated by crawler.py
index_output/      # gitignored; populated by indexer.py
```
