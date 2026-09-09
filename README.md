# Hacker News Search Engine

A from-scratch information retrieval engine for Hacker News, built without
Lucene, Elasticsearch or Whoosh. A concurrent multi-feed crawler, a
memory-bounded inverted-index builder with field-weighted TF-IDF and a bigram
phrase index, and a disk-backed search engine with var-byte / delta-encoded
postings behind an LRU cache, fronted by Streamlit.

Roughly 1,000 lines on purpose, so every engineering choice (encoding format,
ranking function, candidate pruning, fallback strategy) is readable end to end.

| | |
|---|---|
| **Index build** | 0.78 s end to end, 1,058 docs |
| **Query latency** | 0.07 to 0.15 ms mean, cold start |
| **Corpus** | 1,069 stories crawled in 36.8 s |
| **Index size** | 1,076 KB on disk |
| **Correctness** | 4 bugs found and fixed, 23 tests |

## Why I built it

I wanted the search engine from my UCI CS 121 coursework to exist as something
I could actually show people, and that version is not shareable. So this is the
public twin: same problem, rebuilt independently over a corpus I crawl myself.

The constraint that makes it worth reading is the ban on search libraries. If
you cannot call Lucene, you have to decide how postings are encoded, how the
index gets built without holding it all in memory, how phrase queries work, and
what happens when a strict AND returns nothing. Those decisions are the project.

## Architecture

```
            +-----------+        +-----------+        +----------+        +----------+
   HN  -->  | crawler.py| -----> | indexer.py| -----> | search.py| <----> |  app.py  |
 Firebase   +-----------+   1)   +-----------+   2)   +----------+   3)   +----------+
              JSON dump          partial pickles      var-byte/delta        Streamlit UI
                                 + external merge     postings on disk      query + top-K
                                                      + LRU cache
```

1. `crawler.py` pulls IDs from the top / new / best / ask / show / job feeds,
   dedupes, and concurrently fetches each item through the public Firebase API.
   Cached as `data/stories.json`.
2. `indexer.py` tokenises, Porter-stems, and builds a field-weighted inverted
   index plus a parallel bigram index. Partials flush to disk every N docs and
   are externally merged at the end. Final postings are var-byte / delta encoded
   into a packed `postings.bin`.
3. `search.py` lazily decodes postings from the on-disk blob, intersects with
   AND (falling back to OR), scores TF-IDF with a coordination bonus, and serves
   `app.py`.

## The interesting engineering problems

**Keeping the index off the heap.** A naive builder holds the whole inverted
index in memory. This one flushes partial pickles every `--flush-every` docs and
merges externally at the end. Because doc IDs are monotonic across partials, the
per-term merge is plain concatenation rather than a sort, which is the property
that makes the merge cheap.

**Making postings small.** Doc IDs are delta-coded so consecutive IDs become
small gaps, then var-byte encoded so most of those gaps fit in a single byte.
Skewed posting gaps are exactly the distribution var-byte is good at. Result is
26,149 postings in 1,076 KB.

**Stopping index-time and query-time analysis from drifting apart.** This is the
bug class that silently breaks a search engine: you change the tokenizer on one
side and queries stop matching documents that contain the term. `analyzer.py`
exists so both `indexer.py` and `search.py` import one tokenize / stem /
stopword pipeline. It cannot drift because there is only one copy.

**Bounding worst-case latency.** A 2-second wall-clock deadline and a 1,000-doc
candidate cap, so a pathological query degrades instead of hanging.

## What broke and what I fixed

Four correctness bugs found in a code-quality pass. Full diffs in
[`git log`](https://github.com/05102005rajat/hn-search/commits/main).

**Tokenizer kept `-` as a token-continuation character.** Hyphenated compounds
like `open-source` indexed as one unsplittable token, so they were unmatchable
by anyone typing the unhyphenated query. It affected **9.4% of all indexed
terms**. Post-fix, zero indexed terms contain a literal hyphen, and `open
source` correctly resolves to two AND-able stems (`open`, `sourc`) against docs
like *"Show HN: GeoChess, open-source geography strategy game"*.

**Crawler silently crawled 1 of 6 feeds.** An early-exit `break` short-circuited
the feed loop as soon as one feed satisfied the requested count, skipping the
other five while still reporting success. Silent partial success is the worst
shape of bug, because nothing looks wrong. All six feeds are now always queried:
`top` and `new` return 500 each at their cap, `best` 200, `ask` 49, `show` 193,
`job` 31, deduping to 1,069 unique IDs.

**Repeated query terms inflated relevance about 4x.** Terms were not deduped
before intersection, so a repeated term re-triggered the multi-term coordination
bonus.

**HTML entities leaked into the index.** Raw HN text carries `&#x27;`, `&quot;`
and `&amp;` alongside literal tags. Only the tags were stripped, so escaped
punctuation survived as tokens like `x27`, `quot` and `amp`, polluting both
TF-IDF and bigram statistics.

## Results

Rebuilt from scratch on the fixed code, 2026-07-25, single laptop.

**Crawler**, 64 worker threads:

| Metric | Value |
|---|---|
| Stories fetched | 1,069 |
| Wall time | 36.8 s (~29 stories/s) |
| `stories.json` | 0.47 MB |

**Indexer**, `--flush-every 500`:

| Metric | Value |
|---|---|
| Documents indexed | 1,058 (11 MD5 duplicates skipped) |
| Unique stemmed terms | 5,441 |
| Unique bigrams | 28,561 |
| Total tokens | 40,247 |
| Total postings | 26,149 |
| Partial flushes | 3 |
| Index size on disk | 1,076 KB |
| End-to-end build | **0.78 s** |

**Search**, cold-start engine, 10 representative queries (`machine learning`,
`rust compiler`, `open source`, `"open source"`, `ai`, `github`, `python`,
`startup`, `security`, `database`):

| Metric | Value |
|---|---|
| Mean latency | **0.07 to 0.15 ms / query** |
| Worst observed | 0.3 to 0.5 ms (`rust compiler`, 32 candidates, OR fallback) |
| Mode mix | 9x AND, 1x OR fallback |
| LRU cache after run | 18 hits / 12 misses |

These numbers are dominated by a small corpus. The claim is not that this is
fast at scale, it is that the encoding and lookup paths will not be the
bottleneck when the corpus grows.

## Techniques

| Technique | Where | One-liner |
|---|---|---|
| Concurrent fetch with retry/backoff | `crawler.py` | `ThreadPoolExecutor` plus exponential-backoff `requests`. |
| Multi-feed coverage | `crawler.py` | HN's per-feed cap is small; the union of 6 feeds is materially richer. |
| Porter stemming | `analyzer.py` | NLTK `PorterStemmer`, same analyzer at index and query time. |
| Field-weighted TF | `indexer.py` | Postings store `(doc_id, tf, weight)` with `weight = 3*title_tf + body_tf`. |
| Bigram phrase index | `indexer.py`, `search.py` | Quoted phrases must intersect every adjacent-bigram posting list. |
| MD5 dedup | `indexer.py` | Fingerprint normalised `title\0body`, skip exact duplicates. |
| Memory-bounded indexing | `indexer.py` | Flush partial pickles, merge at the end. |
| External merge | `indexer.py` | Monotonic doc IDs across partials make per-term merge a concatenation. |
| Variable-byte encoding | `indexer.py`, `search.py` | Near-optimal for skewed posting gaps. |
| Delta-coded doc IDs | both | Most gaps fit in 1 byte after var-byte. |
| LRU posting cache | `search.py` | `OrderedDict`-backed, capacity 10k, for hot terms. |
| TF-IDF ranking | `search.py` | `idf = log(1 + N/df)`, `score += avg(tf, weight)*idf`, plus coordination bonus. |
| AND-then-OR retrieval | `search.py` | Strict AND first, fall back to OR when the intersection is empty. |
| Bounded latency | `search.py` | 2 s deadline plus a 1,000-doc candidate cap. |
| Stopword filtering | `analyzer.py` | ~40 function words dropped, so an all-stopword query cannot return arbitrary matches. |

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

python3 crawler.py -n 10000 -w 64        # 1) crawl (multi-feed dedup)
python3 indexer.py --flush-every 500     # 2) build the index

python3 search.py "machine learning" -k 10   # 3) query from the CLI
python3 search.py '"rust compiler"' -k 10    #    quoted = phrase query

streamlit run app.py                     # 4) UI
```

## Testing

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -v
```

23 tests cover the analyzer pipeline, the indexer (HTML and entity handling, MD5
dedup, var-byte roundtrips, an end-to-end build over a fixture corpus), the
search engine (AND/OR retrieval, phrase matching, the duplicate-query-term
coordination-bonus fix), and the crawler's multi-feed union with HTTP mocked.
Several of the four bugs above have a regression test that fails on the pre-fix
code and passes on the current code.

## Layout

```
crawler.py            # HN multi-feed concurrent crawler
analyzer.py           # shared tokenize/stem/stopword pipeline (indexer + search)
indexer.py            # field-weighted inverted index + bigrams, external merge
search.py             # disk-backed TF-IDF search engine
app.py                # Streamlit frontend
tests/                # pytest suite
data/                 # gitignored, populated by crawler.py
index_output/         # gitignored, populated by indexer.py
```

Python 3.12, NLTK for stemming, requests for the Firebase client, Streamlit for
the frontend.
