"""
Hacker News story crawler.

Pulls the current top stories list from the HN Firebase API and concurrently
fetches each item's metadata. Caches the result as a single JSON file under
data/stories.json so the indexer can consume it offline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests

FEED_URLS = {
    "top": "https://hacker-news.firebaseio.com/v0/topstories.json",
    "new": "https://hacker-news.firebaseio.com/v0/newstories.json",
    "best": "https://hacker-news.firebaseio.com/v0/beststories.json",
    "ask": "https://hacker-news.firebaseio.com/v0/askstories.json",
    "show": "https://hacker-news.firebaseio.com/v0/showstories.json",
    "job": "https://hacker-news.firebaseio.com/v0/jobstories.json",
}
ITEM_URL = "https://hacker-news.firebaseio.com/v0/item/{id}.json"

DATA_DIR = "data"
OUTPUT_PATH = os.path.join(DATA_DIR, "stories.json")

DEFAULT_N = 10000
DEFAULT_WORKERS = 32
DEFAULT_RETRIES = 3
DEFAULT_TIMEOUT = 10.0

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("crawler")


def fetch_json(url: str, retries: int = DEFAULT_RETRIES, timeout: float = DEFAULT_TIMEOUT) -> Optional[dict]:
    """GET a URL with exponential-backoff retries. Returns parsed JSON or None."""
    backoff = 0.5
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            log.warning("non-200 %s for %s (attempt %d)", r.status_code, url, attempt)
        except requests.RequestException as e:
            log.warning("error fetching %s: %s (attempt %d)", url, e, attempt)
        time.sleep(backoff)
        backoff *= 2
    return None


def fetch_story_ids(limit: int) -> list[int]:
    """Pull IDs from every HN feed, dedupe, and cap at `limit`.

    HN's individual feeds are capped (top/new/best at 500, ask/show/job at 200),
    so combining them yields a richer corpus than any single feed.
    """
    seen: set[int] = set()
    ordered: list[int] = []
    for name, url in FEED_URLS.items():
        payload = fetch_json(url)
        if not payload:
            log.warning("feed %s returned no data", name)
            continue
        added = 0
        for sid in payload:
            if sid not in seen:
                seen.add(sid)
                ordered.append(sid)
                added += 1
        log.info("feed %-5s: %d ids (+%d new, %d total unique)", name, len(payload), added, len(ordered))
        if len(ordered) >= limit:
            break
    return ordered[:limit]


def fetch_item(item_id: int) -> Optional[dict]:
    """Fetch a single HN item by ID."""
    return fetch_json(ITEM_URL.format(id=item_id))


def crawl(n: int, workers: int, output_path: str) -> int:
    """Fetch n top stories concurrently and write them to output_path. Returns count."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    ids = fetch_story_ids(n)

    stories: list[dict] = []
    completed = 0
    started = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_item, sid): sid for sid in ids}
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                item = fut.result()
            except Exception as e:
                log.warning("worker raised on %s: %s", sid, e)
                item = None
            completed += 1
            if item is None:
                continue
            # Keep a stable, minimal projection so downstream code is well-typed.
            stories.append({
                "id": item.get("id"),
                "type": item.get("type"),
                "by": item.get("by"),
                "time": item.get("time"),
                "title": item.get("title") or "",
                "text": item.get("text") or "",
                "url": item.get("url") or "",
                "score": item.get("score", 0),
                "descendants": item.get("descendants", 0),
            })
            if completed % 500 == 0:
                rate = completed / max(time.time() - started, 1e-6)
                log.info("fetched %d/%d (%.0f items/s)", completed, len(ids), rate)

    elapsed = time.time() - started
    log.info("crawl complete: %d/%d items in %.1fs", len(stories), len(ids), elapsed)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stories, f, ensure_ascii=False)
    log.info("wrote %s (%.1f MB)", output_path, os.path.getsize(output_path) / 1e6)
    return len(stories)


def main() -> None:
    p = argparse.ArgumentParser(description="Crawl Hacker News top stories.")
    p.add_argument("-n", "--num", type=int, default=DEFAULT_N, help="number of stories to fetch")
    p.add_argument("-w", "--workers", type=int, default=DEFAULT_WORKERS, help="concurrent fetch workers")
    p.add_argument("-o", "--output", default=OUTPUT_PATH, help="output JSON path")
    args = p.parse_args()
    crawl(args.num, args.workers, args.output)


if __name__ == "__main__":
    main()
