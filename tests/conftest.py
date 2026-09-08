import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import indexer  # noqa: E402

SAMPLE_STORIES = [
    {
        "id": 1,
        "type": "story",
        "title": "Open-source compiler released",
        "text": "A fully open source project written in Rust.",
        "url": "https://example.com/1",
        "score": 100,
    },
    {
        "id": 2,
        "type": "story",
        "title": "Show HN: Rust compiler in the browser",
        "text": "Compile Rust to WASM directly in your browser.",
        "url": "https://example.com/2",
        "score": 50,
    },
    {
        "id": 3,
        "type": "story",
        "title": "Ask HN: best books on machine learning",
        "text": "Looking for machine learning book recommendations.",
        "url": "",
        "score": 20,
    },
    {
        "id": 4,
        "type": "story",
        "title": "Duplicate story title",
        "text": "This body is duplicated on purpose.",
        "url": "https://example.com/4",
        "score": 5,
    },
    {
        # Same title/text (different case/whitespace) as id 4 -> must be
        # deduped by doc_fingerprint's normalised MD5.
        "id": 5,
        "type": "story",
        "title": "  DUPLICATE STORY TITLE  ",
        "text": "  THIS BODY IS DUPLICATED ON PURPOSE.  ",
        "url": "https://example.com/5",
        "score": 5,
    },
    {
        "id": 6,
        "type": "story",
        "title": "Entities &amp; tags test",
        "text": "<p>Text with &#x27;apostrophe&#x27; and &quot;quotes&quot;</p>",
        "url": "",
        "score": 1,
    },
    {
        "id": 7,
        "type": "story",
        "title": "Python python python",
        "text": "python programming language",
        "url": "https://example.com/7",
        "score": 42,
    },
    {
        # No title and no text -> must be skipped as empty.
        "id": 8,
        "type": "job",
        "title": "",
        "text": "",
        "url": "",
        "score": 0,
    },
]


@pytest.fixture
def built_index(tmp_path, monkeypatch):
    """Chdir into a scratch dir, write sample stories, build a real index."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("data", exist_ok=True)
    with open(os.path.join("data", "stories.json"), "w", encoding="utf-8") as f:
        json.dump(SAMPLE_STORIES, f)

    analytics = indexer.build_index(os.path.join("data", "stories.json"), flush_every=500)
    return analytics
