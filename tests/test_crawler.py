import crawler


def test_fetch_story_ids_unions_all_six_feeds(monkeypatch):
    # Regression test: an early-exit `break` used to stop after the first
    # feed satisfied the requested count, silently skipping 5 of 6 feeds.
    feed_payloads = {
        crawler.FEED_URLS["top"]: [1, 2, 3],
        crawler.FEED_URLS["new"]: [3, 4, 5],  # overlaps with "top" on id 3
        crawler.FEED_URLS["best"]: [6],
        crawler.FEED_URLS["ask"]: [7],
        crawler.FEED_URLS["show"]: [8],
        crawler.FEED_URLS["job"]: [9],
    }

    def fake_fetch_json(url, retries=3, timeout=10.0):
        return feed_payloads.get(url, [])

    monkeypatch.setattr(crawler, "fetch_json", fake_fetch_json)

    ids = crawler.fetch_story_ids(limit=100)

    # Every feed must be represented, and overlapping id 3 counted once.
    assert set(ids) == {1, 2, 3, 4, 5, 6, 7, 8, 9}
    assert len(ids) == 9


def test_fetch_story_ids_respects_limit(monkeypatch):
    monkeypatch.setattr(crawler, "fetch_json", lambda url, retries=3, timeout=10.0: [1, 2, 3, 4, 5])
    ids = crawler.fetch_story_ids(limit=2)
    assert ids == [1, 2]


def test_fetch_story_ids_tolerates_a_dead_feed(monkeypatch):
    def fake_fetch_json(url, retries=3, timeout=10.0):
        if url == crawler.FEED_URLS["ask"]:
            return None
        return [1]

    monkeypatch.setattr(crawler, "fetch_json", fake_fetch_json)
    ids = crawler.fetch_story_ids(limit=100)
    assert ids == [1]
