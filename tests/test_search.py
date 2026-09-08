import pytest

from search import SearchEngine


@pytest.fixture
def engine(built_index):
    eng = SearchEngine()
    yield eng
    eng.close()


def test_and_retrieval_finds_matching_doc(engine):
    result = engine.search("rust compiler", top_k=10)
    assert result["mode"] == "and"
    titles = [r["title"] for r in result["results"]]
    assert any("compiler" in t.lower() for t in titles)


def test_or_fallback_when_and_has_no_hits(engine):
    # "python" only appears in doc 7; "rust" only in docs 1/2 -- no doc has both.
    result = engine.search("python rust", top_k=10)
    assert result["mode"] == "or"
    assert result["candidate_count"] > 0


def test_phrase_query_requires_adjacency(engine):
    result = engine.search('"machine learning"', top_k=10)
    assert result["results"], "expected the machine-learning doc to match"
    for r in result["results"]:
        assert "machine learning" in (r["title"] + " " + r["snippet"]).lower()


def test_hyphenated_title_matches_unhyphenated_query(engine):
    # Regression test for the tokenizer bug: "Open-source compiler released"
    # must be findable by a plain "open source" query post-fix.
    result = engine.search("open source", top_k=10)
    assert any("Open-source" in r["title"] for r in result["results"])


def test_stopword_only_query_is_empty_not_a_crash(engine):
    result = engine.search("the a of", top_k=10)
    assert result["mode"] == "empty"
    assert result["results"] == []


def test_duplicate_query_terms_do_not_inflate_score(engine):
    # Regression test: repeated query terms used to skip deduping before
    # intersection, wrongly re-triggering the multi-term coordination bonus.
    single = engine.search("python", top_k=10)
    repeated = engine.search("python python python", top_k=10)

    assert single["results"] and repeated["results"]
    top_single = single["results"][0]
    top_repeated = repeated["results"][0]
    assert top_single["hn_id"] == top_repeated["hn_id"]
    assert top_single["score"] == top_repeated["score"]
    assert top_single["matched_terms"] == top_repeated["matched_terms"] == 1


def test_html_entities_do_not_leak_into_matches(engine):
    # Regression test: only stripping HTML tags (not decoding entities) used
    # to leave escaped punctuation as bogus literal tokens like "x27"/"amp".
    for bogus in ("x27", "amp"):
        result = engine.search(bogus, top_k=10)
        assert result["mode"] == "or"
        assert result["candidate_count"] == 0
