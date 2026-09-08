from analyzer import analyze, raw_tokens, stem_tokens


def test_hyphenated_compound_splits_into_two_tokens():
    # Regression test: the tokenizer regex used to include '-' as a
    # continuation character, so "open-source" indexed as one unsplittable
    # token that nobody typing "open source" could ever match.
    assert raw_tokens("open-source") == ["open", "source"]


def test_stopwords_are_dropped():
    stemmed = stem_tokens(raw_tokens("the quick fox and the lazy dog"))
    assert "the" not in stemmed
    assert "and" not in stemmed
    assert "quick" in stemmed
    assert "fox" in stemmed


def test_query_of_only_stopwords_analyzes_to_nothing():
    assert analyze("the a of") == []


def test_analyze_stems_words():
    assert analyze("running") == ["run"]


def test_apostrophes_and_symbols_kept_within_token():
    # '+' and '#' are kept so tokens like "c++" / "c#" survive as one token.
    assert "c++" in raw_tokens("c++ is fast")
    assert "c#" in raw_tokens("c# is fast")
