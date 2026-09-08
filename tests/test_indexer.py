import indexer


def test_tokenize_strips_html_tags():
    assert indexer.tokenize("<p>hello world</p>") == ["hello", "world"]


def test_tokenize_unescapes_html_entities_instead_of_leaking_them():
    # Regression test: raw HN text carries entities like &#x27; / &quot; /
    # &amp; alongside literal tags. Only stripping tags left "x27"/"quot"/
    # "amp" as bogus indexed tokens.
    tokens = indexer.tokenize("<p>Text with &#x27;apostrophe&#x27; and &quot;quotes&quot;</p>")
    assert "x27" not in tokens
    assert "quot" not in tokens
    assert "apostrophe" in tokens
    assert "quotes" in tokens


def test_doc_fingerprint_is_case_and_whitespace_insensitive():
    fp1 = indexer.doc_fingerprint("Some Title", "Some body text.")
    fp2 = indexer.doc_fingerprint("  SOME TITLE  ", "  SOME BODY TEXT.  ")
    assert fp1 == fp2


def test_doc_fingerprint_differs_for_different_content():
    fp1 = indexer.doc_fingerprint("Title A", "Body A")
    fp2 = indexer.doc_fingerprint("Title B", "Body B")
    assert fp1 != fp2


def test_vb_encode_decode_roundtrip():
    values = [0, 1, 127, 128, 300, 16384, 2**20]
    blob = indexer.vb_encode_list(values)
    from search import vb_decode

    assert vb_decode(blob) == values


def test_encode_postings_roundtrip():
    postings = [(0, 1, 3), (5, 2, 6), (9, 1, 1)]
    blob = indexer.encode_postings(postings)
    from search import decode_postings

    assert decode_postings(blob) == postings


def test_build_index_dedupes_and_skips_empty(built_index):
    analytics = built_index
    # 8 sample stories: 1 exact duplicate (ids 4/5) + 1 fully empty (id 8).
    assert analytics["doc_count"] == 6
    assert analytics["duplicates_skipped"] == 1
    assert analytics["empty_skipped"] == 1


def test_build_index_has_no_hyphenated_terms(built_index):
    with open("index_output/inverted_index.pkl", "rb") as f:
        import pickle

        directory = pickle.load(f)
    assert not any("-" in term for term in directory)
