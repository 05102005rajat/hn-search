"""Shared tokenization/stemming/stopword logic for indexer.py and search.py.

Keeping this in one place guarantees index-time and query-time analysis stay
in lockstep -- any drift here would silently break every query (this is
exactly how the duplicate-query-term scoring bug crept in previously, when
the two files each had their own analyze()).
"""

from __future__ import annotations

import re

from nltk.stem import PorterStemmer

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'+#]*")

_STEMMER = PorterStemmer()

# Common English function words. Excluded from the index because they carry
# almost no discriminative signal but appear in nearly every document, so
# leaving them in bloats postings lists and lets queries built entirely out
# of stopwords (e.g. "the a of") return arbitrary matches instead of an
# empty/degenerate result.
STOPWORDS = frozenset("""
a an and are as at be by for from has have he i in is it its of on or
our that the their them these they this to was we were will with you
your not no do does did but if so than then too very can could should
would may might must shall
""".split())


def raw_tokens(text: str) -> list[str]:
    """Lowercase + regex-tokenize. Caller strips any markup/entities first
    (see indexer.tokenize, which does this before calling raw_tokens).

    Apostrophes are kept mid-token for contractions ("don't") but stripped
    from the ends: a quoted word like 'apostrophe' would otherwise match
    the token class and index as "apostrophe'" instead of "apostrophe".
    """
    return [t for t in (m.strip("'") for m in TOKEN_RE.findall(text.lower())) if t]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Drop stopwords, then Porter-stem what's left."""
    return [_STEMMER.stem(t) for t in tokens if t not in STOPWORDS]


def analyze(text: str) -> list[str]:
    """Full pipeline for plain text with no markup (search queries, phrases)."""
    return stem_tokens(raw_tokens(text))
