"""Tests for modules.keyword_extractor."""

from modules.keyword_extractor import extract_keywords, extract_term_frequencies


SAMPLE_TEXT = """
Artificial intelligence and machine learning are transforming modern healthcare diagnostics.
Hospitals use deep learning models to analyze radiology scans, detect tumors earlier, and
improve patient outcomes. Clinical decision support systems rely on natural language
processing to summarize electronic health records and extract critical patient metrics.
Data scientists validate healthcare models carefully to reduce algorithmic bias and
protect patient privacy across clinical institutions.
"""


def test_extract_keywords_returns_ranked_scores():
    df = extract_keywords(SAMPLE_TEXT, top_n=8)
    assert not df.empty
    assert len(df) <= 8
    assert list(df.columns) == ["keyword", "score", "frequency", "normalized_score"]
    # Scores must be descending.
    scores = list(df["score"])
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)
    assert df["normalized_score"].iloc[0] == 100.0


def test_extract_keywords_finds_domain_terms():
    df = extract_keywords(SAMPLE_TEXT, top_n=10)
    keywords = set(df["keyword"].str.lower())
    assert keywords & {"healthcare", "patient", "clinical", "learning", "models"}


def test_extract_keywords_empty_text():
    df = extract_keywords("", top_n=10)
    assert df.empty
    assert list(df.columns) == ["keyword", "score", "frequency", "normalized_score"]


def test_extract_term_frequencies():
    df = extract_term_frequencies(SAMPLE_TEXT, top_n=5)
    assert not df.empty
    assert len(df) == 5
    assert list(df.columns) == ["term", "count"]
    counts = list(df["count"])
    assert counts == sorted(counts, reverse=True)
