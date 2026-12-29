"""TF-IDF keyword and keyphrase extraction."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from modules.text_preprocessor import get_stopwords, preprocess_text


def _split_document_segments(text: str, target_words: int = 120) -> List[str]:
    """Split a single document into pseudo-documents so TF-IDF IDF weights work cleanly."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text or "") if p.strip()]
    if len(paragraphs) >= 3:
        return paragraphs

    words = (text or "").split()
    if len(words) <= target_words:
        return [text.strip()] if text and text.strip() else []

    segments: List[str] = []
    for start in range(0, len(words), target_words):
        chunk = " ".join(words[start : start + target_words]).strip()
        if chunk:
            segments.append(chunk)
    return segments


def extract_keywords(
    text: str,
    top_n: int = 10,
    ngram_range: Tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """Extract the top TF-IDF keywords and keyphrases with importance scores.

    Returns a DataFrame with columns:
        keyword, score, frequency, normalized_score
    """
    if not text or not text.strip() or top_n <= 0:
        return pd.DataFrame(columns=["keyword", "score", "frequency", "normalized_score"])

    prep = preprocess_text(text)
    if not prep.tokens_filtered:
        return pd.DataFrame(columns=["keyword", "score", "frequency", "normalized_score"])

    # Segment text so IDF can differentiate core topic terms from boilerplate terms.
    raw_segments = _split_document_segments(text)
    processed_segments = [preprocess_text(seg).normalized_text for seg in raw_segments]
    processed_segments = [seg for seg in processed_segments if seg.strip()]

    if not processed_segments:
        return pd.DataFrame(columns=["keyword", "score", "frequency", "normalized_score"])

    stop_words = sorted(get_stopwords())
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words,
        token_pattern=r"\b[a-zA-Z][a-zA-Z0-9]{1,}\b",
        max_features=3000,
        sublinear_tf=True,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(processed_segments)
    except ValueError:
        return pd.DataFrame(columns=["keyword", "score", "frequency", "normalized_score"])

    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0:
        return pd.DataFrame(columns=["keyword", "score", "frequency", "normalized_score"])

    # Average TF-IDF score across document segments gives balanced importance.
    mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()

    # Count actual occurrences in the normalized document text.
    unigram_counts = Counter(prep.tokens_filtered)
    full_norm = prep.normalized_text

    records: List[Dict[str, object]] = []
    for term, score in zip(feature_names, mean_scores):
        if score <= 0:
            continue
        if " " in term:
            freq = len(re.findall(rf"\b{re.escape(term)}\b", full_norm))
            # Prefer bigrams that appear at least twice when we have a rich document.
            if len(processed_segments) >= 3 and freq < 2:
                continue
        else:
            freq = unigram_counts.get(term, 0)

        if freq == 0:
            continue
        records.append(
            {
                "keyword": term,
                "score": float(score),
                "frequency": int(freq),
            }
        )

    if not records:
        return pd.DataFrame(columns=["keyword", "score", "frequency", "normalized_score"])

    df = pd.DataFrame(records).sort_values(
        by=["score", "frequency", "keyword"],
        ascending=[False, False, True],
    )
    df = df.head(top_n).reset_index(drop=True)
    max_score = df["score"].max()
    df["score"] = df["score"].round(4)
    df["normalized_score"] = ((df["score"] / max_score) * 100.0).round(1) if max_score > 0 else 0.0
    return df


def extract_term_frequencies(text: str, top_n: int = 15) -> pd.DataFrame:
    """Return top unigram term frequencies from preprocessed text."""
    prep = preprocess_text(text)
    if not prep.tokens_filtered:
        return pd.DataFrame(columns=["term", "count"])

    counts = Counter(prep.tokens_filtered).most_common(top_n)
    return pd.DataFrame(counts, columns=["term", "count"])
