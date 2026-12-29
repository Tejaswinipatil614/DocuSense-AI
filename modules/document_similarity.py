"""Document comparison and similarity scoring using TF-IDF & cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.keyword_extractor import extract_keywords
from modules.text_preprocessor import get_stopwords, preprocess_text


@dataclass
class ComparisonResult:
    """Structured result of comparing two PDF documents."""

    doc1_name: str
    doc2_name: str
    similarity_score: float  # 0.0 to 1.0
    similarity_percentage: float  # 0.0 to 100.0
    common_keywords: List[str] = field(default_factory=list)
    unique_doc1_keywords: List[str] = field(default_factory=list)
    unique_doc2_keywords: List[str] = field(default_factory=list)
    doc1_stats: Dict[str, object] = field(default_factory=dict)
    doc2_stats: Dict[str, object] = field(default_factory=dict)
    keyword_overlap_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    vocabulary_jaccard: float = 0.0
    ai_comparison_summary: str = ""


def compare_documents(
    doc1_name: str,
    doc1_text: str,
    doc1_pages: int,
    doc2_name: str,
    doc2_text: str,
    doc2_pages: int,
    top_keywords: int = 20,
) -> ComparisonResult:
    """Compare two documents using TF-IDF cosine similarity and keyword overlap."""
    prep1 = preprocess_text(doc1_text or "")
    prep2 = preprocess_text(doc2_text or "")

    doc1_stats = {
        "pages": int(doc1_pages),
        "characters": len(doc1_text or ""),
        "words": len((doc1_text or "").split()),
        "filtered_tokens": prep1.filtered_token_count,
        "unique_tokens": prep1.unique_token_count,
    }
    doc2_stats = {
        "pages": int(doc2_pages),
        "characters": len(doc2_text or ""),
        "words": len((doc2_text or "").split()),
        "filtered_tokens": prep2.filtered_token_count,
        "unique_tokens": prep2.unique_token_count,
    }

    if not prep1.normalized_text or not prep2.normalized_text:
        return ComparisonResult(
            doc1_name=doc1_name,
            doc2_name=doc2_name,
            similarity_score=0.0,
            similarity_percentage=0.0,
            doc1_stats=doc1_stats,
            doc2_stats=doc2_stats,
        )

    stop_words = sorted(get_stopwords())
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 1),
        stop_words=stop_words,
        sublinear_tf=True,
        max_features=5000,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform([prep1.normalized_text, prep2.normalized_text])
        sim_score = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        sim_score = max(0.0, min(1.0, sim_score))
    except ValueError:
        sim_score = 0.0

    # Vocabulary Jaccard similarity (unique meaningful tokens overlap).
    vocab1: Set[str] = set(prep1.tokens_filtered)
    vocab2: Set[str] = set(prep2.tokens_filtered)
    union = vocab1 | vocab2
    intersection = vocab1 & vocab2
    jaccard = (len(intersection) / len(union)) if union else 0.0

    # Keyword sets from unigrams & bigrams per document.
    kw1_df = extract_keywords(doc1_text, top_n=top_keywords, ngram_range=(1, 1))
    kw2_df = extract_keywords(doc2_text, top_n=top_keywords, ngram_range=(1, 1))

    kw1_map = dict(zip(kw1_df["keyword"], kw1_df["score"])) if not kw1_df.empty else {}
    kw2_map = dict(zip(kw2_df["keyword"], kw2_df["score"])) if not kw2_df.empty else {}

    set1 = set(kw1_map.keys())
    set2 = set(kw2_map.keys())

    # Sort common terms by combined importance, unique terms by their own importance.
    common = sorted(
        (set1 & set2),
        key=lambda term: (kw1_map.get(term, 0.0) + kw2_map.get(term, 0.0)),
        reverse=True,
    )
    # Surface shared vocabulary terms if top-N overlap is small, while keeping lists disjoint.
    if len(common) < 5:
        freq_common = sorted(
            term for term in (vocab1 & vocab2) if term not in set(common) and len(term) > 3
        )
        c1 = {t: prep1.tokens_filtered.count(t) for t in freq_common[:80]}
        c2 = {t: prep2.tokens_filtered.count(t) for t in freq_common[:80]}
        ranked_extra = sorted(
            freq_common[:80],
            key=lambda t: min(c1[t], c2[t]),
            reverse=True,
        )
        common.extend(ranked_extra[: max(0, 10 - len(common))])

    common_set = set(common)
    unique1 = sorted(
        (set1 - set2 - common_set),
        key=lambda term: kw1_map.get(term, 0.0),
        reverse=True,
    )
    unique2 = sorted(
        (set2 - set1 - common_set),
        key=lambda term: kw2_map.get(term, 0.0),
        reverse=True,
    )

    # Build term-level comparison DataFrame for Plotly visualization.
    chart_terms = list(dict.fromkeys(common[:6] + unique1[:4] + unique2[:4]))
    rows = []
    if chart_terms:
        feat_names = list(vectorizer.get_feature_names_out())
        feat_index = {f: i for i, f in enumerate(feat_names)}
        arr = tfidf_matrix.toarray()
        for term in chart_terms:
            idx = feat_index.get(term)
            s1 = float(arr[0][idx]) if idx is not None else 0.0
            s2 = float(arr[1][idx]) if idx is not None else 0.0
            rows.append(
                {
                    "keyword": term,
                    "doc1_score": round(s1, 4),
                    "doc2_score": round(s2, 4),
                }
            )

    overlap_df = pd.DataFrame(rows)

    return ComparisonResult(
        doc1_name=doc1_name,
        doc2_name=doc2_name,
        similarity_score=round(sim_score, 4),
        similarity_percentage=round(sim_score * 100.0, 2),
        common_keywords=common[:15],
        unique_doc1_keywords=unique1[:15],
        unique_doc2_keywords=unique2[:15],
        doc1_stats=doc1_stats,
        doc2_stats=doc2_stats,
        keyword_overlap_df=overlap_df,
        vocabulary_jaccard=round(jaccard * 100.0, 2),
    )


def compute_similarity_matrix(documents: Dict[str, str]) -> pd.DataFrame:
    """Compute a pairwise TF-IDF cosine similarity matrix across multiple documents."""
    if len(documents) < 2:
        return pd.DataFrame()

    names = list(documents.keys())
    texts = [preprocess_text(documents[name]).normalized_text for name in names]
    if any(not t.strip() for t in texts):
        valid_pairs = [(n, t) for n, t in zip(names, texts) if t.strip()]
        if len(valid_pairs) < 2:
            return pd.DataFrame()
        names = [p[0] for p in valid_pairs]
        texts = [p[1] for p in valid_pairs]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 1),
        stop_words=sorted(get_stopwords()),
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    sim = cosine_similarity(matrix)
    sim = np.clip(sim * 100.0, 0.0, 100.0)
    return pd.DataFrame(np.round(sim, 1), index=names, columns=names)
