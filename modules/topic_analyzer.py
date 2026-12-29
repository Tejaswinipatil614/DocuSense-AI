"""Optional topic modeling using LDA or K-Means clustering on uploaded documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from modules.text_preprocessor import get_stopwords, preprocess_text


@dataclass
class TopicResult:
    """Results produced by LDA or K-Means topic modeling."""

    method: str
    n_topics: int
    topics: List[Dict[str, object]] = field(default_factory=list)
    document_assignments: pd.DataFrame = field(default_factory=pd.DataFrame)
    error_message: str = ""


def _build_corpus_segments(documents: Dict[str, str], min_segments: int = 4) -> tuple:
    """Build clean text units from uploaded documents.

    When only 1–3 documents are uploaded, split them into paragraphs/segments
    so topic modeling still uncovers real sub-themes from the text.
    """
    names: List[str] = []
    texts: List[str] = []

    if len(documents) >= min_segments:
        for name, raw in documents.items():
            norm = preprocess_text(raw).normalized_text
            if norm:
                names.append(name)
                texts.append(norm)
    else:
        for name, raw in documents.items():
            paras = [p.strip() for p in re.split(r"\n{2,}", raw or "") if len(p.split()) >= 15]
            if len(paras) < 2:
                words = (raw or "").split()
                paras = [
                    " ".join(words[i : i + 100])
                    for i in range(0, len(words), 100)
                    if len(words[i : i + 100]) >= 10
                ]
            for idx, seg in enumerate(paras, start=1):
                norm = preprocess_text(seg).normalized_text
                if norm:
                    names.append(f"{name} (Section {idx})")
                    texts.append(norm)

    return names, texts


def analyze_topics(
    documents: Dict[str, str],
    method: str = "LDA",
    n_topics: int = 3,
    top_words: int = 7,
) -> TopicResult:
    """Discover latent topics using either Latent Dirichlet Allocation (LDA) or K-Means."""
    if not documents:
        return TopicResult(
            method=method,
            n_topics=0,
            error_message="Upload at least one readable PDF document to run topic analysis.",
        )

    names, corpus = _build_corpus_segments(documents)
    if len(corpus) < 2:
        return TopicResult(
            method=method,
            n_topics=0,
            error_message="Not enough text content to extract multiple topics. Upload longer or additional PDFs.",
        )

    effective_topics = max(2, min(int(n_topics), len(corpus)))
    stop_words = sorted(get_stopwords())

    if method.upper() == "K-MEANS":
        vectorizer = TfidfVectorizer(
            stop_words=stop_words,
            max_features=1500,
            ngram_range=(1, 1),
        )
        try:
            matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            return TopicResult(
                method="K-Means",
                n_topics=0,
                error_message="Insufficient vocabulary diversity for K-Means clustering.",
            )

        if matrix.shape[1] < effective_topics:
            return TopicResult(
                method="K-Means",
                n_topics=0,
                error_message="Not enough unique terms to form the requested number of topic clusters.",
            )

        km = KMeans(n_clusters=effective_topics, random_state=42, n_init=10)
        labels = km.fit_predict(matrix)
        feature_names = vectorizer.get_feature_names_out()

        topics = []
        for idx in range(effective_topics):
            centroid = km.cluster_centers_[idx]
            top_indices = centroid.argsort()[::-1][:top_words]
            kw_list = [str(feature_names[i]) for i in top_indices if centroid[i] > 0]
            count = int(np.sum(labels == idx))
            topics.append(
                {
                    "topic_id": idx + 1,
                    "label": f"Topic {idx + 1}",
                    "keywords": kw_list,
                    "item_count": count,
                }
            )

        assignments = pd.DataFrame(
            {
                "segment": names,
                "topic": [f"Topic {int(lbl) + 1}" for lbl in labels],
            }
        )
        return TopicResult(
            method="K-Means",
            n_topics=effective_topics,
            topics=topics,
            document_assignments=assignments,
        )

    # Default: Latent Dirichlet Allocation (LDA)
    vectorizer = CountVectorizer(
        stop_words=stop_words,
        max_features=1500,
        min_df=1,
    )
    try:
        count_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return TopicResult(
            method="LDA",
            n_topics=0,
            error_message="Insufficient vocabulary diversity for LDA topic modeling.",
        )

    if count_matrix.shape[1] < effective_topics:
        return TopicResult(
            method="LDA",
            n_topics=0,
            error_message="Not enough unique terms to extract the requested number of LDA topics.",
        )

    lda = LatentDirichletAllocation(
        n_components=effective_topics,
        random_state=42,
        learning_method="batch",
        max_iter=20,
    )
    doc_topic_dist = lda.fit_transform(count_matrix)
    feature_names = vectorizer.get_feature_names_out()

    dominant = np.argmax(doc_topic_dist, axis=1)
    topics = []
    for idx, weights in enumerate(lda.components_):
        top_indices = weights.argsort()[::-1][:top_words]
        kw_list = [str(feature_names[i]) for i in top_indices]
        topics.append(
            {
                "topic_id": idx + 1,
                "label": f"Topic {idx + 1}",
                "keywords": kw_list,
                "item_count": int(np.sum(dominant == idx)),
            }
        )

    assignments = pd.DataFrame(
        {
            "segment": names,
            "topic": [f"Topic {int(d) + 1}" for d in dominant],
            "confidence": [round(float(np.max(row)) * 100.0, 1) for row in doc_topic_dist],
        }
    )
    return TopicResult(
        method="LDA",
        n_topics=effective_topics,
        topics=topics,
        document_assignments=assignments,
    )
