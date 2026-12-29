"""Text cleaning, normalization, tokenization, and stopword removal using NLTK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set, Tuple
import re
import string
import unicodedata

# Compact built-in English stopword fallback used ONLY if NLTK corpus data
# is not downloaded (e.g., offline first run).
_FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "didn", "do",
    "does", "doesn", "doing", "don", "down", "during", "each", "few", "for",
    "from", "further", "had", "hadn", "has", "hasn", "have", "haven", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
    "if", "in", "into", "is", "isn", "it", "its", "itself", "just", "ll", "m",
    "ma", "me", "might", "more", "most", "must", "my", "myself", "need", "no",
    "nor", "not", "now", "o", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan",
    "she", "should", "so", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "ve", "very", "was",
    "wasn", "we", "were", "weren", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "won", "would", "y", "you", "your",
    "yours", "yourself", "yourselves", "also", "may", "one", "two", "three",
    "however", "therefore", "thus", "within", "without", "using", "used", "use",
    "page", "et", "al", "fig", "table", "per",
}

_NLTK_READY_STATE: dict = {"checked": False, "stopwords": None, "tokenizer": False}


_EXTRA_STOPWORDS: Set[str] = {
    "also", "et", "al", "page", "fig", "table", "per",
    "across", "among", "around", "however", "therefore", "thus",
    "within", "without", "using", "used", "use", "like", "many",
    "often", "may", "might", "must", "shall", "would", "could",
}


def _ensure_nltk_resources() -> Tuple[Set[str], bool]:
    """Load NLTK stopwords and check tokenizer availability without crashing offline."""
    if _NLTK_READY_STATE["checked"]:
        return _NLTK_READY_STATE["stopwords"], _NLTK_READY_STATE["tokenizer"]

    stop_set = set(_FALLBACK_STOPWORDS) | _EXTRA_STOPWORDS
    has_punkt = False

    try:
        import nltk
        from nltk.corpus import stopwords as nltk_stopwords

        try:
            stop_set = set(nltk_stopwords.words("english")) | _EXTRA_STOPWORDS
        except LookupError:
            pass

        for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
            try:
                nltk.data.find(resource)
                has_punkt = True
                break
            except LookupError:
                continue
    except Exception:
        pass

    _NLTK_READY_STATE["checked"] = True
    _NLTK_READY_STATE["stopwords"] = stop_set
    _NLTK_READY_STATE["tokenizer"] = has_punkt
    return stop_set, has_punkt


def get_preprocessing_backend_info() -> dict:
    """Return status information showing whether NLTK corpora are active."""
    stop_set, has_punkt = _ensure_nltk_resources()
    nltk_stopwords_active = stop_set != _FALLBACK_STOPWORDS
    return {
        "nltk_stopwords_loaded": nltk_stopwords_active,
        "nltk_tokenizer_loaded": has_punkt,
        "stopword_count": len(stop_set),
    }


def get_stopwords() -> Set[str]:
    """Return the active English stopword set."""
    stop_set, _ = _ensure_nltk_resources()
    return stop_set


def clean_text(text: str) -> str:
    """Clean raw PDF text by normalizing Unicode, fixing broken hyphenation, and collapsing spaces."""
    if not text:
        return ""
    # Normalize Unicode quotes, ligatures (fi/fl), and accents cleanly.
    normalized = unicodedata.normalize("NFKC", text)
    # Rejoin words broken across PDF line endings (e.g., "docu-\nment").
    normalized = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", normalized)
    # Remove URLs and email addresses from NLP noise while preserving readability.
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"\S+@\S+\.\S+", " ", normalized)
    # Collapse whitespace.
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def tokenize_text(text: str) -> List[str]:
    """Tokenize lowercase text using NLTK word_tokenize when available, else regex."""
    if not text:
        return []
    _, has_punkt = _ensure_nltk_resources()
    if has_punkt:
        try:
            from nltk.tokenize import word_tokenize

            return word_tokenize(text)
        except Exception:
            pass
    return re.findall(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z]+)?\b", text)


@dataclass
class PreprocessedResult:
    """Container holding raw-to-processed text stages and summary metrics."""

    cleaned_text: str
    lowercase_text: str
    tokens_raw: List[str]
    tokens_filtered: List[str]
    normalized_text: str
    original_char_count: int
    cleaned_char_count: int
    original_token_count: int
    filtered_token_count: int
    unique_token_count: int
    removed_stopword_count: int
    backend_info: dict


def preprocess_text(text: str, min_token_length: int = 2) -> PreprocessedResult:
    """Run the full NLP preprocessing pipeline on input document text.

    Steps:
    1. Text cleaning & Unicode normalization
    2. Lowercase conversion
    3. Tokenization (NLTK when available)
    4. Punctuation & pure-number removal
    5. Stopword removal
    6. Basic token normalization & filtering
    """
    original_char_count = len(text or "")
    cleaned = clean_text(text or "")
    lowered = cleaned.lower()

    raw_tokens = tokenize_text(lowered)
    stopwords = get_stopwords()
    punct_table = str.maketrans("", "", string.punctuation)

    filtered_tokens: List[str] = []
    removed_stopwords = 0

    for tok in raw_tokens:
        # Remove punctuation characters from each token.
        clean_tok = tok.translate(punct_table).strip()
        if not clean_tok:
            continue
        # Remove standalone numbers and very short fragments.
        if clean_tok.isdigit() or len(clean_tok) < min_token_length:
            continue
        if not re.match(r"^[a-z][a-z0-9]*$", clean_tok):
            continue
        if clean_tok in stopwords:
            removed_stopwords += 1
            continue
        filtered_tokens.append(clean_tok)

    normalized_text = " ".join(filtered_tokens)

    return PreprocessedResult(
        cleaned_text=cleaned,
        lowercase_text=lowered,
        tokens_raw=raw_tokens,
        tokens_filtered=filtered_tokens,
        normalized_text=normalized_text,
        original_char_count=original_char_count,
        cleaned_char_count=len(cleaned),
        original_token_count=len(raw_tokens),
        filtered_token_count=len(filtered_tokens),
        unique_token_count=len(set(filtered_tokens)),
        removed_stopword_count=removed_stopwords,
        backend_info=get_preprocessing_backend_info(),
    )


def split_into_sentences(text: str) -> List[str]:
    """Split cleaned text into sentences for chunking and analysis."""
    cleaned = clean_text(text or "")
    if not cleaned:
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    return [s.strip() for s in sentences if s.strip()]
