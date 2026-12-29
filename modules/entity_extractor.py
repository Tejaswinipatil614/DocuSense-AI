"""Named Entity Recognition (NER) using spaCy with graceful model fallback."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULT_SPACY_MODEL = "en_core_web_sm"
MAX_NER_CHARS = 100_000  # Avoid excessive memory/time on huge documents.

# Human-readable labels for common spaCy entity types.
ENTITY_CATEGORY_LABELS: Dict[str, str] = {
    "PERSON": "People",
    "ORG": "Organizations",
    "GPE": "Locations (Countries / Cities)",
    "LOC": "Other Locations",
    "DATE": "Dates & Periods",
    "TIME": "Times",
    "MONEY": "Monetary Values",
    "PERCENT": "Percentages",
    "PRODUCT": "Products",
    "EVENT": "Events",
    "NORP": "Nationalities / Groups",
    "LAW": "Laws & Standards",
    "WORK_OF_ART": "Works / Titles",
    "CARDINAL": "Key Numbers",
    "ORDINAL": "Ordinals",
    "QUANTITY": "Quantities",
}

PRIORITY_ORDER = [
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "DATE",
    "MONEY",
    "PERCENT",
    "PRODUCT",
    "EVENT",
    "LAW",
    "NORP",
]

_CACHED_NLP = None
_CACHED_ERROR: Optional[str] = None
_MODEL_CHECKED = False


@dataclass
class EntityExtractionResult:
    """Structured NER output grouped by category."""

    available: bool
    model_name: str
    entities_by_label: Dict[str, List[Dict[str, object]]] = field(default_factory=dict)
    total_mentions: int = 0
    unique_entities: int = 0
    truncated: bool = False
    error_message: Optional[str] = None
    install_hint: Optional[str] = None


def check_spacy_status(model_name: str = DEFAULT_SPACY_MODEL) -> dict:
    """Check whether spaCy and the configured language model are ready to use."""
    global _CACHED_NLP, _CACHED_ERROR, _MODEL_CHECKED

    if _MODEL_CHECKED and model_name == DEFAULT_SPACY_MODEL:
        return {
            "available": _CACHED_NLP is not None,
            "model_name": model_name,
            "error": _CACHED_ERROR,
            "install_hint": (
                None
                if _CACHED_NLP is not None
                else f"pip install spacy\npython -m spacy download {model_name}"
            ),
        }

    try:
        import spacy
    except ImportError:
        _MODEL_CHECKED = True
        _CACHED_NLP = None
        _CACHED_ERROR = "The 'spacy' library is not installed in the current Python environment."
        return {
            "available": False,
            "model_name": model_name,
            "error": _CACHED_ERROR,
            "install_hint": f"pip install spacy\npython -m spacy download {model_name}",
        }

    try:
        nlp = spacy.load(model_name)
        _MODEL_CHECKED = True
        _CACHED_NLP = nlp
        _CACHED_ERROR = None
        return {
            "available": True,
            "model_name": model_name,
            "error": None,
            "install_hint": None,
        }
    except OSError:
        _MODEL_CHECKED = True
        _CACHED_NLP = None
        _CACHED_ERROR = (
            f"spaCy is installed, but the English language model '{model_name}' "
            "is not downloaded yet."
        )
        return {
            "available": False,
            "model_name": model_name,
            "error": _CACHED_ERROR,
            "install_hint": f"python -m spacy download {model_name}",
        }
    except Exception as exc:
        _MODEL_CHECKED = True
        _CACHED_NLP = None
        _CACHED_ERROR = f"Failed to load spaCy model '{model_name}': {exc}"
        return {
            "available": False,
            "model_name": model_name,
            "error": _CACHED_ERROR,
            "install_hint": f"python -m spacy download {model_name}",
        }


def reset_spacy_cache() -> None:
    """Clear the cached spaCy model status (useful in tests or after installation)."""
    global _CACHED_NLP, _CACHED_ERROR, _MODEL_CHECKED
    _CACHED_NLP = None
    _CACHED_ERROR = None
    _MODEL_CHECKED = False


def extract_entities(
    text: str,
    model_name: str = DEFAULT_SPACY_MODEL,
    max_per_category: int = 20,
) -> EntityExtractionResult:
    """Run spaCy NER and return entities grouped cleanly by category label."""
    status = check_spacy_status(model_name=model_name)
    if not status["available"]:
        return EntityExtractionResult(
            available=False,
            model_name=model_name,
            error_message=status["error"],
            install_hint=status["install_hint"],
        )

    if not text or not text.strip():
        return EntityExtractionResult(
            available=True,
            model_name=model_name,
            entities_by_label={},
            total_mentions=0,
            unique_entities=0,
        )

    truncated = len(text) > MAX_NER_CHARS
    sample = text[:MAX_NER_CHARS] if truncated else text

    nlp = _CACHED_NLP
    # Disable unused pipeline components for faster extraction.
    with nlp.select_pipes(disable=[p for p in ("tagger", "parser", "lemmatizer") if p in nlp.pipe_names]):
        doc = nlp(sample)

    counts: Dict[str, Counter] = {}
    display_case: Dict[tuple, str] = {}
    total_mentions = 0

    for ent in doc.ents:
        cleaned = " ".join(ent.text.split()).strip()
        if not cleaned or len(cleaned) < 2:
            continue
        label = ent.label_
        # Skip noisy standalone ordinals/cardinals unless useful; keep core semantic types.
        if label in {"ORDINAL"}:
            continue
        key = cleaned.lower()
        counts.setdefault(label, Counter())[key] += 1
        display_case.setdefault((label, key), cleaned)
        total_mentions += 1

    ordered_labels = [lbl for lbl in PRIORITY_ORDER if lbl in counts]
    ordered_labels.extend(sorted(lbl for lbl in counts if lbl not in PRIORITY_ORDER))

    grouped: Dict[str, List[Dict[str, object]]] = {}
    unique_total = 0
    for label in ordered_labels:
        items = []
        for key, freq in counts[label].most_common(max_per_category):
            items.append({"text": display_case[(label, key)], "count": freq})
        if items:
            grouped[label] = items
            unique_total += len(counts[label])

    return EntityExtractionResult(
        available=True,
        model_name=model_name,
        entities_by_label=grouped,
        total_mentions=total_mentions,
        unique_entities=unique_total,
        truncated=truncated,
    )


def get_entity_category_label(label: str) -> str:
    """Convert a spaCy entity tag (e.g., GPE) into a friendly UI heading."""
    return ENTITY_CATEGORY_LABELS.get(label, label.title())
