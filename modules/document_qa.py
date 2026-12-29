"""Document-grounded Question Answering using TF-IDF retrieval + Gemini API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.ai_service import (
    GeminiServiceError,
    classify_gemini_error,
    generate_with_metadata,
    get_ai_status,
)
from modules.pdf_processor import PageData
from modules.text_preprocessor import get_stopwords, preprocess_text

DEFAULT_CHUNK_WORDS = 160
DEFAULT_OVERLAP_WORDS = 35
DEFAULT_TOP_K = 4
MIN_RELEVANCE_THRESHOLD = 0.04


@dataclass
class TextChunk:
    """A page-tracked text chunk used for similarity retrieval."""

    chunk_id: int
    page_numbers: List[int]
    text: str
    score: float = 0.0

    @property
    def page_label(self) -> str:
        if not self.page_numbers:
            return "Unknown"
        if len(self.page_numbers) == 1:
            return f"Page {self.page_numbers[0]}"
        return f"Pages {min(self.page_numbers)}–{max(self.page_numbers)}"


@dataclass
class QAResponse:
    """Answer and supporting page-cited chunks returned for a user question."""

    question: str
    answer: str
    retrieved_chunks: List[TextChunk] = field(default_factory=list)
    page_references: List[int] = field(default_factory=list)
    ai_generated: bool = False
    has_relevant_context: bool = False
    error_message: str = ""
    error_category: str = ""
    retryable: bool = False
    model_used: str = ""
    used_fallback: bool = False
    fallback_notice: str = ""


def build_page_chunks(
    pages: List[PageData],
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> List[TextChunk]:
    """Split page-wise extracted text into overlapping chunks preserving page numbers."""
    chunks: List[TextChunk] = []
    chunk_id = 1
    step = max(1, chunk_words - overlap_words)

    for page in pages:
        text = (page.text or "").strip()
        if not text:
            continue
        words = text.split()
        if len(words) <= chunk_words:
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    page_numbers=[page.page_number],
                    text=text,
                )
            )
            chunk_id += 1
        else:
            for start in range(0, len(words), step):
                window = words[start : start + chunk_words]
                if len(window) < 12 and start > 0:
                    break
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        page_numbers=[page.page_number],
                        text=" ".join(window),
                    )
                )
                chunk_id += 1
                if start + chunk_words >= len(words):
                    break

    return chunks


def retrieve_relevant_chunks(
    question: str,
    chunks: List[TextChunk],
    top_k: int = DEFAULT_TOP_K,
) -> List[TextChunk]:
    """Retrieve the top-K most relevant document chunks via TF-IDF cosine similarity."""
    if not question or not question.strip() or not chunks:
        return []

    chunk_norms = [preprocess_text(c.text).normalized_text for c in chunks]
    query_norm = preprocess_text(question).normalized_text
    if not query_norm:
        query_norm = question.lower().strip()

    corpus = chunk_norms + [query_norm]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=sorted(get_stopwords()),
        sublinear_tf=True,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return []

    query_vec = tfidf_matrix[-1]
    doc_vecs = tfidf_matrix[:-1]
    scores = cosine_similarity(query_vec, doc_vecs).ravel()

    ranked_indices = np.argsort(scores)[::-1]
    selected: List[TextChunk] = []
    for idx in ranked_indices[:top_k]:
        score = float(scores[idx])
        if score >= MIN_RELEVANCE_THRESHOLD:
            orig = chunks[int(idx)]
            selected.append(
                TextChunk(
                    chunk_id=orig.chunk_id,
                    page_numbers=list(orig.page_numbers),
                    text=orig.text,
                    score=round(score, 4),
                )
            )
    return selected


def answer_document_question(
    document_name: str,
    pages: List[PageData],
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> QAResponse:
    """Answer a user question strictly grounded in retrieved chunks of the document."""
    clean_question = (question or "").strip()
    if not clean_question:
        return QAResponse(
            question="",
            answer="Please enter a question about your document.",
            error_message="Empty question.",
        )

    chunks = build_page_chunks(pages)
    if not chunks:
        return QAResponse(
            question=clean_question,
            answer="No readable text is available in this document to answer questions.",
            error_message="Empty document content.",
        )

    # For broad overview/findings questions, ensure opening/closing pages are considered alongside TF-IDF hits.
    broad_triggers = (
        "what is this document about",
        "summarize",
        "summarise",
        "overview",
        "conclusion",
        "main topic",
        "important topics",
        "main findings",
        "key findings",
        "key takeaways",
        "important takeaways",
    )
    is_broad = any(trigger in clean_question.lower() for trigger in broad_triggers)

    retrieved = retrieve_relevant_chunks(clean_question, chunks, top_k=top_k)

    if is_broad and len(retrieved) < 2:
        fallback_chunks: List[TextChunk] = []
        # Include first chunks and closing chunk for overview/conclusion questions.
        picks = [chunks[0]]
        if len(chunks) > 1:
            picks.append(chunks[1])
        if len(chunks) > 2:
            picks.append(chunks[-1])
        existing_ids = {c.chunk_id for c in retrieved}
        for c in picks:
            if c.chunk_id not in existing_ids:
                fallback_chunks.append(
                    TextChunk(
                        chunk_id=c.chunk_id,
                        page_numbers=list(c.page_numbers),
                        text=c.text,
                        score=0.0,
                    )
                )
        retrieved = (retrieved + fallback_chunks)[:top_k]

    page_refs = sorted({p for ch in retrieved for p in ch.page_numbers})

    if not retrieved:
        return QAResponse(
            question=clean_question,
            answer=(
                f"I could not find relevant information in '{document_name}' to answer that question. "
                "Please ask a question specifically related to the uploaded document's contents."
            ),
            retrieved_chunks=[],
            page_references=[],
            ai_generated=False,
            has_relevant_context=False,
        )

    ai_status = get_ai_status()
    if not ai_status["ready"]:
        return QAResponse(
            question=clean_question,
            answer=(
                "Gemini API key is not configured, so I cannot generate a synthesized AI answer right now. "
                "However, TF-IDF retrieval found the most relevant passages from your document below "
                f"(referenced on page(s): {', '.join(str(p) for p in page_refs)}). "
                "Add GEMINI_API_KEY to your .env file to enable full AI answers."
            ),
            retrieved_chunks=retrieved,
            page_references=page_refs,
            ai_generated=False,
            has_relevant_context=True,
            error_message="GEMINI_API_KEY not configured.",
        )

    context_blocks = []
    for ch in retrieved:
        context_blocks.append(f"[{ch.page_label} | Relevance: {ch.score:.2f}]\n{ch.text}")
    context_text = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "You are DocuSense AI, a strict document-grounded question-answering assistant. "
        "Answer the user's question ONLY using facts explicitly stated in the provided document excerpts. "
        "Do NOT use outside knowledge, do NOT guess, and do NOT invent facts. "
        "If the excerpts do not contain enough information to answer the question, respond clearly: "
        "'This information is not available in the uploaded document.' "
        "Always mention the relevant page number(s) inline when citing facts (e.g., (Page 2))."
    )

    prompt = f"""Document: {document_name}

Retrieved Document Excerpts:
{context_text}

User Question: {clean_question}

Provide a clear, accurate, concise answer strictly grounded in the excerpts above:"""

    try:
        gen_res = generate_with_metadata(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0.1,
        )
        answer_text = gen_res.text
        not_found = "not available in the uploaded document" in answer_text.lower()
        return QAResponse(
            question=clean_question,
            answer=answer_text,
            retrieved_chunks=retrieved,
            page_references=[] if not_found else page_refs,
            ai_generated=True,
            has_relevant_context=not not_found,
            model_used=gen_res.model_used,
            used_fallback=gen_res.used_fallback,
            fallback_notice=gen_res.fallback_notice,
        )
    except GeminiServiceError as exc:
        pages_text = ", ".join(str(p) for p in page_refs)
        return QAResponse(
            question=clean_question,
            answer=(
                f"{exc.message}\n\n"
                f"Your retrieved document passages remain available below (Page(s): {pages_text})."
            ),
            retrieved_chunks=retrieved,
            page_references=page_refs,
            ai_generated=False,
            has_relevant_context=True,
            error_message=exc.message,
            error_category=exc.category,
            retryable=exc.retryable,
            model_used=exc.model,
        )
    except Exception as exc:
        category, msg, retryable, _ = classify_gemini_error(exc)
        pages_text = ", ".join(str(p) for p in page_refs)
        return QAResponse(
            question=clean_question,
            answer=(
                f"{msg}\n\n"
                f"Your retrieved document passages remain available below (Page(s): {pages_text})."
            ),
            retrieved_chunks=retrieved,
            page_references=page_refs,
            ai_generated=False,
            has_relevant_context=True,
            error_message=msg,
            error_category=category,
            retryable=retryable,
        )
