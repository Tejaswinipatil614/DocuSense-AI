"""Session state management and real-time KPI statistics calculation."""

from __future__ import annotations

from typing import Dict, List, Optional
import streamlit as st

from modules.pdf_processor import ProcessedDocument

NAV_PAGES = [
    "Dashboard",
    "Upload Documents",
    "Document Analysis",
    "Ask Your Document",
    "Compare Documents",
    "Analytics",
    "About Project",
]


def init_session_state() -> None:
    """Initialize all session keys with clean empty defaults (all counts start at 0)."""
    defaults = {
        "current_page": "Dashboard",
        "documents": {},          # doc_id -> ProcessedDocument
        "analyses": {},           # doc_id -> dict (preprocessing, keywords_df, entities, ai_summary)
        "chat_history": {},       # doc_id -> list of dicts {role, content, page_refs, chunks, ai_generated}
        "comparisons": [],        # list of ComparisonResult dicts recorded in session
        "last_comparison": None,  # latest ComparisonResult dict
        "selected_doc_id": None,  # active document id across pages
        "qa_doc_id": None,        # active document id on Q&A page
        "insights_count": 0,      # incremented only by actual generated insights
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def navigate_to(page_name: str) -> None:
    """Switch the active page and trigger a clean rerun."""
    if page_name in NAV_PAGES:
        st.session_state["current_page"] = page_name
        st.rerun()


def add_document(doc: ProcessedDocument) -> bool:
    """Store a processed document in session state.

    Returns True if newly added, False if an identical doc_id already existed.
    """
    docs: Dict[str, ProcessedDocument] = st.session_state["documents"]
    if doc.doc_id in docs:
        return False
    docs[doc.doc_id] = doc
    if doc.is_usable and not st.session_state.get("selected_doc_id"):
        st.session_state["selected_doc_id"] = doc.doc_id
        st.session_state["qa_doc_id"] = doc.doc_id
    return True


def remove_document(doc_id: str) -> None:
    """Remove a document and all dependent analysis/chat records cleanly."""
    st.session_state["documents"].pop(doc_id, None)
    st.session_state["analyses"].pop(doc_id, None)
    st.session_state["chat_history"].pop(doc_id, None)

    remaining_usable = get_usable_documents()
    fallback_id = remaining_usable[0].doc_id if remaining_usable else None

    if st.session_state.get("selected_doc_id") == doc_id:
        st.session_state["selected_doc_id"] = fallback_id
    if st.session_state.get("qa_doc_id") == doc_id:
        st.session_state["qa_doc_id"] = fallback_id


def get_all_documents() -> List[ProcessedDocument]:
    """Return all uploaded documents (including ones with errors/OCR warnings)."""
    return list(st.session_state["documents"].values())


def get_usable_documents() -> List[ProcessedDocument]:
    """Return only successfully extracted, readable PDF documents."""
    return [doc for doc in st.session_state["documents"].values() if doc.is_usable]


def get_document_by_id(doc_id: Optional[str]) -> Optional[ProcessedDocument]:
    """Look up a stored ProcessedDocument by id."""
    if not doc_id:
        return None
    return st.session_state["documents"].get(doc_id)


def compute_dashboard_stats() -> Dict[str, int]:
    """Compute strictly real KPI metrics from actual session state activity."""
    all_docs = get_all_documents()
    usable_docs = [d for d in all_docs if d.is_usable]
    analyses = st.session_state["analyses"]

    total_documents = len(usable_docs)
    total_pages = sum(doc.page_count for doc in usable_docs)
    documents_analysed = sum(
        1
        for doc_id, data in analyses.items()
        if doc_id in st.session_state["documents"] and data.get("completed")
    )

    # Count genuine generated insights across analyses, Q&A answers, and comparisons.
    insights = 0
    for doc_id, data in analyses.items():
        if doc_id not in st.session_state["documents"]:
            continue
        if data.get("keywords_extracted"):
            insights += 1
        if data.get("entities_extracted"):
            insights += 1
        if data.get("ai_summary") and data["ai_summary"].get("success"):
            insights += 1

    for doc_id, messages in st.session_state["chat_history"].items():
        if doc_id not in st.session_state["documents"]:
            continue
        insights += sum(1 for m in messages if m.get("role") == "assistant")

    insights += len(st.session_state["comparisons"])

    return {
        "total_documents": total_documents,
        "total_pages": total_pages,
        "documents_analysed": documents_analysed,
        "insights_generated": insights,
    }
