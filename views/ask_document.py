"""Ask Your Document page: TF-IDF retrieval + strictly grounded Gemini Q&A chat UI."""

from __future__ import annotations

import html
import streamlit as st

from modules.ai_service import get_ai_status
from modules.document_qa import answer_document_question
from modules.state import get_document_by_id, get_usable_documents, navigate_to
from modules.ui_theme import render_callout, render_empty_state, render_page_header

EXAMPLE_QUESTIONS = [
    "What is this document about?",
    "What are the main findings?",
    "Which important topics are discussed?",
    "Summarise the conclusion.",
    "What are the important dates mentioned?",
]


def _build_assistant_record(resp, question: str) -> dict:
    """Serialize a QAResponse into a session chat message preserving chunks and page refs."""
    return {
        "role": "assistant",
        "question": question,
        "content": resp.answer,
        "page_refs": resp.page_references,
        "chunks": [
            {
                "page_label": ch.page_label,
                "score": ch.score,
                "text": ch.text,
            }
            for ch in resp.retrieved_chunks
        ],
        "ai_generated": resp.ai_generated,
        "error_category": resp.error_category,
        "retryable": resp.retryable,
        "model_used": resp.model_used,
        "used_fallback": resp.used_fallback,
        "fallback_notice": resp.fallback_notice,
    }


def _ask_and_record(doc, question: str, replace_index: int | None = None) -> None:
    """Run grounded Q&A and append (or replace on Retry) the assistant message."""
    clean_q = question.strip()
    if not clean_q:
        return

    history = st.session_state["chat_history"].setdefault(doc.doc_id, [])
    if replace_index is None:
        history.append({"role": "user", "content": clean_q})

    with st.spinner("Retrieving relevant passages and generating a grounded answer (with automatic retry on temporary errors)..."):
        resp = answer_document_question(
            document_name=doc.filename,
            pages=doc.pages,
            question=clean_q,
            top_k=4,
        )

    record = _build_assistant_record(resp, clean_q)
    if replace_index is not None and 0 <= replace_index < len(history):
        # Preserve previous retrieved passages/page refs if a retry unexpectedly returns none.
        if not record["chunks"] and history[replace_index].get("chunks"):
            record["chunks"] = history[replace_index]["chunks"]
            record["page_refs"] = history[replace_index]["page_refs"]
        history[replace_index] = record
    else:
        history.append(record)


def render_ask_document() -> None:
    """Render the retrieval-grounded document Q&A chat interface."""
    render_page_header(
        "Ask Your Document",
        "Ask natural-language questions grounded strictly in your uploaded PDF using TF-IDF cosine retrieval and Gemini.",
    )

    usable_docs = get_usable_documents()
    if not usable_docs:
        render_empty_state(
            "No documents ready for Q&A",
            "Upload a readable PDF document first to start asking questions and inspecting page-referenced answers.",
        )
        c1, c2, c3 = st.columns([2, 1.3, 2])
        with c2:
            if st.button("Upload a PDF", type="primary", width='stretch'):
                navigate_to("Upload Documents")
        return

    doc_map = {d.doc_id: d for d in usable_docs}
    default_id = st.session_state.get("qa_doc_id") or st.session_state.get("selected_doc_id")
    if default_id not in doc_map:
        default_id = usable_docs[0].doc_id

    top_l, top_r = st.columns([3.2, 1.0], vertical_alignment="bottom")
    with top_l:
        active_id = st.selectbox(
            "Active document",
            options=list(doc_map.keys()),
            index=list(doc_map.keys()).index(default_id),
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count} pages)",
        )
        st.session_state["qa_doc_id"] = active_id
    with top_r:
        if st.button("Clear Chat", width='stretch'):
            st.session_state["chat_history"][active_id] = []
            st.rerun()

    doc = get_document_by_id(active_id)
    if doc is None:
        return

    ai_status = get_ai_status()
    if not ai_status["ready"]:
        render_callout(
            "Gemini API key is not configured. Questions will still run real TF-IDF chunk retrieval and show the exact matching passages with page references. Add GEMINI_API_KEY to .env to enable synthesized AI answers.",
            kind="warn",
        )

    # Suggested prompt chips arranged in two clean rows so text never truncates
    st.markdown('<div class="ds-card-title" style="margin-top:0.4rem;">Suggested Questions</div>', unsafe_allow_html=True)
    pending_question = None
    row1 = st.columns(3)
    for idx, (col, q_text) in enumerate(zip(row1, EXAMPLE_QUESTIONS[:3])):
        with col:
            if st.button(q_text, key=f"suggest_q_{idx}", width="stretch"):
                pending_question = q_text
    row2 = st.columns([1.25, 1.25, 1.0])
    for idx, (col, q_text) in enumerate(zip(row2[:2], EXAMPLE_QUESTIONS[3:]), start=3):
        with col:
            if st.button(q_text, key=f"suggest_q_{idx}", width="stretch"):
                pending_question = q_text

    # Question input form
    with st.form(key=f"qa_form_{doc.doc_id}", clear_on_submit=True):
        in_col, btn_col = st.columns([4.2, 1.0], vertical_alignment="bottom")
        with in_col:
            user_question = st.text_input(
                "Ask a question about this document",
                placeholder="e.g., What methodology was used, or what key dates are mentioned?",
            )
        with btn_col:
            ask_submitted = st.form_submit_button("Ask", type="primary", width='stretch')

    if pending_question:
        _ask_and_record(doc, pending_question)
        st.rerun()
    elif ask_submitted and user_question.strip():
        _ask_and_record(doc, user_question)
        st.rerun()

    # Conversation history
    history = st.session_state["chat_history"].get(doc.doc_id, [])
    st.markdown('<div class="ds-section-title">Conversation</div>', unsafe_allow_html=True)

    if not history:
        render_empty_state(
            f"Ask anything about {doc.filename}",
            "Type a question above or select one of the suggested prompts. Answers cite the exact source pages used.",
        )
        return

    for idx, msg in enumerate(history):
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div class="ds-msg-user">
                    <div class="ds-msg-meta">You</div>
                    {html.escape(msg["content"])}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            page_refs = msg.get("page_refs") or []
            ref_badge = (
                f" &nbsp;&middot;&nbsp; Sources: Page(s) {', '.join(str(p) for p in page_refs)}"
                if page_refs
                else ""
            )
            err_cat = msg.get("error_category") or ""
            if msg.get("ai_generated"):
                mode_label = f"Gemini Answer ({msg['model_used']})" if msg.get("model_used") else "Gemini Answer"
            elif err_cat in {"service_unavailable", "rate_limit"}:
                mode_label = "Gemini Temporarily Unavailable"
            elif err_cat == "quota_exceeded":
                mode_label = "Quota Exhausted"
            elif err_cat in {"invalid_api_key", "invalid_model"}:
                mode_label = "Configuration Issue"
            else:
                mode_label = "Retrieval Result"

            st.markdown(
                f'<div class="ds-msg-assistant">'
                f'<div class="ds-msg-meta">DocuSense AI &nbsp;&middot;&nbsp; {html.escape(mode_label)}{ref_badge}</div>'
                f'{html.escape(msg["content"]).replace(chr(10), "<br>")}'
                f'</div>',
                unsafe_allow_html=True,
            )

            if msg.get("used_fallback") and msg.get("fallback_notice"):
                render_callout(msg["fallback_notice"], kind="warn")
            elif err_cat in {"service_unavailable", "rate_limit", "quota_exceeded"}:
                # Subtle Retry button so users can regenerate without re-typing the question.
                retry_q = msg.get("question") or (
                    history[idx - 1]["content"] if idx > 0 and history[idx - 1].get("role") == "user" else ""
                )
                if retry_q:
                    r_col, _ = st.columns([1.15, 3.85])
                    with r_col:
                        if st.button("Retry Answer", key=f"retry_qa_{doc.doc_id}_{idx}", width="stretch"):
                            _ask_and_record(doc, retry_q, replace_index=idx)
                            st.rerun()
            elif err_cat and err_cat not in {"missing_api_key", "sdk_missing"}:
                retry_q = msg.get("question") or (
                    history[idx - 1]["content"] if idx > 0 and history[idx - 1].get("role") == "user" else ""
                )
                if retry_q and msg.get("retryable"):
                    r_col, _ = st.columns([1.15, 3.85])
                    with r_col:
                        if st.button("Retry Answer", key=f"retry_qa_{doc.doc_id}_{idx}", width="stretch"):
                            _ask_and_record(doc, retry_q, replace_index=idx)
                            st.rerun()

            chunks = msg.get("chunks") or []
            if chunks:
                with st.expander(f"View {len(chunks)} retrieved source passage(s)"):
                    for ch in chunks:
                        score_str = f"Relevance: {ch['score']:.2f}" if ch["score"] > 0 else "Context excerpt"
                        st.markdown(f"**{ch['page_label']}** — *{score_str}*")
                        st.markdown(
                            f"<div class='ds-callout' style='margin-top:4px; font-size:0.84rem;'>{html.escape(ch['text'][:650])}{'...' if len(ch['text']) > 650 else ''}</div>",
                            unsafe_allow_html=True,
                        )
