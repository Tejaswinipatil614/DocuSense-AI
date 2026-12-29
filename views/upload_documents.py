"""Upload Documents page with multi-PDF validation, extraction, and removal."""

from __future__ import annotations

import html
import streamlit as st

from modules.pdf_processor import (
    MAX_FILE_SIZE_MB,
    process_pdf_bytes,
)
from modules.state import (
    add_document,
    get_all_documents,
    navigate_to,
    remove_document,
)
from modules.ui_theme import (
    render_callout,
    render_empty_state,
    render_page_header,
    render_status_badge,
)


def render_upload_documents() -> None:
    """Render the multi-PDF upload and document management page."""
    render_page_header(
        "Upload Documents",
        f"Upload one or more PDF files (max {MAX_FILE_SIZE_MB} MB each). Text is extracted page by page using PyMuPDF.",
    )

    uploaded_files = st.file_uploader(
        "Drag and drop PDF files here, or browse from your computer",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Only PDF documents are accepted. Maximum file size: {MAX_FILE_SIZE_MB} MB per file.",
    )

    if uploaded_files:
        process_btn_col, _ = st.columns([1.6, 3.0])
        with process_btn_col:
            process_clicked = st.button("Process PDFs", type="primary", width="stretch")

        if process_clicked:
            added_count = 0
            skipped_count = 0
            issue_messages = []

            progress_bar = st.progress(0, text="Starting PDF text extraction...")
            for idx, uploaded in enumerate(uploaded_files, start=1):
                progress_bar.progress(
                    idx / len(uploaded_files),
                    text=f"Processing {uploaded.name} ({idx}/{len(uploaded_files)})...",
                )
                file_bytes = uploaded.getvalue()
                doc = process_pdf_bytes(filename=uploaded.name, file_bytes=file_bytes)
                is_new = add_document(doc)
                if is_new:
                    if doc.is_usable:
                        added_count += 1
                    else:
                        issue_messages.append((doc.filename, doc.status, doc.error_message or "Unable to extract text."))
                else:
                    skipped_count += 1

            progress_bar.empty()

            if added_count > 0:
                st.success(f"Successfully processed {added_count} PDF document(s).")
            if skipped_count > 0:
                st.info(f"Skipped {skipped_count} duplicate file(s) already in your workspace.")
            for fname, status, msg in issue_messages:
                if status == "ocr_required":
                    st.warning(f"**OCR Required — {fname}:** {msg}")
                else:
                    st.error(f"**Could not process {fname}:** {msg}")

    st.markdown('<div class="ds-section-title">Uploaded Library</div>', unsafe_allow_html=True)
    all_docs = get_all_documents()

    if not all_docs:
        render_empty_state(
            "Your library is empty",
            "Upload PDF files above and click 'Process PDFs'. Ready-to-test sample PDFs are also included in the project's sample_data/ folder.",
        )
        return

    analyses = st.session_state["analyses"]
    for doc in all_docs:
        is_analysed = doc.is_usable and bool(analyses.get(doc.doc_id, {}).get("completed"))
        badge_html = render_status_badge("analysed" if is_analysed else doc.status)

        st.markdown(
            f'<div class="ds-card" style="padding:1rem 1.2rem; margin-bottom:0.45rem;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">'
            f'<div>'
            f'<div style="font-weight:600; font-size:0.95rem; color:#49363D;">{html.escape(doc.filename)}</div>'
            f'<div class="ds-muted" style="margin-top:3px;">'
            f'Size: {html.escape(doc.file_size_label)} &nbsp;&middot;&nbsp; '
            f'Pages: {doc.page_count} &nbsp;&middot;&nbsp; '
            f'Characters: {doc.char_count:,} &nbsp;&middot;&nbsp; '
            f'Words: {doc.word_count:,} &nbsp;&middot;&nbsp; '
            f'Uploaded: {html.escape(doc.uploaded_at)}'
            f'</div>'
            f'</div>'
            f'<div>{badge_html}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not doc.is_usable and doc.error_message:
            kind = "warn" if doc.status in {"ocr_required", "empty"} else "error"
            render_callout(doc.error_message, kind=kind)

        a_col1, a_col2, a_col3, _ = st.columns([1.15, 1.15, 1.05, 2.15])
        with a_col1:
            if doc.is_usable:
                if st.button("Analyse", key=f"go_analyse_{doc.doc_id}", width="stretch"):
                    st.session_state["selected_doc_id"] = doc.doc_id
                    navigate_to("Document Analysis")
        with a_col2:
            if doc.is_usable:
                if st.button("Ask Q&A", key=f"go_ask_{doc.doc_id}", width="stretch"):
                    st.session_state["qa_doc_id"] = doc.doc_id
                    navigate_to("Ask Your Document")
        with a_col3:
            if st.button("Remove", key=f"rm_{doc.doc_id}", width="stretch"):
                remove_document(doc.doc_id)
                st.rerun()

        if doc.is_usable:
            with st.expander(f"Preview extracted text — {doc.filename}"):
                page_nums = [p.page_number for p in doc.pages]
                chosen_page = st.selectbox(
                    "Inspect page",
                    page_nums,
                    key=f"preview_pg_{doc.doc_id}",
                )
                page_obj = doc.pages[chosen_page - 1]
                st.caption(
                    f"Page {page_obj.page_number}: {page_obj.char_count:,} characters, "
                    f"{page_obj.word_count:,} words, {page_obj.image_count} image(s)"
                )
                st.text_area(
                    "Extracted text",
                    value=page_obj.text or "(No text found on this page.)",
                    height=170,
                    disabled=True,
                    key=f"preview_txt_{doc.doc_id}_{chosen_page}",
                    label_visibility="collapsed",
                )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
