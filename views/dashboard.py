"""Dashboard landing page with real-time statistics, recent documents, and quick access."""

from __future__ import annotations

import html
import streamlit as st

from modules.state import (
    compute_dashboard_stats,
    get_all_documents,
    navigate_to,
)
from modules.ui_theme import (
    render_empty_state,
    render_kpi_card,
    render_status_badge,
)


def render_dashboard() -> None:
    """Render the DocuSense AI Dashboard landing page."""
    # Clean full-width hero banner with inline action buttons below subtitle
    st.markdown(
        '<div class="ds-hero" style="margin-bottom:0.85rem;">'
        '<span class="ds-hero-badge">Intelligent Document Workspace</span>'
        '<h1>Welcome to DocuSense AI</h1>'
        '<p>Transform your PDF documents into valuable insights with intelligent document analysis.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    h_btn1, h_btn2, _ = st.columns([1.3, 1.3, 2.8])
    with h_btn1:
        if st.button("Upload Document", type="primary", width="stretch", key="hero_upload_btn"):
            navigate_to("Upload Documents")
    with h_btn2:
        if st.button("View Analytics", width="stretch", key="hero_analytics_btn"):
            navigate_to("Analytics")

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Real-time KPI cards (always starting at 0 with zero fabricated numbers)
    stats = compute_dashboard_stats()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Documents",
            str(stats["total_documents"]),
            "Valid PDFs ready",
            "doc",
        )
    with k2:
        render_kpi_card(
            "Pages Processed",
            str(stats["total_pages"]),
            "Total extracted pages",
            "pages",
        )
    with k3:
        render_kpi_card(
            "Documents Analysed",
            str(stats["documents_analysed"]),
            "NLP or AI completed",
            "check",
        )
    with k4:
        render_kpi_card(
            "Insights Generated",
            str(stats["insights_generated"]),
            "Keywords, NER, Q&A, diffs",
            "spark",
        )

    # Recent Documents section
    st.markdown('<div class="ds-section-title">Recent Documents</div>', unsafe_allow_html=True)
    all_docs = get_all_documents()

    if not all_docs:
        render_empty_state(
            "No documents uploaded yet",
            "Upload one or more PDF files to extract text, discover keywords and named entities, generate Gemini summaries, and ask grounded questions.",
        )
        c_left, c_mid, c_right = st.columns([1.8, 1.5, 1.8])
        with c_mid:
            if st.button("Upload Your First PDF", type="primary", width="stretch", key="empty_upload_btn"):
                navigate_to("Upload Documents")
    else:
        rows_html = []
        analyses = st.session_state["analyses"]
        for doc in reversed(all_docs[-8:]):
            if doc.is_usable and analyses.get(doc.doc_id, {}).get("completed"):
                badge = render_status_badge("analysed")
            else:
                badge = render_status_badge(doc.status)

            # Single-line HTML avoids Markdown treating indented tags as code blocks.
            rows_html.append(
                f'<tr>'
                f'<td style="font-weight:500;">{html.escape(doc.filename)}</td>'
                f'<td>{doc.page_count}</td>'
                f'<td>{html.escape(doc.file_size_label)}</td>'
                f'<td>{html.escape(doc.uploaded_at)}</td>'
                f'<td>{badge}</td>'
                f'</tr>'
            )

        table_html = (
            '<div class="ds-table-wrap">'
            '<table class="ds-table">'
            '<thead><tr>'
            '<th>Document Name</th>'
            '<th>Pages</th>'
            '<th>Size</th>'
            '<th>Upload Date</th>'
            '<th>Status</th>'
            '</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody>'
            '</table>'
            '</div>'
        )
        st.markdown(table_html, unsafe_allow_html=True)

    # Quick Access shortcuts
    st.markdown('<div class="ds-section-title">Quick Access</div>', unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4)

    shortcuts = [
        (q1, "Upload PDFs", "Add PDF files with validation & extraction.", "Upload", "qa_upload", "Upload Documents"),
        (q2, "Analyse PDF", "Keywords, spaCy NER & AI summaries.", "Analyse", "qa_analyse", "Document Analysis"),
        (q3, "Ask Questions", "Grounded Q&A with page citations.", "Ask Q&A", "qa_ask", "Ask Your Document"),
        (q4, "Compare PDFs", "Cosine similarity & keyword overlap.", "Compare", "qa_compare", "Compare Documents"),
    ]

    for col, title, desc, btn_text, key, target in shortcuts:
        with col:
            st.markdown(
                f'<div class="ds-card" style="min-height:98px; margin-bottom:0.45rem;">'
                f'<div class="ds-card-title">{html.escape(title)}</div>'
                f'<p class="ds-muted" style="margin:0; line-height:1.45;">{html.escape(desc)}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button(btn_text, key=key, width="stretch"):
                navigate_to(target)
