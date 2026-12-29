"""Compare Documents page: TF-IDF cosine similarity, keyword overlap, charts & AI summary."""

from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

from modules.ai_service import generate_comparison_summary_detailed, get_ai_status
from modules.document_similarity import compare_documents
from modules.pdf_processor import process_pdf_bytes
from modules.report_generator import generate_pdf_report, generate_txt_report
from modules.state import add_document, get_usable_documents
from modules.ui_theme import (
    PALETTE,
    render_callout,
    render_chip_card,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    short_label,
    style_plotly_figure,
)


def _pick_or_upload(label: str, key_prefix: str, usable_docs: list):
    """Allow user to either select an already-uploaded PDF or upload a new one inline."""
    options = ["Upload a new PDF"] + [f"{d.filename} ({d.page_count}p)" for d in usable_docs]
    default_idx = 1 if (usable_docs and key_prefix == "doc1") else (2 if len(usable_docs) >= 2 and key_prefix == "doc2" else 0)

    choice = st.selectbox(label, options, index=default_idx, key=f"{key_prefix}_choice")
    if choice == "Upload a new PDF":
        uploaded = st.file_uploader(
            f"Upload PDF for {label}",
            type=["pdf"],
            key=f"{key_prefix}_uploader",
        )
        if uploaded is not None:
            proc = process_pdf_bytes(uploaded.name, uploaded.getvalue())
            if not proc.is_usable:
                st.error(proc.error_message or f"Could not read {uploaded.name}.")
                return None
            add_document(proc)
            return proc
        return None
    idx = options.index(choice) - 1
    return usable_docs[idx]


def render_compare_documents() -> None:
    """Render side-by-side comparison of two PDF documents."""
    render_page_header(
        "Compare Documents",
        "Compare two PDF documents using TF-IDF cosine similarity, vocabulary overlap, keyword divergence, and Gemini AI explanations.",
    )

    usable_docs = get_usable_documents()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="ds-card-title">Document A</div>', unsafe_allow_html=True)
        doc1 = _pick_or_upload("Select or upload Document A", "doc1", usable_docs)
    with c2:
        st.markdown('<div class="ds-card-title">Document B</div>', unsafe_allow_html=True)
        doc2 = _pick_or_upload("Select or upload Document B", "doc2", usable_docs)

    btn_col, _ = st.columns([1.6, 2.8])
    with btn_col:
        compare_clicked = st.button("Compare PDFs", type="primary", width="stretch")

    if compare_clicked:
        if not doc1 or not doc2:
            st.warning("Please select or upload both Document A and Document B before comparing.")
        else:
            with st.spinner("Computing TF-IDF vectors, cosine similarity, and keyword overlap..."):
                result = compare_documents(
                    doc1_name=doc1.filename,
                    doc1_text=doc1.full_text,
                    doc1_pages=doc1.page_count,
                    doc2_name=doc2.filename,
                    doc2_text=doc2.full_text,
                    doc2_pages=doc2.page_count,
                )

                ai_res = None
                if get_ai_status()["ready"]:
                    with st.spinner("Generating AI comparison narrative with Gemini (with automatic retry on temporary errors)..."):
                        ai_res = generate_comparison_summary_detailed(
                            doc1_name=result.doc1_name,
                            doc1_text=doc1.full_text,
                            doc2_name=result.doc2_name,
                            doc2_text=doc2.full_text,
                            similarity_percentage=result.similarity_percentage,
                            common_keywords=result.common_keywords,
                            unique_doc1=result.unique_doc1_keywords,
                            unique_doc2=result.unique_doc2_keywords,
                        )
                    ai_ok = ai_res.success
                    ai_text = ai_res.summary if ai_res.success else ai_res.error_message
                    err_cat = ai_res.error_category
                    used_fb = ai_res.used_fallback
                    fb_notice = ai_res.fallback_notice
                    model_used = ai_res.model_used
                    retryable = ai_res.retryable
                else:
                    ai_ok = False
                    ai_text = (
                        "Gemini API key is not configured. Quantitative TF-IDF similarity and keyword "
                        "comparisons are displayed below. Add GEMINI_API_KEY to .env for an AI narrative."
                    )
                    err_cat = "missing_api_key"
                    used_fb = False
                    fb_notice = ""
                    model_used = ""
                    retryable = False

                comp_record = {
                    "doc1_id": doc1.doc_id,
                    "doc2_id": doc2.doc_id,
                    "doc1_name": result.doc1_name,
                    "doc2_name": result.doc2_name,
                    "similarity_score": result.similarity_score,
                    "similarity_percentage": result.similarity_percentage,
                    "vocabulary_jaccard": result.vocabulary_jaccard,
                    "common_keywords": result.common_keywords,
                    "unique_doc1_keywords": result.unique_doc1_keywords,
                    "unique_doc2_keywords": result.unique_doc2_keywords,
                    "doc1_stats": result.doc1_stats,
                    "doc2_stats": result.doc2_stats,
                    "keyword_overlap_records": result.keyword_overlap_df.to_dict("records")
                    if not result.keyword_overlap_df.empty
                    else [],
                    "ai_available": ai_ok,
                    "ai_comparison_summary": ai_text if ai_ok else "",
                    "ai_note": "" if ai_ok else ai_text,
                    "ai_error_category": err_cat,
                    "ai_model_used": model_used,
                    "ai_used_fallback": used_fb,
                    "ai_fallback_notice": fb_notice,
                    "ai_retryable": retryable,
                }
                st.session_state["last_comparison"] = comp_record
                st.session_state["comparisons"].append(comp_record)

    comp = st.session_state.get("last_comparison")
    if not comp:
        render_empty_state(
            "Ready to compare two PDFs",
            "Choose two uploaded documents (or upload new ones above) and click 'Compare Documents' to see similarity scores, shared concepts, and unique keywords.",
        )
        return

    st.markdown('<div class="ds-section-title">Similarity Overview</div>', unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card(
            "Cosine Similarity",
            f"{comp['similarity_percentage']:.1f}%",
            "TF-IDF overlap",
            "spark",
        )
    with s2:
        render_kpi_card(
            "Vocab Overlap",
            f"{comp['vocabulary_jaccard']:.1f}%",
            "Jaccard score",
            "check",
        )
    with s3:
        render_kpi_card(
            "Common Terms",
            str(len(comp["common_keywords"])),
            "Shared keywords",
            "doc",
        )
    with s4:
        page_diff = abs(comp["doc1_stats"]["pages"] - comp["doc2_stats"]["pages"])
        render_kpi_card(
            "Page Diff",
            f"{page_diff} pg",
            f"{comp['doc1_stats']['pages']} vs {comp['doc2_stats']['pages']} pages",
            "pages",
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Charts row: Similarity gauge + Document length comparison
    label_a = short_label(comp["doc1_name"], 20)
    label_b = short_label(comp["doc2_name"], 20)

    g_col, b_col = st.columns([1.0, 1.35])
    with g_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=comp["similarity_percentage"],
                number={"suffix": "%", "font": {"size": 28, "color": PALETTE["text_main"], "family": "Inter"}},
                title={"text": "Similarity Score", "font": {"size": 13, "color": PALETTE["text_muted"]}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": PALETTE["text_muted"], "tickfont": {"size": 10}},
                    "bar": {"color": PALETTE["accent"]},
                    "bgcolor": PALETTE["bg_sidebar"],
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": "#FBF1EE"},
                        {"range": [35, 70], "color": PALETTE["peach"]},
                        {"range": [70, 100], "color": PALETTE["blush"]},
                    ],
                },
            )
        )
        gauge.update_layout(
            paper_bgcolor=PALETTE["bg_card"],
            font=dict(family="Inter, sans-serif", color=PALETTE["text_main"]),
            height=300,
            margin=dict(l=34, r=34, t=54, b=24),
        )
        st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})

    with b_col:
        bar_fig = go.Figure()
        bar_fig.add_trace(
            go.Bar(
                name=label_a,
                x=["Words", "Filtered Tokens", "Unique Tokens"],
                y=[comp["doc1_stats"]["words"], comp["doc1_stats"]["filtered_tokens"], comp["doc1_stats"]["unique_tokens"]],
                marker_color=PALETTE["accent"],
            )
        )
        bar_fig.add_trace(
            go.Bar(
                name=label_b,
                x=["Words", "Filtered Tokens", "Unique Tokens"],
                y=[comp["doc2_stats"]["words"], comp["doc2_stats"]["filtered_tokens"], comp["doc2_stats"]["unique_tokens"]],
                marker_color="#E8B9B0",
            )
        )
        bar_fig.update_layout(barmode="group")
        style_plotly_figure(bar_fig, height=300, title="Length & Vocabulary", bottom_legend=True)
        st.plotly_chart(bar_fig, width="stretch", config={"displayModeBar": False})

    # Keyword overlap grouped chart
    overlap_records = comp.get("keyword_overlap_records") or []
    if overlap_records:
        import pandas as pd

        ov_df = pd.DataFrame(overlap_records)
        kw_fig = go.Figure()
        kw_fig.add_trace(
            go.Bar(name=label_a, x=ov_df["keyword"], y=ov_df["doc1_score"], marker_color=PALETTE["accent"])
        )
        kw_fig.add_trace(
            go.Bar(name=label_b, x=ov_df["keyword"], y=ov_df["doc2_score"], marker_color="#E8B9B0")
        )
        kw_fig.update_layout(barmode="group")
        style_plotly_figure(kw_fig, height=340, title="Key Term TF-IDF Comparison", bottom_legend=True)
        st.plotly_chart(kw_fig, width="stretch", config={"displayModeBar": False})

    # Common & Unique Keyword Cards (self-contained HTML cards so pills stay inside)
    st.markdown('<div class="ds-section-title">Keyword Overlap & Differences</div>', unsafe_allow_html=True)
    kc1, kc2, kc3 = st.columns(3)
    with kc1:
        render_chip_card("Common Keywords", comp["common_keywords"], variant="rose")
    with kc2:
        render_chip_card(f"Unique: {label_a}", comp["unique_doc1_keywords"], variant="peach")
    with kc3:
        render_chip_card(f"Unique: {label_b}", comp["unique_doc2_keywords"], variant="default")

    # AI Comparison Narrative
    st.markdown('<div class="ds-section-title">AI Comparison Explanation</div>', unsafe_allow_html=True)
    if comp.get("ai_available") and comp.get("ai_comparison_summary"):
        if comp.get("ai_used_fallback") and comp.get("ai_fallback_notice"):
            render_callout(comp["ai_fallback_notice"], kind="warn")
        if comp.get("ai_model_used"):
            st.caption(f"Generated with `{comp['ai_model_used']}`")
        st.markdown(
            f'<div class="ds-card">'
            f'<p class="ds-card-text">{html.escape(comp["ai_comparison_summary"]).replace(chr(10), "<br>")}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        err_cat = comp.get("ai_error_category", "missing_api_key")
        callout_kind = "warn" if err_cat in {"service_unavailable", "rate_limit", "quota_exceeded", "missing_api_key"} else "error"
        render_callout(comp.get("ai_note") or "Configure GEMINI_API_KEY to enable AI comparison summaries.", kind=callout_kind)

        # Allow retrying ONLY the AI narrative without losing computed similarity metrics/charts.
        if get_ai_status()["ready"] and err_cat not in {"missing_api_key", "sdk_missing"}:
            d1_obj = st.session_state["documents"].get(comp.get("doc1_id"))
            d2_obj = st.session_state["documents"].get(comp.get("doc2_id"))
            if d1_obj and d2_obj:
                rc1, _ = st.columns([1.45, 3.0])
                with rc1:
                    if st.button("Retry AI Comparison", key="retry_ai_comp_btn", width="stretch"):
                        with st.spinner("Retrying AI comparison narrative with Gemini..."):
                            retry_res = generate_comparison_summary_detailed(
                                doc1_name=comp["doc1_name"],
                                doc1_text=d1_obj.full_text,
                                doc2_name=comp["doc2_name"],
                                doc2_text=d2_obj.full_text,
                                similarity_percentage=comp["similarity_percentage"],
                                common_keywords=comp["common_keywords"],
                                unique_doc1=comp["unique_doc1_keywords"],
                                unique_doc2=comp["unique_doc2_keywords"],
                            )
                        comp["ai_available"] = retry_res.success
                        comp["ai_comparison_summary"] = retry_res.summary if retry_res.success else ""
                        comp["ai_note"] = "" if retry_res.success else retry_res.error_message
                        comp["ai_error_category"] = retry_res.error_category
                        comp["ai_model_used"] = retry_res.model_used
                        comp["ai_used_fallback"] = retry_res.used_fallback
                        comp["ai_fallback_notice"] = retry_res.fallback_notice
                        comp["ai_retryable"] = retry_res.retryable
                        st.session_state["last_comparison"] = comp
                        st.rerun()

    # Export comparison report
    comp_stats = {
        "page_count": f"{comp['doc1_stats']['pages']} / {comp['doc2_stats']['pages']}",
        "file_size_label": "Comparison",
        "uploaded_at": "Session comparison",
        "word_count": comp["doc1_stats"]["words"] + comp["doc2_stats"]["words"],
        "char_count": comp["doc1_stats"]["characters"] + comp["doc2_stats"]["characters"],
        "filtered_tokens": comp["doc1_stats"]["filtered_tokens"] + comp["doc2_stats"]["filtered_tokens"],
        "unique_tokens": comp["doc1_stats"]["unique_tokens"] + comp["doc2_stats"]["unique_tokens"],
    }
    pdf_bytes = generate_pdf_report(
        document_name=f"{comp['doc1_name']} vs {comp['doc2_name']}",
        stats=comp_stats,
        comparison=comp,
    )
    txt_bytes = generate_txt_report(
        document_name=f"{comp['doc1_name']} vs {comp['doc2_name']}",
        stats=comp_stats,
        comparison=comp,
    ).encode("utf-8")

    e1, e2, _ = st.columns([1.5, 1.5, 1.8])
    with e1:
        st.download_button(
            "Export PDF",
            data=pdf_bytes,
            file_name="DocuSense_Comparison_Report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with e2:
        st.download_button(
            "Export TXT",
            data=txt_bytes,
            file_name="DocuSense_Comparison_Report.txt",
            mime="text/plain",
            width="stretch",
        )
