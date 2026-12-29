"""Document Analysis page: preprocessing, TF-IDF keywords, spaCy NER, Gemini summary & reports."""

from __future__ import annotations

import html
import plotly.express as px
import streamlit as st

from modules.ai_service import generate_document_summary, get_ai_status
from modules.entity_extractor import extract_entities, get_entity_category_label
from modules.keyword_extractor import extract_keywords
from modules.report_generator import generate_pdf_report, generate_txt_report
from modules.state import get_document_by_id, get_usable_documents, navigate_to
from modules.text_preprocessor import preprocess_text
from modules.ui_theme import (
    PALETTE,
    render_callout,
    render_chip_group,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    style_plotly_figure,
)


def _ensure_analysis_bucket(doc_id: str) -> dict:
    """Create or retrieve the analysis state dictionary for a document."""
    analyses = st.session_state["analyses"]
    if doc_id not in analyses:
        analyses[doc_id] = {
            "completed": False,
            "keywords_extracted": False,
            "entities_extracted": False,
            "preprocessing": None,
            "keywords_df": None,
            "entities_result": None,
            "ai_summary": None,
        }
    return analyses[doc_id]


def render_document_analysis() -> None:
    """Render the comprehensive NLP + Generative AI document analysis module."""
    render_page_header(
        "Document Analysis",
        "Inspect text preprocessing, TF-IDF keyword scores, spaCy named entities, Gemini AI summaries, and exportable reports.",
    )

    usable_docs = get_usable_documents()
    if not usable_docs:
        render_empty_state(
            "No readable documents available",
            "Upload and process a valid text-based PDF first to run keyword extraction, named entity recognition, and AI summarization.",
        )
        c1, c2, c3 = st.columns([2, 1.3, 2])
        with c2:
            if st.button("Go to Upload Documents", type="primary", width='stretch'):
                navigate_to("Upload Documents")
        return

    doc_map = {doc.doc_id: doc for doc in usable_docs}
    default_id = st.session_state.get("selected_doc_id")
    if default_id not in doc_map:
        default_id = usable_docs[0].doc_id
        st.session_state["selected_doc_id"] = default_id

    sel_col, topn_col, btn_col = st.columns([2.2, 0.95, 1.35], vertical_alignment="bottom")
    with sel_col:
        selected_id = st.selectbox(
            "Select document to analyse",
            options=list(doc_map.keys()),
            index=list(doc_map.keys()).index(default_id),
            format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count}p)",
        )
        st.session_state["selected_doc_id"] = selected_id
    with topn_col:
        top_n = st.selectbox("Top keywords", [10, 15, 20], index=0)
    with btn_col:
        run_nlp_clicked = st.button("Run Analysis", type="primary", width="stretch")

    doc = get_document_by_id(selected_id)
    if doc is None:
        return

    bucket = _ensure_analysis_bucket(doc.doc_id)

    if run_nlp_clicked or (bucket["preprocessing"] is None):
        with st.spinner("Running text preprocessing, TF-IDF extraction, and spaCy NER..."):
            prep = preprocess_text(doc.full_text)
            kw_df = extract_keywords(doc.full_text, top_n=top_n, ngram_range=(1, 2))
            ner_res = extract_entities(doc.full_text)

            bucket["preprocessing"] = prep
            bucket["keywords_df"] = kw_df
            bucket["keywords_extracted"] = not kw_df.empty
            bucket["entities_result"] = ner_res
            bucket["entities_extracted"] = bool(ner_res.available and ner_res.unique_entities > 0)
            bucket["completed"] = True
    elif bucket["keywords_df"] is not None and len(bucket["keywords_df"]) != top_n:
        # Refresh keywords immediately if user changes Top N dropdown.
        kw_df = extract_keywords(doc.full_text, top_n=top_n, ngram_range=(1, 2))
        bucket["keywords_df"] = kw_df
        bucket["keywords_extracted"] = not kw_df.empty

    prep = bucket["preprocessing"]
    kw_df = bucket["keywords_df"]
    ner_res = bucket["entities_result"]
    ai_summary = bucket["ai_summary"]

    # Document quick metrics row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Pages", str(doc.page_count), doc.file_size_label, "pages")
    with m2:
        render_kpi_card("Total Words", f"{doc.word_count:,}", f"{doc.char_count:,} characters", "doc")
    with m3:
        render_kpi_card("Clean Tokens", f"{prep.filtered_token_count:,}", f"{prep.unique_token_count:,} unique", "check")
    with m4:
        render_kpi_card("Stopwords Cut", f"{prep.removed_stopword_count:,}", "Noise removed", "spark")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    tab_kw, tab_ner, tab_ai, tab_prep, tab_export = st.tabs(
        [
            "Keywords",
            "Entities (NER)",
            "AI Summary",
            "Preprocessing",
            "Export",
        ]
    )

    # --- TAB 1: KEYWORDS ---
    with tab_kw:
        st.markdown('<div class="ds-section-title" style="margin-top:0.6rem;">Top Extracted Keywords & Keyphrases</div>', unsafe_allow_html=True)
        if kw_df is None or kw_df.empty:
            render_empty_state("No keywords extracted", "The document did not contain enough meaningful text tokens for TF-IDF scoring.")
        else:
            plot_df = kw_df.sort_values("score", ascending=True)
            fig = px.bar(
                plot_df,
                x="score",
                y="keyword",
                orientation="h",
                labels={"score": "TF-IDF Score", "keyword": ""},
                color_discrete_sequence=[PALETTE["accent"]],
            )
            fig.update_traces(
                hovertemplate="<b>%{y}</b><br>TF-IDF Score: %{x:.4f}<extra></extra>",
                marker_line_width=0,
            )
            style_plotly_figure(fig, height=max(320, len(plot_df) * 29), title="Keyword Importance (TF-IDF)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

            display_df = kw_df.copy()
            display_df.insert(0, "Rank", range(1, len(display_df) + 1))
            display_df = display_df.rename(
                columns={
                    "keyword": "Keyword / Phrase",
                    "score": "TF-IDF Score",
                    "frequency": "Count",
                    "normalized_score": "Relative %",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

    # --- TAB 2: NAMED ENTITY RECOGNITION ---
    with tab_ner:
        st.markdown('<div class="ds-section-title" style="margin-top:0.6rem;">Named Entity Recognition (spaCy)</div>', unsafe_allow_html=True)
        if not ner_res.available:
            render_callout(
                f"{ner_res.error_message} Non-NER features continue to work normally.",
                kind="warn",
            )
            st.markdown("**How to enable Named Entity Recognition on Windows:**")
            st.code(ner_res.install_hint or "python -m spacy download en_core_web_sm", language="bash")
            if st.button("Retry Loading spaCy Model", key=f"retry_spacy_{doc.doc_id}"):
                from modules.entity_extractor import reset_spacy_cache

                reset_spacy_cache()
                bucket["entities_result"] = extract_entities(doc.full_text)
                bucket["entities_extracted"] = bool(
                    bucket["entities_result"].available and bucket["entities_result"].unique_entities > 0
                )
                st.rerun()
        elif not ner_res.entities_by_label:
            render_empty_state(
                "No named entities detected",
                "spaCy ran successfully, but did not detect persons, organizations, locations, or dates in this text.",
            )
        else:
            st.caption(
                f"Model: `{ner_res.model_name}`  ·  {ner_res.unique_entities} unique entities  ·  "
                f"{ner_res.total_mentions} total mentions"
                + (" (first 100,000 characters scanned)" if ner_res.truncated else "")
            )
            labels = list(ner_res.entities_by_label.keys())
            cols = st.columns(2)
            for idx, label in enumerate(labels):
                items = ner_res.entities_by_label[label]
                heading = get_entity_category_label(label)
                chips_html = "".join(
                    f'<span class="ds-pill">{html.escape(str(it["text"]))} '
                    f'<span class="ds-pill-count">({it["count"]})</span></span>'
                    for it in items
                )
                with cols[idx % 2]:
                    st.markdown(
                        f"""
                        <div class="ds-card">
                            <div class="ds-card-title">{html.escape(heading)} <span class="ds-muted" style="font-weight:400;">({label})</span></div>
                            <div style="margin-top:4px;">{chips_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # --- TAB 3: GEMINI AI SUMMARIZATION ---
    with tab_ai:
        st.markdown('<div class="ds-section-title" style="margin-top:0.6rem;">Generative AI Summary (Gemini)</div>', unsafe_allow_html=True)
        ai_status = get_ai_status()

        if not ai_status["ready"]:
            if not ai_status["sdk_installed"]:
                render_callout(
                    "The 'google-genai' SDK is not installed. Run: pip install google-genai",
                    kind="warn",
                )
            else:
                render_callout(
                    "Gemini API key is not configured yet. Add GEMINI_API_KEY to your .env file "
                    "(or .streamlit/secrets.toml) and restart the app to enable AI summaries. "
                    "All TF-IDF, preprocessing, similarity, and visualization features work without a key.",
                    kind="warn",
                )
        else:
            if ai_summary and ai_summary.get("success"):
                btn_label = "Regenerate AI Summary"
            elif ai_summary and not ai_summary.get("success"):
                btn_label = "Retry AI Summary"
            else:
                btn_label = "Generate AI Summary"

            if st.button(btn_label, type="primary", key=f"gen_sum_{doc.doc_id}"):
                with st.spinner("Generating structured summaries with Gemini (with automatic retry on temporary errors)..."):
                    res = generate_document_summary(doc.filename, doc.full_text)
                    bucket["ai_summary"] = {
                        "success": res.success,
                        "executive_summary": res.executive_summary,
                        "detailed_summary": res.detailed_summary,
                        "key_points": res.key_points,
                        "main_findings": res.main_findings,
                        "important_takeaways": res.important_takeaways,
                        "model_used": res.model_used,
                        "primary_model": res.primary_model,
                        "used_fallback": res.used_fallback,
                        "fallback_notice": res.fallback_notice,
                        "chunk_count": res.chunk_count,
                        "error_message": res.error_message,
                        "error_category": res.error_category,
                        "retryable": res.retryable,
                    }
                    st.rerun()

        if ai_summary and not ai_summary.get("success"):
            err_cat = ai_summary.get("error_category", "")
            callout_kind = "warn" if err_cat in {"service_unavailable", "rate_limit", "quota_exceeded", "missing_api_key"} else "error"
            render_callout(ai_summary.get("error_message", "AI summary generation failed."), kind=callout_kind)
        elif ai_summary and ai_summary.get("success"):
            if ai_summary.get("used_fallback") and ai_summary.get("fallback_notice"):
                render_callout(ai_summary["fallback_notice"], kind="warn")
            st.caption(
                f"Generated with `{ai_summary.get('model_used', 'gemini')}`  ·  "
                f"Processed in {ai_summary.get('chunk_count', 1)} chunk(s)"
            )
            st.markdown(
                f'<div class="ds-card"><div class="ds-card-title">1. Executive Summary</div>'
                f'<p class="ds-card-text">{html.escape(ai_summary.get("executive_summary", ""))}</p></div>'
                f'<div class="ds-card"><div class="ds-card-title">2. Detailed Summary</div>'
                f'<p class="ds-card-text">{html.escape(ai_summary.get("detailed_summary", "")).replace(chr(10), "<br>")}</p></div>',
                unsafe_allow_html=True,
            )

            col_a, col_b, col_c = st.columns(3)
            for col, title, key in (
                (col_a, "3. Important Key Points", "key_points"),
                (col_b, "4. Main Findings", "main_findings"),
                (col_c, "5. Important Takeaways", "important_takeaways"),
            ):
                items = ai_summary.get(key) or []
                with col:
                    if items:
                        lis = "".join(f"<li style='margin-bottom:6px;'>{html.escape(item)}</li>" for item in items)
                        body = f"<ul style='padding-left:18px; margin:6px 0 0 0; font-size:0.88rem; line-height:1.5;'>{lis}</ul>"
                    else:
                        body = "<p class='ds-muted'>No items returned.</p>"
                    st.markdown(
                        f'<div class="ds-card" style="height:100%;"><div class="ds-card-title">{title}</div>{body}</div>',
                        unsafe_allow_html=True,
                    )
        elif ai_status["ready"]:
            render_empty_state(
                "Ready to summarize",
                "Click 'Generate AI Summary' above to produce an Executive Summary, Detailed Summary, Key Points, Main Findings, and Takeaways grounded strictly in this PDF.",
            )

    # --- TAB 4: TEXT PREPROCESSING ---
    with tab_prep:
        st.markdown('<div class="ds-section-title" style="margin-top:0.6rem;">NLP Text Preprocessing Pipeline</div>', unsafe_allow_html=True)
        info = prep.backend_info
        st.caption(
            f"Stopword source: {'NLTK English stopwords' if info['nltk_stopwords_loaded'] else 'Built-in English stopword list (download NLTK corpus for full set)'} "
            f"({info['stopword_count']} words)  ·  "
            f"Tokenizer: {'NLTK word_tokenize' if info['nltk_tokenizer_loaded'] else 'Regex word tokenizer fallback'}"
        )

        p1, p2 = st.columns(2)
        with p1:
            st.markdown('<div class="ds-card-title">Original Extracted Text (Sample)</div>', unsafe_allow_html=True)
            st.text_area(
                "Raw sample",
                value=doc.full_text[:2000],
                height=210,
                disabled=True,
                label_visibility="collapsed",
                key=f"raw_sample_{doc.doc_id}",
            )
        with p2:
            st.markdown('<div class="ds-card-title">Cleaned & Normalized Tokens (Sample)</div>', unsafe_allow_html=True)
            st.text_area(
                "Processed sample",
                value=prep.normalized_text[:2000],
                height=210,
                disabled=True,
                label_visibility="collapsed",
                key=f"norm_sample_{doc.doc_id}",
            )

        st.markdown('<div class="ds-card-title" style="margin-top:0.6rem;">Sample Filtered Tokens</div>', unsafe_allow_html=True)
        render_chip_group(prep.tokens_filtered[:30], variant="peach")

    # --- TAB 5: DOWNLOAD REPORTS ---
    with tab_export:
        st.markdown('<div class="ds-section-title" style="margin-top:0.6rem;">Export Analysis Report</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="ds-muted">Download a structured summary report containing document statistics, extracted keywords, named entities, AI summaries (if generated), and your latest comparison results (if applicable).</p>',
            unsafe_allow_html=True,
        )

        report_stats = {
            "page_count": doc.page_count,
            "file_size_label": doc.file_size_label,
            "uploaded_at": doc.uploaded_at,
            "word_count": doc.word_count,
            "char_count": doc.char_count,
            "filtered_tokens": prep.filtered_token_count,
            "unique_tokens": prep.unique_token_count,
        }
        entities_dict = ner_res.entities_by_label if (ner_res and ner_res.available) else None
        last_comp = st.session_state.get("last_comparison")
        include_comp = False
        if last_comp:
            include_comp = st.checkbox(
                f"Include latest document comparison ({last_comp['doc1_name']} vs. {last_comp['doc2_name']})",
                value=True,
            )

        comp_payload = last_comp if include_comp else None
        safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in doc.filename.rsplit(".", 1)[0])

        pdf_bytes = generate_pdf_report(
            document_name=doc.filename,
            stats=report_stats,
            keywords_df=kw_df,
            entities_by_label=entities_dict,
            ai_summary=ai_summary if (ai_summary and ai_summary.get("success")) else None,
            comparison=comp_payload,
        )
        txt_str = generate_txt_report(
            document_name=doc.filename,
            stats=report_stats,
            keywords_df=kw_df,
            entities_by_label=entities_dict,
            ai_summary=ai_summary if (ai_summary and ai_summary.get("success")) else None,
            comparison=comp_payload,
        )

        d1, d2, _ = st.columns([1.5, 1.5, 1.8])
        with d1:
            st.download_button(
                label="Download PDF",
                data=pdf_bytes,
                file_name=f"DocuSense_{safe_stem}_report.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        with d2:
            st.download_button(
                label="Download TXT",
                data=txt_str.encode("utf-8"),
                file_name=f"DocuSense_{safe_stem}_report.txt",
                mime="text/plain",
                width="stretch",
            )
