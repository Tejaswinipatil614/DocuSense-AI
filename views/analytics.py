"""Interactive Plotly Analytics Dashboard powered exclusively by uploaded PDFs."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.document_similarity import compute_similarity_matrix
from modules.keyword_extractor import extract_keywords, extract_term_frequencies
from modules.state import get_usable_documents, navigate_to
from modules.text_preprocessor import preprocess_text
from modules.topic_analyzer import analyze_topics
from modules.ui_theme import (
    CHART_COLORS,
    PALETTE,
    render_chip_card,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    short_label,
    style_plotly_figure,
)


def render_analytics() -> None:
    """Render document analytics, keyword distributions, similarity heatmaps, and topic modeling."""
    render_page_header(
        "Analytics",
        "Interactive visualizations built strictly from your uploaded PDF documents and real NLP outputs.",
    )

    usable_docs = get_usable_documents()
    if not usable_docs:
        render_empty_state(
            "Insufficient data for analytics",
            "Upload at least one readable PDF document to view length comparisons, keyword frequencies, word distributions, and topic modeling.",
        )
        c1, c2, c3 = st.columns([1.8, 1.5, 1.8])
        with c2:
            if st.button("Upload Documents", type="primary", width="stretch"):
                navigate_to("Upload Documents")
        return

    # Build real summary statistics DataFrame
    stats_rows = []
    page_rows = []
    for doc in usable_docs:
        prep = preprocess_text(doc.full_text)
        label = short_label(doc.filename, 18)
        stats_rows.append(
            {
                "Document": doc.filename,
                "Short Name": label,
                "Pages": doc.page_count,
                "Words": doc.word_count,
                "Characters": doc.char_count,
                "Clean Tokens": prep.filtered_token_count,
                "Unique Tokens": prep.unique_token_count,
                "Avg Words / Page": round(doc.word_count / max(doc.page_count, 1), 1),
            }
        )
        for pg in doc.pages:
            page_rows.append(
                {
                    "Document": label,
                    "Page Number": pg.page_number,
                    "Words": pg.word_count,
                }
            )

    stats_df = pd.DataFrame(stats_rows)
    pages_df = pd.DataFrame(page_rows)

    # Top KPI strip
    total_words = int(stats_df["Words"].sum())
    total_pages = int(stats_df["Pages"].sum())
    avg_words = round(total_words / max(len(usable_docs), 1))
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active PDFs", str(len(usable_docs)), "Readable indexed", "doc")
    with k2:
        render_kpi_card("Total Pages", str(total_pages), "Across all PDFs", "pages")
    with k3:
        render_kpi_card("Total Words", f"{total_words:,}", f"Avg {avg_words:,} / doc", "spark")
    with k4:
        render_kpi_card("Comparisons", str(len(st.session_state["comparisons"])), "Run this session", "compare")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Row 1: Document length comparison & pages per document
    c1, c2 = st.columns(2)
    with c1:
        fig_len = px.bar(
            stats_df,
            x="Short Name",
            y="Words",
            text="Words",
            hover_data={"Document": True, "Short Name": False},
            color_discrete_sequence=[PALETTE["accent"]],
            labels={"Words": "Word Count", "Short Name": ""},
        )
        max_w = float(stats_df["Words"].max()) if not stats_df.empty else 10
        fig_len.update_traces(texttemplate="%{text:,}", textposition="outside", marker_line_width=0, cliponaxis=False)
        fig_len.update_yaxes(range=[0, max_w * 1.24])
        style_plotly_figure(fig_len, height=330, title="Words per Document")
        st.plotly_chart(fig_len, width="stretch", config={"displayModeBar": False})

    with c2:
        fig_pg = px.bar(
            stats_df,
            x="Short Name",
            y="Pages",
            text="Pages",
            hover_data={"Document": True, "Short Name": False},
            color_discrete_sequence=["#E3A5A0"],
            labels={"Pages": "Pages", "Short Name": ""},
        )
        max_p = float(stats_df["Pages"].max()) if not stats_df.empty else 5
        fig_pg.update_traces(textposition="outside", marker_line_width=0, cliponaxis=False)
        fig_pg.update_yaxes(range=[0, max_p * 1.28])
        style_plotly_figure(fig_pg, height=330, title="Pages per Document")
        st.plotly_chart(fig_pg, width="stretch", config={"displayModeBar": False})

    # Row 2: Top keyword frequency & TF-IDF importance across corpus
    combined_text = "\n\n".join(doc.full_text for doc in usable_docs)
    freq_df = extract_term_frequencies(combined_text, top_n=12)
    kw_df = extract_keywords(combined_text, top_n=10, ngram_range=(1, 2))

    c3, c4 = st.columns(2)
    with c3:
        if not freq_df.empty:
            fig_freq = px.bar(
                freq_df.sort_values("count", ascending=True),
                x="count",
                y="term",
                orientation="h",
                color_discrete_sequence=[PALETTE["dusty_rose"]],
                labels={"count": "Frequency", "term": ""},
            )
            style_plotly_figure(fig_freq, height=350, title="Top Term Frequencies")
            st.plotly_chart(fig_freq, width="stretch", config={"displayModeBar": False})
        else:
            render_empty_state("No terms available", "Not enough meaningful words to chart frequencies.")

    with c4:
        if not kw_df.empty:
            fig_kw = px.scatter(
                kw_df,
                x="frequency",
                y="score",
                size="normalized_score",
                size_max=34,
                hover_name="keyword",
                hover_data={"frequency": True, "score": ":.4f", "normalized_score": ":.1f"},
                color="score",
                color_continuous_scale=[[0.0, "#F4C9CE"], [1.0, "#B86E77"]],
                labels={"frequency": "Occurrences", "score": "TF-IDF Score", "normalized_score": "Relative %"},
            )
            fig_kw.update_traces(
                marker=dict(opacity=0.88, line=dict(width=1.2, color="#FFFFFF")),
            )
            fig_kw.update_layout(coloraxis_showscale=False)
            min_x, max_x = float(kw_df["frequency"].min()), float(kw_df["frequency"].max())
            min_y, max_y = float(kw_df["score"].min()), float(kw_df["score"].max())
            x_pad = max((max_x - min_x) * 0.2, 0.8)
            y_pad = max((max_y - min_y) * 0.22, 0.004)
            fig_kw.update_xaxes(range=[max(0, min_x - x_pad), max_x + x_pad])
            fig_kw.update_yaxes(range=[max(0, min_y - y_pad), max_y + y_pad])
            style_plotly_figure(fig_kw, height=350, title="Keyword Score vs Frequency (hover)")
            st.plotly_chart(fig_kw, width="stretch", config={"displayModeBar": False})
        else:
            render_empty_state("No keywords available", "Upload richer text content to visualize TF-IDF scores.")

    # Row 3: Word count distribution per page
    if not pages_df.empty:
        fig_dist = px.bar(
            pages_df,
            x="Page Number",
            y="Words",
            color="Document",
            barmode="group",
            color_discrete_sequence=CHART_COLORS,
            labels={"Page Number": "Page Number", "Words": "Words on Page"},
        )
        fig_dist.update_xaxes(dtick=1)
        style_plotly_figure(fig_dist, height=340, title="Word Count by Page", bottom_legend=True)
        st.plotly_chart(fig_dist, width="stretch", config={"displayModeBar": False})

    # Row 4: Document similarity matrix / recorded comparisons
    st.markdown('<div class="ds-section-title">Document Similarity Analysis</div>', unsafe_allow_html=True)
    comparisons = st.session_state["comparisons"]
    if len(usable_docs) >= 2:
        doc_texts = {short_label(doc.filename, 18): doc.full_text for doc in usable_docs}
        sim_matrix = compute_similarity_matrix(doc_texts)
        if not sim_matrix.empty:
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=sim_matrix.values,
                    x=list(sim_matrix.columns),
                    y=list(sim_matrix.index),
                    colorscale=[[0.0, "#FFF9F7"], [0.5, "#F8DDE0"], [1.0, "#C9828A"]],
                    zmin=0,
                    zmax=100,
                    text=sim_matrix.values,
                    texttemplate="%{text:.1f}%",
                    hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Similarity: %{z:.1f}%<extra></extra>",
                )
            )
            style_plotly_figure(fig_heat, height=320, title="Pairwise Cosine Similarity (%)")
            st.plotly_chart(fig_heat, width="stretch", config={"displayModeBar": False})
    elif comparisons:
        comp_df = pd.DataFrame(
            [
                {
                    "Pair": f"{short_label(c['doc1_name'], 14)} vs {short_label(c['doc2_name'], 14)}",
                    "Similarity %": c["similarity_percentage"],
                }
                for c in comparisons
            ]
        )
        fig_comp = px.bar(comp_df, x="Pair", y="Similarity %", color_discrete_sequence=[PALETTE["accent"]])
        style_plotly_figure(fig_comp, height=300, title="Recorded Comparisons")
        st.plotly_chart(fig_comp, width="stretch", config={"displayModeBar": False})
    else:
        render_empty_state(
            "Upload 2 or more documents for similarity charts",
            "Pairwise cosine similarity heatmaps appear automatically once you upload at least two readable PDFs or run a comparison.",
        )

    # Row 5: Optional Topic Modeling (LDA or K-Means)
    st.markdown('<div class="ds-section-title">Topic Modeling (LDA / K-Means)</div>', unsafe_allow_html=True)
    tc1, tc2, tc3 = st.columns([1.4, 1.0, 1.3], vertical_alignment="bottom")
    with tc1:
        method = st.selectbox("Algorithm", ["LDA", "K-Means"], index=0)
    with tc2:
        n_topics = st.slider("Number of topics", min_value=2, max_value=6, value=3)
    with tc3:
        run_topics = st.button("Discover Topics", type="primary", width="stretch")

    if run_topics or st.session_state.get("_last_topic_sig") == (method, n_topics, tuple(d.doc_id for d in usable_docs)):
        doc_texts = {doc.filename: doc.full_text for doc in usable_docs}
        topic_res = analyze_topics(doc_texts, method=method, n_topics=n_topics, top_words=7)
        st.session_state["_last_topic_sig"] = (method, n_topics, tuple(d.doc_id for d in usable_docs))

        if topic_res.error_message:
            render_empty_state("Topic modeling unavailable", topic_res.error_message)
        else:
            cols = st.columns(min(3, len(topic_res.topics)))
            for idx, topic in enumerate(topic_res.topics):
                with cols[idx % len(cols)]:
                    render_chip_card(
                        topic["label"],
                        topic["keywords"],
                        variant="peach" if idx % 2 == 0 else "rose",
                        subtitle=f"({topic['item_count']} segment(s))",
                        min_height=158,
                    )

            if not topic_res.document_assignments.empty:
                with st.expander(f"View {topic_res.method} segment-to-topic assignments"):
                    st.dataframe(topic_res.document_assignments, width="stretch", hide_index=True)

    # Full statistics table
    st.markdown('<div class="ds-section-title">Document Statistics Table</div>', unsafe_allow_html=True)
    st.dataframe(stats_df.drop(columns=["Short Name"]), width="stretch", hide_index=True)
