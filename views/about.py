"""About Project page presenting academic context, stack, workflow, and future scope."""

from __future__ import annotations

import streamlit as st

from modules.ui_theme import render_chip_card, render_page_header


def render_about() -> None:
    """Render the professional About Project page for DocuSense AI."""
    render_page_header(
        "About Project",
        "Intelligent Document Analysis & Insight Extraction Platform — MCA Final-Semester Project.",
    )

    st.markdown(
        """
        <div class="ds-hero" style="padding:1.5rem 1.75rem;">
            <span class="ds-hero-badge">DocuSense AI</span>
            <h1 style="font-size:1.55rem !important;">Intelligent Document Analysis &amp; Insight Extraction Platform</h1>
            <p style="max-width:860px;">
                DocuSense AI is an intelligent document analysis platform that combines Data Science, Natural Language Processing,
                Machine Learning and Generative AI to extract meaningful insights from PDF documents. It automates document
                summarization, keyword extraction, named entity recognition, question answering and document comparison.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="ds-card" style="height:100%;">
                <div class="ds-card-title">Problem Statement</div>
                <p class="ds-card-text">
                    Students, researchers, analysts, and business teams routinely deal with lengthy PDF reports,
                    policies, and papers. Manually reading every page to locate key facts, entities, themes, or
                    differences between document versions is slow and error-prone. DocuSense AI bridges classical NLP
                    precision with Generative AI comprehension in one clean, reliable workspace.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ds-card" style="height:100%;">
                <div class="ds-card-title">Objectives</div>
                <ul style="padding-left:18px; margin:6px 0 0 0; font-size:0.89rem; line-height:1.65;">
                    <li>Automate page-wise PDF text extraction with scanned/corrupted file detection.</li>
                    <li>Apply interpretable NLP pipelines (preprocessing, TF-IDF keywords, spaCy NER, LDA/K-Means).</li>
                    <li>Provide strictly document-grounded summaries and Q&amp;A using Gemini.</li>
                    <li>Quantify document similarity with TF-IDF vectors and cosine similarity.</li>
                    <li>Deliver interactive Plotly analytics and downloadable PDF/TXT reports.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="ds-section-title">Technologies Used</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3)
    with t1:
        render_chip_card("Frontend & App", ["Python 3", "Streamlit", "Custom CSS", "Inter Font"], variant="peach")
    with t2:
        render_chip_card(
            "Data Science & NLP",
            ["Pandas", "NumPy", "Scikit-learn", "NLTK", "spaCy", "TF-IDF", "Cosine Similarity", "LDA / K-Means"],
            variant="rose",
        )
    with t3:
        render_chip_card(
            "AI, PDF & Reporting",
            ["PyMuPDF (fitz)", "Google Gen AI SDK", "Gemini", "Plotly", "ReportLab", "python-dotenv"],
            variant="default",
        )

    st.markdown('<div class="ds-section-title">Key Features</div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(
            """
            <div class="ds-card">
                <ul style="padding-left:18px; margin:2px 0; font-size:0.89rem; line-height:1.7;">
                    <li><strong>Multi-PDF Upload &amp; Validation:</strong> Size/type checks, error handling, OCR detection.</li>
                    <li><strong>TF-IDF Keyword Extraction:</strong> Ranked unigrams &amp; bigrams with visual importance charts.</li>
                    <li><strong>Named Entity Recognition:</strong> Categorized people, organizations, places, dates &amp; metrics.</li>
                    <li><strong>AI Summarization:</strong> Executive summary, detailed summary, key points, findings &amp; takeaways.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="ds-card">
                <ul style="padding-left:18px; margin:2px 0; font-size:0.89rem; line-height:1.7;">
                    <li><strong>Ask Your Document:</strong> TF-IDF chunk retrieval + page-cited Gemini Q&amp;A.</li>
                    <li><strong>Document Comparison:</strong> Cosine similarity score, common/unique terms &amp; AI explanation.</li>
                    <li><strong>Analytics &amp; Topics:</strong> Interactive Plotly charts plus LDA &amp; K-Means topic modeling.</li>
                    <li><strong>Report Exports:</strong> Styled ReportLab PDF reports and clean plain-text exports.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="ds-section-title">System Workflow</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Upload PDF", "Validate file type, size, and integrity."),
        ("2", "Extract Text", "PyMuPDF reads text page by page."),
        ("3", "Preprocess", "Clean, lowercase, tokenize & remove stopwords."),
        ("4", "NLP & ML", "TF-IDF keywords, spaCy NER, LDA/K-Means."),
        ("5", "Gemini AI", "Chunked summaries, Q&A & comparisons."),
        ("6", "Insights & Export", "Plotly dashboards, PDF & TXT reports."),
    ]
    w_cols = st.columns(6)
    for col, (num, title, desc) in zip(w_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="ds-card" style="padding:0.95rem 0.9rem; height:100%;">
                    <div class="ds-step-num">{num}</div>
                    <div style="font-weight:600; font-size:0.88rem; margin-bottom:3px;">{title}</div>
                    <div class="ds-muted" style="font-size:0.78rem; line-height:1.4;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="ds-section-title">Future Scope</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="ds-card">
            <ul style="padding-left:18px; margin:2px 0; font-size:0.89rem; line-height:1.7;">
                <li><strong>OCR Integration:</strong> Integrate Tesseract or cloud OCR to process scanned image-only PDFs automatically.</li>
                <li><strong>Semantic Vector Embeddings:</strong> Combine TF-IDF retrieval with dense embeddings (FAISS / ChromaDB) for hybrid RAG search.</li>
                <li><strong>Multi-Format Support:</strong> Extend ingestion to DOCX, PPTX, TXT, and spreadsheet documents.</li>
                <li><strong>Persistent Workspace &amp; Auth:</strong> Add SQLite/PostgreSQL storage and user accounts to save historical analyses across sessions.</li>
                <li><strong>Multi-Language Support:</strong> Support NLP and summarization across regional and international languages.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
