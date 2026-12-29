# DocuSense AI — Intelligent Document Analysis & Insight Extraction Platform

**Tagline:** *Understand Documents. Discover Insights.*

DocuSense AI is a full-stack **Data Science, Natural Language Processing (NLP), Machine Learning, and Generative AI** web application built with **Python** and **Streamlit**. Designed as an MCA final-semester project, it transforms lengthy PDF documents into structured insights through automated text extraction, TF-IDF keyword extraction, spaCy Named Entity Recognition (NER), Gemini-powered summarization and document-grounded Q&A, cosine-similarity comparison, interactive Plotly analytics, and downloadable PDF/TXT reports.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Objectives](#objectives)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [Project Architecture](#project-architecture)
6. [Installation (Windows)](#installation-windows)
7. [Environment Variable & Gemini API Setup](#environment-variable--gemini-api-setup)
8. [Running the Application](#running-the-application)
9. [Sample Workflow](#sample-workflow)
10. [Screenshots](#screenshots)
11. [Testing](#testing)
12. [Future Enhancements](#future-enhancements)

---

## Problem Statement

Students, researchers, analysts, and business teams frequently work with lengthy PDF reports, policies, and research papers. Manually reading every page to find important themes, named entities, key takeaways, or differences between two versions is time-consuming and error-prone. DocuSense AI combines interpretable, classical Data Science/NLP techniques with modern Generative AI so users can quickly understand documents without sacrificing transparency or accuracy.

---

## Objectives

- Extract page-wise text reliably from PDFs using **PyMuPDF (`fitz`)**, while gracefully handling corrupted, empty, and scanned (OCR-required) files.
- Implement a transparent NLP preprocessing pipeline (cleaning, lowercasing, tokenization, stopword/punctuation removal).
- Identify important keywords and keyphrases with **TF-IDF vectorization** and named entities with **spaCy**.
- Generate structured **Gemini AI summaries** (executive summary, detailed summary, key points, main findings, and takeaways) using chunking for long documents.
- Provide **retrieval-grounded Q&A** (TF-IDF + cosine similarity chunk retrieval with page references) so answers come strictly from the uploaded document.
- Compare two PDFs quantitatively using **cosine similarity**, Jaccard vocabulary overlap, and common/unique keywords, paired with an optional AI narrative.
- Visualize corpus insights interactively with **Plotly** and support **LDA / K-Means** topic modeling.
- Export professional **PDF reports (ReportLab)** and **plain-text (TXT) reports**.

---

## Key Features

| Module | Capability |
|---|---|
| **Dashboard** | Live KPI cards (starting at 0 with real session metrics), recent documents table, and quick-access shortcuts. |
| **Upload Documents** | Multi-PDF upload, type/size validation (25 MB limit), page-wise extraction, OCR detection, preview, and removal. |
| **Document Analysis** | NLP preprocessing inspector, TF-IDF top keywords chart & table, spaCy NER grouped cards, 5-part Gemini summary, PDF/TXT downloads. |
| **Ask Your Document** | Document-grounded chat interface with suggested questions, TF-IDF cosine retrieval, page citations, and expandable source passages. |
| **Compare Documents** | Inline upload or selection of 2 PDFs, similarity gauge, word/token bar charts, common & unique keywords, AI explanation, report export. |
| **Analytics** | Interactive Plotly charts: length & page comparison, keyword frequency, TF-IDF scatter, word distribution by page, similarity heatmap, LDA/K-Means topics. |
| **About Project** | Overview, problem statement, objectives, tech stack, system workflow, and future scope. |

> **Graceful Degradation:** All non-AI features (PDF extraction, preprocessing, TF-IDF keywords, document comparison, analytics, topic modeling, and report generation) remain fully functional even without a `GEMINI_API_KEY`.

---

## Technology Stack

- **Frontend & Application:** Python 3.10+, Streamlit, Custom CSS (Inter typography, warm ivory / blush / dusty-rose SaaS theme)
- **PDF Processing:** PyMuPDF (`fitz`)
- **Data Science, ML & NLP:** Pandas, NumPy, Scikit-learn (TF-IDF, Cosine Similarity, LDA, K-Means), NLTK, spaCy (`en_core_web_sm`)
- **Generative AI:** Official Google Gen AI Python SDK (`google-genai`) with Gemini (`gemini-2.5-flash` default)
- **Visualization:** Plotly
- **Reports & Utilities:** ReportLab, python-dotenv, Pillow
- **Testing:** pytest

---

## Project Architecture

```text
DocuSense-AI/
├── app.py                        # Main Streamlit entry point & sidebar navigation
├── requirements.txt              # Project dependencies
├── README.md                     # Documentation
├── .env                          # Local API key config (git-ignored)
├── .env.example                  # Environment variable template
├── .gitignore
├── .streamlit/
│   └── config.toml               # Streamlit base theme & upload limits
│
├── modules/                      # Core backend processing modules
│   ├── __init__.py
│   ├── pdf_processor.py          # PyMuPDF validation & page-wise extraction
│   ├── text_preprocessor.py      # Cleaning, tokenization, stopword removal (NLTK)
│   ├── keyword_extractor.py      # TF-IDF keyword/keyphrase extraction
│   ├── entity_extractor.py       # spaCy Named Entity Recognition
│   ├── document_similarity.py    # TF-IDF cosine similarity & keyword overlap
│   ├── topic_analyzer.py         # LDA & K-Means topic modeling
│   ├── ai_service.py             # Official google-genai SDK integration & chunking
│   ├── document_qa.py            # Page-tracked chunking, retrieval & grounded Q&A
│   ├── report_generator.py       # ReportLab PDF & TXT report generation
│   ├── ui_theme.py               # Custom CSS theme, icons, Plotly styling helpers
│   └── state.py                  # Session state & real-time KPI statistics
│
├── views/                        # Modular Streamlit page views
│   ├── __init__.py
│   ├── dashboard.py
│   ├── upload_documents.py
│   ├── document_analysis.py
│   ├── ask_document.py
│   ├── compare_documents.py
│   ├── analytics.py
│   └── about.py
│
├── assets/
│   └── logo.png                  # Brand logo
│
├── sample_data/
│   ├── README.md
│   ├── ai_in_healthcare_report.pdf
│   └── nlp_trends_research_brief.pdf
│
└── tests/
    ├── __init__.py
    ├── test_pdf_processor.py
    ├── test_keyword_extractor.py
    └── test_document_similarity.py
```

---

## Installation (Windows)

1. **Open PowerShell inside the project folder:**
   ```powershell
   cd C:\path\to\DocuSense-AI
   ```

2. **(Recommended) Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Download required NLP language data (for full NLTK & spaCy support):**
   ```powershell
   python -m spacy download en_core_web_sm
   python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab')"
   ```
   *(If skipped, NLTK preprocessing uses a built-in English stopword/regex fallback and spaCy NER displays a clear setup message without crashing.)*

---

## Environment Variable & Gemini API Setup

### 1. Obtain a Gemini API Key
1. Visit **Google AI Studio**: https://aistudio.google.com/
2. Sign in with your Google account and click **Get API key**.
3. Create a new API key and copy it. **Never commit your key to GitHub.**

### 2. Configure `.env` (Recommended for local runs)
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Then edit `.env` and add your real key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 3. Alternative: Streamlit Secrets (for Streamlit Community Cloud)
Create `.streamlit/secrets.toml` (already git-ignored):
```toml
GEMINI_API_KEY = "your_actual_gemini_api_key_here"
GEMINI_MODEL = "gemini-2.5-flash"
```
DocuSense AI checks environment variables first and falls back to `st.secrets`.

---

## Running the Application

```powershell
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## Sample Workflow

1. Open **Upload Documents** and upload `sample_data/ai_in_healthcare_report.pdf` and `sample_data/nlp_trends_research_brief.pdf`.
2. Return to **Dashboard** to see real-time counters update (`Total Documents: 2`, `Total Pages Processed: 6`, etc.).
3. Open **Document Analysis** to inspect:
   - TF-IDF Top Keywords bar chart and score table
   - spaCy Named Entities grouped by category
   - Gemini 5-part AI Summary *(requires `GEMINI_API_KEY`)*
   - Preprocessing pipeline before/after comparison
   - Downloadable **PDF** and **TXT** analysis reports
4. Open **Ask Your Document** and click a suggested prompt or ask a custom question to inspect grounded answers and page-cited passages.
5. Open **Compare Documents** to calculate TF-IDF cosine similarity, inspect common/unique keywords, view charts, and optionally generate an AI comparison narrative.
6. Open **Analytics** to explore corpus-wide Plotly charts, pairwise similarity heatmap, and **LDA / K-Means** topic modeling.

---

## Screenshots

> *Add actual screenshots captured from your local run before submitting your project report or publishing to GitHub.*

| Page | Screenshot Placeholder |
|---|---|
| Dashboard | `![Dashboard](assets/screenshots/dashboard.png)` |
| Upload Documents | `![Upload Documents](assets/screenshots/upload.png)` |
| Document Analysis | `![Document Analysis](assets/screenshots/analysis.png)` |
| Ask Your Document | `![Ask Your Document](assets/screenshots/qa.png)` |
| Compare Documents | `![Compare Documents](assets/screenshots/compare.png)` |
| Analytics | `![Analytics](assets/screenshots/analytics.png)` |

---

## Testing

Run the automated test suite using `pytest`:
```powershell
pytest -v
```

What is covered:
- Valid single-page and multi-page PDF text extraction (`PyMuPDF`)
- Empty PDF, corrupted PDF, invalid extension, and scanned/image-only PDF detection
- TF-IDF keyword extraction scoring, ranking, and empty-text safety
- Document similarity scoring (identical, related, unrelated documents), common/unique keywords, and pairwise similarity matrices

---

## Future Enhancements

- Tesseract / Cloud OCR pipeline for scanned image-only PDFs
- Dense vector embeddings (FAISS / ChromaDB) for hybrid semantic RAG
- Multi-format support (DOCX, PPTX, TXT, CSV)
- User authentication and persistent SQLite/PostgreSQL document history
- Multi-language document analysis and summarization
