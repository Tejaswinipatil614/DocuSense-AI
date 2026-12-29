# Sample Data for DocuSense AI

This folder contains two ready-to-use multi-page sample PDFs generated locally for testing and demonstration:

1. **`ai_in_healthcare_report.pdf`** (3 pages)
   - Topic: Artificial Intelligence applications in medical diagnostics, hospital operations, and clinical decision support.
   - Contains rich named entities (people, organizations, cities, dates, metrics) suitable for testing **TF-IDF Keyword Extraction**, **spaCy NER**, **AI Summarization**, and **Ask Your Document**.

2. **`nlp_trends_research_brief.pdf`** (3 pages)
   - Topic: Natural Language Processing, transformer architectures, retrieval-augmented generation (RAG), and healthcare/enterprise adoption.
   - Overlaps partially with the healthcare report so you can meaningfully test **Compare Documents** (cosine similarity, common keywords, and unique keywords) and **Analytics** (pairwise similarity matrix and LDA / K-Means topic modeling).

## Testing Edge Cases

To manually test error handling in the **Upload Documents** page:
- **Empty PDF:** Create a blank single-page PDF with no text.
- **Corrupted PDF:** Rename a plain text file to `broken.pdf` and upload it.
- **Scanned PDF:** Save a screenshot/image as a PDF without OCR text layer — DocuSense AI detects the image-only page and clearly informs you that OCR is required.
