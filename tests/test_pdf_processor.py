"""Tests for modules.pdf_processor."""

from io import BytesIO

import pymupdf as fitz
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from modules.pdf_processor import process_pdf_bytes, validate_pdf_upload


def _make_text_pdf(pages: list[str]) -> bytes:
    """Create a valid PDF in memory containing the given text on each page."""
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for page_text in pages:
        text_obj = c.beginText(50, 740)
        for line in page_text.splitlines():
            text_obj.textLine(line)
        c.drawText(text_obj)
        c.showPage()
    c.save()
    return buf.getvalue()


def _make_blank_pdf() -> bytes:
    """Create a valid PDF with one blank page and no text."""
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def _make_image_only_pdf() -> bytes:
    """Create a valid PDF page containing only an embedded image (simulating a scan)."""
    from PIL import Image

    img_buf = BytesIO()
    Image.new("RGB", (200, 100), color=(240, 225, 222)).save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(50, 50, 350, 200), stream=img_bytes)
    data = doc.tobytes()
    doc.close()
    return data


def test_validate_rejects_non_pdf():
    assert validate_pdf_upload("notes.txt", b"hello") is not None


def test_validate_rejects_empty_bytes():
    assert validate_pdf_upload("empty.pdf", b"") is not None


def test_valid_single_page_pdf():
    pdf_bytes = _make_text_pdf(["DocuSense AI analyzes PDF documents accurately."])
    result = process_pdf_bytes("single.pdf", pdf_bytes)
    assert result.is_usable
    assert result.status == "ready"
    assert result.page_count == 1
    assert "DocuSense AI" in result.full_text
    assert result.word_count >= 5


def test_valid_multipage_pdf():
    pdf_bytes = _make_text_pdf(
        [
            "Page one discusses artificial intelligence in healthcare diagnostics.",
            "Page two evaluates machine learning accuracy and hospital workflows.",
            "Page three concludes with future clinical recommendations.",
        ]
    )
    result = process_pdf_bytes("multi.pdf", pdf_bytes)
    assert result.is_usable
    assert result.page_count == 3
    assert len(result.pages) == 3
    assert "diagnostics" in result.pages[0].text
    assert "recommendations" in result.pages[2].text


def test_empty_pdf_handled_gracefully():
    pdf_bytes = _make_blank_pdf()
    result = process_pdf_bytes("blank.pdf", pdf_bytes)
    assert not result.is_usable
    assert result.status == "empty"
    assert result.page_count == 1
    assert result.error_message


def test_corrupted_pdf_handled_gracefully():
    result = process_pdf_bytes("corrupt.pdf", b"not actually a pdf file at all")
    assert not result.is_usable
    assert result.status == "corrupted"
    assert result.error_message


def test_scanned_image_only_pdf_requires_ocr():
    pdf_bytes = _make_image_only_pdf()
    result = process_pdf_bytes("scanned.pdf", pdf_bytes)
    assert not result.is_usable
    assert result.status == "ocr_required"
    assert "OCR" in (result.error_message or "")
