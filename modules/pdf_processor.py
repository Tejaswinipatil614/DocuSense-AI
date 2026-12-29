"""PDF validation and page-wise text extraction using PyMuPDF (fitz)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import hashlib

try:
    import pymupdf as fitz  # PyMuPDF 2.x recommended import
except ImportError:  # pragma: no cover
    import fitz  # Fallback for older PyMuPDF releases

MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_SCANNED_AVG_CHARS = 25  # Below this average on pages that contain images -> likely scanned


@dataclass
class PageData:
    """Extracted content and metadata for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    word_count: int
    image_count: int


@dataclass
class ProcessedDocument:
    """Structured result returned after processing an uploaded PDF."""

    doc_id: str
    filename: str
    file_size_bytes: int
    uploaded_at: str
    page_count: int
    pages: List[PageData] = field(default_factory=list)
    full_text: str = ""
    char_count: int = 0
    word_count: int = 0
    total_images: int = 0
    status: str = "ready"  # "ready", "empty", "ocr_required", "corrupted", "invalid"
    error_message: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def file_size_kb(self) -> float:
        return round(self.file_size_bytes / 1024.0, 2)

    @property
    def file_size_label(self) -> str:
        if self.file_size_bytes >= 1024 * 1024:
            return f"{self.file_size_bytes / (1024 * 1024):.2f} MB"
        return f"{self.file_size_bytes / 1024.0:.1f} KB"

    @property
    def is_usable(self) -> bool:
        return self.status == "ready" and bool(self.full_text.strip())


def validate_pdf_upload(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> Optional[str]:
    """Validate file extension, size, and non-empty payload.

    Returns an error message string if invalid, otherwise None.
    """
    if not filename or not filename.lower().endswith(".pdf"):
        return f"'{filename}' is not a PDF file. Please upload files with a .pdf extension."

    if not file_bytes or len(file_bytes) == 0:
        return f"'{filename}' is empty (0 bytes) and cannot be processed."

    if len(file_bytes) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        return (
            f"'{filename}' ({actual_mb:.1f} MB) exceeds the maximum allowed "
            f"size of {limit_mb:.0f} MB."
        )

    return None


def _compute_doc_id(filename: str, file_bytes: bytes) -> str:
    """Create a deterministic, short identifier from file name and bytes."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:10]
    safe_prefix = "".join(ch if ch.isalnum() else "_" for ch in filename.rsplit(".", 1)[0])[:24]
    return f"{safe_prefix}_{digest}"


def _clean_extracted_page_text(raw_text: str) -> str:
    """Normalize line endings and trim excessive whitespace on a page."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes occasionally emitted by malformed PDF streams.
    text = text.replace("\x00", " ")
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line != "").strip()


def process_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> ProcessedDocument:
    """Validate and extract page-wise text from raw PDF bytes using PyMuPDF.

    Handles invalid file types, oversized files, password-protected PDFs,
    corrupted streams, empty PDFs, and scanned/image-only PDFs gracefully.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    validation_error = validate_pdf_upload(filename, file_bytes, max_size_bytes)
    if validation_error:
        return ProcessedDocument(
            doc_id=_compute_doc_id(filename or "invalid", file_bytes or b""),
            filename=filename or "unknown",
            file_size_bytes=len(file_bytes) if file_bytes else 0,
            uploaded_at=timestamp,
            page_count=0,
            status="invalid",
            error_message=validation_error,
        )

    doc_id = _compute_doc_id(filename, file_bytes)

    # Quick signature check helps give clear feedback for renamed non-PDF files.
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        return ProcessedDocument(
            doc_id=doc_id,
            filename=filename,
            file_size_bytes=len(file_bytes),
            uploaded_at=timestamp,
            page_count=0,
            status="corrupted",
            error_message=(
                f"'{filename}' does not appear to be a valid PDF file (missing PDF header). "
                "It may be corrupted or renamed from another format."
            ),
        )

    pdf_doc: Optional[fitz.Document] = None
    try:
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")

        if pdf_doc.is_encrypted:
            return ProcessedDocument(
                doc_id=doc_id,
                filename=filename,
                file_size_bytes=len(file_bytes),
                uploaded_at=timestamp,
                page_count=len(pdf_doc),
                status="corrupted",
                error_message=(
                    f"'{filename}' is password-protected or encrypted. "
                    "Please upload an unlocked PDF document."
                ),
            )

        page_count = len(pdf_doc)
        if page_count == 0:
            return ProcessedDocument(
                doc_id=doc_id,
                filename=filename,
                file_size_bytes=len(file_bytes),
                uploaded_at=timestamp,
                page_count=0,
                status="empty",
                error_message=f"'{filename}' contains 0 pages and has no readable content.",
            )

        pages: List[PageData] = []
        page_texts: List[str] = []
        total_images = 0

        for idx in range(page_count):
            page = pdf_doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            cleaned = _clean_extracted_page_text(raw_text)
            image_count = len(page.get_images(full=False))
            total_images += image_count

            words = len(cleaned.split()) if cleaned else 0
            pages.append(
                PageData(
                    page_number=idx + 1,
                    text=cleaned,
                    char_count=len(cleaned),
                    word_count=words,
                    image_count=image_count,
                )
            )
            if cleaned:
                page_texts.append(cleaned)

        full_text = "\n\n".join(page_texts).strip()
        char_count = sum(p.char_count for p in pages)
        word_count = sum(p.word_count for p in pages)

        raw_meta = pdf_doc.metadata or {}
        clean_meta = {
            "title": str(raw_meta.get("title") or "").strip(),
            "author": str(raw_meta.get("author") or "").strip(),
            "subject": str(raw_meta.get("subject") or "").strip(),
            "creator": str(raw_meta.get("creator") or "").strip(),
        }

        if not full_text:
            if total_images > 0:
                return ProcessedDocument(
                    doc_id=doc_id,
                    filename=filename,
                    file_size_bytes=len(file_bytes),
                    uploaded_at=timestamp,
                    page_count=page_count,
                    pages=pages,
                    total_images=total_images,
                    status="ocr_required",
                    error_message=(
                        f"'{filename}' appears to be a scanned or image-based PDF "
                        f"({total_images} image(s) detected, no selectable text). "
                        "Optical Character Recognition (OCR) is required to extract text from this file."
                    ),
                    metadata=clean_meta,
                )
            return ProcessedDocument(
                doc_id=doc_id,
                filename=filename,
                file_size_bytes=len(file_bytes),
                uploaded_at=timestamp,
                page_count=page_count,
                pages=pages,
                total_images=total_images,
                status="empty",
                error_message=(
                    f"'{filename}' contains {page_count} page(s), but no extractable text was found."
                ),
                metadata=clean_meta,
            )

        avg_chars_per_page = char_count / max(page_count, 1)
        if total_images > 0 and avg_chars_per_page < MIN_SCANNED_AVG_CHARS:
            return ProcessedDocument(
                doc_id=doc_id,
                filename=filename,
                file_size_bytes=len(file_bytes),
                uploaded_at=timestamp,
                page_count=page_count,
                pages=pages,
                full_text=full_text,
                char_count=char_count,
                word_count=word_count,
                total_images=total_images,
                status="ocr_required",
                error_message=(
                    f"'{filename}' contains very little selectable text "
                    f"({char_count} characters across {page_count} page(s)) along with "
                    f"{total_images} embedded image(s). This document likely consists of "
                    "scanned pages and requires OCR for reliable analysis."
                ),
                metadata=clean_meta,
            )

        return ProcessedDocument(
            doc_id=doc_id,
            filename=filename,
            file_size_bytes=len(file_bytes),
            uploaded_at=timestamp,
            page_count=page_count,
            pages=pages,
            full_text=full_text,
            char_count=char_count,
            word_count=word_count,
            total_images=total_images,
            status="ready",
            metadata=clean_meta,
        )

    except Exception as exc:  # fitz raises RuntimeError/FileDataError for damaged files
        return ProcessedDocument(
            doc_id=doc_id,
            filename=filename,
            file_size_bytes=len(file_bytes),
            uploaded_at=timestamp,
            page_count=0,
            status="corrupted",
            error_message=(
                f"Could not read '{filename}'. The PDF appears to be corrupted or malformed "
                f"({type(exc).__name__}: {exc})."
            ),
        )
    finally:
        if pdf_doc is not None:
            pdf_doc.close()


def extract_text_from_path(filepath: str) -> ProcessedDocument:
    """Read a PDF file from disk and process it."""
    import os

    filename = os.path.basename(filepath)
    with open(filepath, "rb") as handle:
        data = handle.read()
    return process_pdf_bytes(filename=filename, file_bytes=data)
