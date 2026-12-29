"""Downloadable PDF (ReportLab) and plain-text (TXT) analysis report generator."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Dict, List, Optional
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.entity_extractor import get_entity_category_label

# DocuSense AI finalized palette mapped to ReportLab colors.
COLOR_PLUM = colors.HexColor("#49363D")
COLOR_MUTED = colors.HexColor("#88777D")
COLOR_ROSE = colors.HexColor("#C9828A")
COLOR_DUSTY = colors.HexColor("#D58F96")
COLOR_BLUSH = colors.HexColor("#FBEDEA")
COLOR_PEACH = colors.HexColor("#FCE8DF")
COLOR_BORDER = colors.HexColor("#F0E1DE")
COLOR_IVORY = colors.HexColor("#FFF9F7")


def _safe(text: object) -> str:
    """Escape XML special characters for safe ReportLab Paragraph rendering."""
    raw = str(text if text is not None else "")
    return escape(raw).replace("\n", "<br/>")


def _build_pdf_header_footer(canvas, doc):
    """Draw a subtle branded footer and page number on every report page."""
    canvas.saveState()
    page_width, _ = A4
    canvas.setStrokeColor(COLOR_BORDER)
    canvas.setLineWidth(0.7)
    canvas.line(0.65 * inch, 0.55 * inch, page_width - 0.65 * inch, 0.55 * inch)

    canvas.setFillColor(COLOR_MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(0.65 * inch, 0.37 * inch, "DocuSense AI  |  Intelligent Document Analysis Report")
    canvas.drawRightString(page_width - 0.65 * inch, 0.37 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(
    document_name: str,
    stats: Dict[str, object],
    keywords_df: Optional[pd.DataFrame] = None,
    entities_by_label: Optional[Dict[str, List[Dict[str, object]]]] = None,
    ai_summary: Optional[dict] = None,
    comparison: Optional[dict] = None,
) -> bytes:
    """Generate a professionally styled PDF report using ReportLab and return bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.75 * inch,
        title=f"DocuSense AI Report - {document_name}",
        author="DocuSense AI",
    )

    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=COLOR_PLUM,
        alignment=TA_LEFT,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=COLOR_MUTED,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=COLOR_PLUM,
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=COLOR_PLUM,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=14,
        bulletIndent=4,
        spaceAfter=3,
    )
    small_muted = ParagraphStyle(
        "SmallMuted",
        parent=body_style,
        fontSize=8.5,
        textColor=COLOR_MUTED,
    )

    story = []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Header banner table
    banner = Table(
        [
            [
                Paragraph("DocuSense AI", ParagraphStyle("Brand", fontName="Helvetica-Bold", fontSize=11, textColor=COLOR_ROSE)),
                Paragraph(f"Generated: {generated_at}", ParagraphStyle("GenDate", fontName="Helvetica", fontSize=8.5, textColor=COLOR_MUTED, alignment=2)),
            ],
            [Paragraph(f"Analysis Report: {_safe(document_name)}", title_style), ""],
            [Paragraph("Understand Documents. Discover Insights.", subtitle_style), ""],
        ],
        colWidths=[4.9 * inch, 2.0 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 1), (1, 1)),
                ("SPAN", (0, 2), (1, 2)),
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_BLUSH),
                ("BOX", (0, 0), (-1, -1), 0.75, COLOR_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 2), (-1, 2), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 12))

    # Document Statistics
    story.append(Paragraph("Document Statistics", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=8))

    stat_rows = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "File Name",
            str(document_name)[:36],
            "Upload Date",
            str(stats.get("uploaded_at", "—")),
        ],
        [
            "Total Pages",
            str(stats.get("page_count", 0)),
            "File Size",
            str(stats.get("file_size_label", "—")),
        ],
        [
            "Word Count",
            f"{int(stats.get('word_count', 0)):,}",
            "Character Count",
            f"{int(stats.get('char_count', 0)):,}",
        ],
        [
            "Filtered Tokens",
            f"{int(stats.get('filtered_tokens', 0)):,}",
            "Unique Tokens",
            f"{int(stats.get('unique_tokens', 0)):,}",
        ],
    ]
    stat_table = Table(stat_rows, colWidths=[1.35 * inch, 2.1 * inch, 1.4 * inch, 2.05 * inch])
    stat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), COLOR_PEACH),
                ("TEXTCOLOR", (0, 0), (-1, 0), COLOR_PLUM),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
                ("TEXTCOLOR", (0, 1), (-1, -1), COLOR_PLUM),
                ("GRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_IVORY]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(stat_table)

    # AI Summaries
    story.append(Paragraph("Executive Summary", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=6))
    if ai_summary and ai_summary.get("executive_summary"):
        story.append(Paragraph(_safe(ai_summary["executive_summary"]), body_style))
        if ai_summary.get("model_used"):
            story.append(Paragraph(f"Generated using Gemini ({_safe(ai_summary['model_used'])}).", small_muted))
    else:
        story.append(
            Paragraph(
                "AI summary has not been generated for this document yet. Configure GEMINI_API_KEY "
                "and run AI Summarization in DocuSense AI to populate this section.",
                small_muted,
            )
        )

    if ai_summary and ai_summary.get("detailed_summary"):
        story.append(Paragraph("Detailed Summary", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=6))
        story.append(Paragraph(_safe(ai_summary["detailed_summary"]), body_style))

    for field_key, heading in (
        ("key_points", "Important Key Points"),
        ("main_findings", "Main Findings"),
        ("important_takeaways", "Important Takeaways"),
    ):
        items = (ai_summary or {}).get(field_key) or []
        if items:
            story.append(Paragraph(heading, h2_style))
            story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=6))
            for item in items:
                story.append(Paragraph(f"• {_safe(item)}", bullet_style))

    # Keywords table
    story.append(Paragraph("Extracted Keywords (TF-IDF)", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=6))
    if keywords_df is not None and not keywords_df.empty:
        kw_data = [["Rank", "Keyword / Phrase", "TF-IDF Score", "Frequency"]]
        for idx, row in keywords_df.head(15).iterrows():
            kw_data.append(
                [
                    str(idx + 1),
                    str(row.get("keyword", "")),
                    f"{float(row.get('score', 0.0)):.4f}",
                    str(int(row.get("frequency", 0))),
                ]
            )
        kw_table = Table(kw_data, colWidths=[0.65 * inch, 3.6 * inch, 1.35 * inch, 1.3 * inch])
        kw_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), COLOR_ROSE),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_IVORY]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(kw_table)
    else:
        story.append(Paragraph("No keywords extracted for this document.", small_muted))

    # Named Entities
    story.append(Paragraph("Named Entities (spaCy NER)", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=6))
    if entities_by_label:
        ner_rows = [["Category", "Identified Entities (mentions)"]]
        for label, items in entities_by_label.items():
            formatted = ", ".join(f"{it['text']} ({it['count']})" for it in items[:12])
            ner_rows.append([get_entity_category_label(label), formatted])
        ner_table = Table(ner_rows, colWidths=[1.9 * inch, 5.0 * inch])
        ner_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), COLOR_PEACH),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                    ("TEXTCOLOR", (0, 0), (-1, -1), COLOR_PLUM),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.5, COLOR_BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_IVORY]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.append(ner_table)
    else:
        story.append(
            Paragraph(
                "No named entities available (either none were detected or the spaCy model is not installed).",
                small_muted,
            )
        )

    # Optional Comparison Section
    if comparison:
        story.append(Paragraph("Document Comparison Summary", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.8, color=COLOR_BORDER, spaceAfter=6))
        story.append(
            Paragraph(
                f"<b>Compared Documents:</b> {_safe(comparison.get('doc1_name'))} vs. "
                f"{_safe(comparison.get('doc2_name'))}<br/>"
                f"<b>Cosine Similarity:</b> {float(comparison.get('similarity_percentage', 0.0)):.2f}%  |  "
                f"<b>Vocabulary Overlap (Jaccard):</b> {float(comparison.get('vocabulary_jaccard', 0.0)):.2f}%",
                body_style,
            )
        )
        common_kw = ", ".join(comparison.get("common_keywords") or []) or "None"
        uniq1 = ", ".join(comparison.get("unique_doc1_keywords") or []) or "None"
        uniq2 = ", ".join(comparison.get("unique_doc2_keywords") or []) or "None"
        story.append(Paragraph(f"<b>Common Keywords:</b> {_safe(common_kw)}", body_style))
        story.append(Paragraph(f"<b>Unique to {_safe(comparison.get('doc1_name'))}:</b> {_safe(uniq1)}", body_style))
        story.append(Paragraph(f"<b>Unique to {_safe(comparison.get('doc2_name'))}:</b> {_safe(uniq2)}", body_style))
        if comparison.get("ai_comparison_summary"):
            story.append(Spacer(1, 4))
            story.append(Paragraph("<b>AI Comparison Explanation:</b>", body_style))
            story.append(Paragraph(_safe(comparison["ai_comparison_summary"]), body_style))

    doc.build(story, onFirstPage=_build_pdf_header_footer, onLaterPages=_build_pdf_header_footer)
    return buffer.getvalue()


def generate_txt_report(
    document_name: str,
    stats: Dict[str, object],
    keywords_df: Optional[pd.DataFrame] = None,
    entities_by_label: Optional[Dict[str, List[Dict[str, object]]]] = None,
    ai_summary: Optional[dict] = None,
    comparison: Optional[dict] = None,
) -> str:
    """Generate a clean, structured plain-text analysis report."""
    lines = [
        "=" * 68,
        "DOCUSENSE AI - INTELLIGENT DOCUMENT ANALYSIS REPORT",
        "Understand Documents. Discover Insights.",
        "=" * 68,
        f"Document Name : {document_name}",
        f"Generated At  : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "DOCUMENT STATISTICS",
        "-" * 40,
        f"Pages            : {stats.get('page_count', 0)}",
        f"File Size        : {stats.get('file_size_label', '—')}",
        f"Uploaded At      : {stats.get('uploaded_at', '—')}",
        f"Word Count       : {int(stats.get('word_count', 0)):,}",
        f"Character Count  : {int(stats.get('char_count', 0)):,}",
        f"Filtered Tokens  : {int(stats.get('filtered_tokens', 0)):,}",
        f"Unique Tokens    : {int(stats.get('unique_tokens', 0)):,}",
        "",
    ]

    lines.extend(["EXECUTIVE SUMMARY", "-" * 40])
    if ai_summary and ai_summary.get("executive_summary"):
        lines.append(ai_summary["executive_summary"])
    else:
        lines.append("AI summary has not been generated for this document yet.")
    lines.append("")

    if ai_summary and ai_summary.get("detailed_summary"):
        lines.extend(["DETAILED SUMMARY", "-" * 40, ai_summary["detailed_summary"], ""])

    for key, title in (
        ("key_points", "IMPORTANT KEY POINTS"),
        ("main_findings", "MAIN FINDINGS"),
        ("important_takeaways", "IMPORTANT TAKEAWAYS"),
    ):
        items = (ai_summary or {}).get(key) or []
        if items:
            lines.extend([title, "-" * 40])
            for item in items:
                lines.append(f"- {item}")
            lines.append("")

    lines.extend(["EXTRACTED KEYWORDS (TF-IDF)", "-" * 40])
    if keywords_df is not None and not keywords_df.empty:
        for idx, row in keywords_df.head(15).iterrows():
            lines.append(
                f"{idx + 1:>2}. {row.get('keyword', ''):<28} "
                f"score={float(row.get('score', 0.0)):.4f}  freq={int(row.get('frequency', 0))}"
            )
    else:
        lines.append("No keywords extracted.")
    lines.append("")

    lines.extend(["NAMED ENTITIES (spaCy NER)", "-" * 40])
    if entities_by_label:
        for label, items in entities_by_label.items():
            formatted = ", ".join(f"{it['text']} ({it['count']})" for it in items[:15])
            lines.append(f"{get_entity_category_label(label)}: {formatted}")
    else:
        lines.append("No named entities available.")
    lines.append("")

    if comparison:
        lines.extend(
            [
                "DOCUMENT COMPARISON RESULTS",
                "-" * 40,
                f"Document A           : {comparison.get('doc1_name')}",
                f"Document B           : {comparison.get('doc2_name')}",
                f"Cosine Similarity    : {float(comparison.get('similarity_percentage', 0.0)):.2f}%",
                f"Vocabulary Overlap   : {float(comparison.get('vocabulary_jaccard', 0.0)):.2f}%",
                f"Common Keywords      : {', '.join(comparison.get('common_keywords') or []) or 'None'}",
                f"Unique to Doc A      : {', '.join(comparison.get('unique_doc1_keywords') or []) or 'None'}",
                f"Unique to Doc B      : {', '.join(comparison.get('unique_doc2_keywords') or []) or 'None'}",
                "",
            ]
        )
        if comparison.get("ai_comparison_summary"):
            lines.extend(["AI Comparison Narrative:", comparison["ai_comparison_summary"], ""])

    lines.append("=" * 68)
    lines.append("End of Report — DocuSense AI")
    return "\n".join(lines)
