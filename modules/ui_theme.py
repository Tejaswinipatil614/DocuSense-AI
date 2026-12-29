"""Centralized UI theme, custom CSS, Plotly styling, and reusable components."""

from __future__ import annotations

import html
import os
import streamlit as st

# Exact finalized color palette.
PALETTE = {
    "bg_main": "#FFF9F7",
    "bg_sidebar": "#FBEDEA",
    "bg_card": "#FFFFFF",
    "peach": "#FCE8DF",
    "blush": "#F8DDE0",
    "dusty_rose": "#D58F96",
    "accent": "#C9828A",
    "text_main": "#49363D",
    "text_muted": "#88777D",
    "border": "#F0E1DE",
    "success_bg": "#EEF6F0",
    "success_text": "#356647",
    "warn_bg": "#FDF3E7",
    "warn_text": "#8B5E2E",
    "error_bg": "#FCEBEC",
    "error_text": "#923943",
}

CHART_COLORS = [
    "#C9828A",
    "#E3A5A0",
    "#D58F96",
    "#B8747E",
    "#EBBBAE",
    "#9E6B74",
    "#F2CFC4",
    "#7D5961",
]

# Minimalist inline SVG line icons (stroke-only, consistent 1.7px weight).
ICONS = {
    "dashboard": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>',
    "upload": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "doc": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "pages": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    "spark": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z"/></svg>',
    "check": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/></svg>',
    "chat": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "compare": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "info": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
}


def apply_custom_theme() -> None:
    """Inject refined SaaS CSS styling matching the DocuSense AI pastel palette."""
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {{
        --bg-main: {PALETTE["bg_main"]};
        --bg-sidebar: {PALETTE["bg_sidebar"]};
        --bg-card: {PALETTE["bg_card"]};
        --soft-peach: {PALETTE["peach"]};
        --pastel-blush: {PALETTE["blush"]};
        --dusty-rose: {PALETTE["dusty_rose"]};
        --accent: {PALETTE["accent"]};
        --text-main: {PALETTE["text_main"]};
        --text-muted: {PALETTE["text_muted"]};
        --border: {PALETTE["border"]};
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: var(--text-main);
    }}

    .stApp {{
        background-color: var(--bg-main) !important;
        color: var(--text-main) !important;
    }}

    /* Main content container breathing room */
    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 1.8rem !important;
        padding-right: 1.8rem !important;
        max-width: 1400px !important;
    }}

    /* Clean top header & hide Streamlit Deploy button for polished SaaS feel */
    header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 2.4rem !important;
    }}
    .stAppDeployButton, [data-testid="stAppDeployButton"] {{
        display: none !important;
    }}
    footer {{ visibility: hidden; }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border) !important;
        min-width: 248px !important;
        max-width: 262px !important;
    }}
    section[data-testid="stSidebar"] > div {{
        padding-top: 1rem !important;
    }}

    /* Sidebar brand block */
    .ds-brand-row {{
        display: flex;
        align-items: center;
        gap: 11px;
        margin-bottom: 4px;
    }}
    .ds-brand-title {{
        font-size: 1.22rem;
        font-weight: 700;
        color: var(--text-main);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }}
    .ds-brand-tagline {{
        font-size: 0.77rem;
        color: var(--text-muted);
        margin-top: 3px;
        margin-bottom: 18px;
        line-height: 1.35;
    }}
    .ds-nav-label {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin: 12px 0 8px 4px;
    }}

    /* Sidebar navigation buttons — force clean left alignment */
    section[data-testid="stSidebar"] .stButton > button {{
        width: 100% !important;
        display: flex !important;
        text-align: left !important;
        justify-content: flex-start !important;
        align-items: center !important;
        background-color: transparent !important;
        color: var(--text-main) !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        padding: 0.48rem 0.85rem !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease !important;
        margin-bottom: 1px !important;
    }}
    section[data-testid="stSidebar"] .stButton > button > div,
    section[data-testid="stSidebar"] .stButton > button p {{
        width: 100% !important;
        text-align: left !important;
        justify-content: flex-start !important;
        margin: 0 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: #F4DFDC !important;
        color: var(--text-main) !important;
        border-color: transparent !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: var(--dusty-rose) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-color: var(--dusty-rose) !important;
        box-shadow: 0 2px 6px rgba(201, 130, 138, 0.18) !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
        background-color: var(--accent) !important;
        color: #FFFFFF !important;
    }}

    /* Primary & secondary buttons in main area */
    .stMain .stButton > button,
    .stDownloadButton > button {{
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 0.52rem 1.05rem !important;
        border: 1px solid var(--border) !important;
        background-color: var(--bg-card) !important;
        color: var(--text-main) !important;
        box-shadow: 0 1px 2px rgba(73, 54, 61, 0.04) !important;
        transition: all 0.16s ease !important;
    }}
    .stMain .stButton > button:hover,
    .stDownloadButton > button:hover {{
        border-color: var(--dusty-rose) !important;
        background-color: var(--bg-sidebar) !important;
        color: var(--text-main) !important;
    }}
    .stMain .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {{
        background-color: var(--accent) !important;
        border-color: var(--accent) !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 8px rgba(201, 130, 138, 0.2) !important;
    }}
    .stMain .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover {{
        background-color: #B8727A !important;
        border-color: #B8727A !important;
        color: #FFFFFF !important;
    }}

    /* Headings */
    h1, h2, h3, h4 {{
        color: var(--text-main) !important;
        letter-spacing: -0.02em;
    }}
    .ds-page-title {{
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--text-main);
        margin-bottom: 0.25rem;
        letter-spacing: -0.025em;
    }}
    .ds-page-subtitle {{
        font-size: 0.96rem;
        color: var(--text-muted);
        margin-bottom: 1.5rem;
        line-height: 1.5;
    }}
    .ds-section-title {{
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--text-main);
        margin: 1.4rem 0 0.75rem 0;
        letter-spacing: -0.01em;
    }}

    /* Hero card on Dashboard */
    .ds-hero {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.85rem 2rem;
        box-shadow: 0 2px 10px rgba(73, 54, 61, 0.03);
        margin-bottom: 1.35rem;
    }}
    .ds-hero-badge {{
        display: inline-block;
        background: var(--soft-peach);
        color: var(--text-main);
        font-size: 0.73rem;
        font-weight: 600;
        padding: 4px 11px;
        border-radius: 999px;
        letter-spacing: 0.02em;
        margin-bottom: 0.7rem;
    }}
    .ds-hero h1 {{
        font-size: 1.9rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.45rem 0 !important;
        line-height: 1.2;
    }}
    .ds-hero p {{
        font-size: 0.98rem;
        color: var(--text-muted);
        margin: 0;
        max-width: 650px;
        line-height: 1.55;
    }}

    /* Stat / KPI Cards */
    .ds-kpi-card {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 1px 4px rgba(73, 54, 61, 0.03);
        transition: border-color 0.16s ease, box-shadow 0.16s ease;
        min-height: 132px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
        box-sizing: border-box;
    }}
    .ds-kpi-card:hover {{
        border-color: var(--pastel-blush);
        box-shadow: 0 4px 12px rgba(73, 54, 61, 0.05);
    }}
    .ds-kpi-header {{
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 0.45rem;
    }}
    .ds-kpi-label {{
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--text-muted);
        line-height: 1.3;
        min-width: 0;
    }}
    .ds-kpi-icon {{
        width: 30px;
        height: 30px;
        min-width: 30px;
        flex-shrink: 0;
        border-radius: 8px;
        background: var(--soft-peach);
        color: var(--accent);
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }}
    .ds-kpi-value {{
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--text-main);
        letter-spacing: -0.025em;
        line-height: 1.15;
        white-space: nowrap;
    }}
    .ds-kpi-caption {{
        font-size: 0.74rem;
        color: var(--text-muted);
        margin-top: 0.25rem;
        line-height: 1.35;
    }}

    /* Generic white surface cards */
    .ds-card {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 1px 4px rgba(73, 54, 61, 0.028);
        margin-bottom: 0.8rem;
        overflow-wrap: break-word;
        word-break: normal;
    }}
    .ds-card-title {{
        font-size: 0.94rem;
        font-weight: 600;
        color: var(--text-main);
        margin-bottom: 0.4rem;
        line-height: 1.35;
    }}
    .ds-card-text {{
        font-size: 0.9rem;
        color: var(--text-main);
        line-height: 1.6;
        margin: 0;
    }}
    .ds-muted {{
        color: var(--text-muted);
        font-size: 0.86rem;
    }}

    /* Empty state card */
    .ds-empty {{
        background: var(--bg-card);
        border: 1.5px dashed var(--border);
        border-radius: 14px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        margin: 0.6rem 0 1rem 0;
    }}
    .ds-empty-title {{
        font-size: 1.02rem;
        font-weight: 600;
        color: var(--text-main);
        margin-bottom: 0.35rem;
    }}
    .ds-empty-desc {{
        font-size: 0.88rem;
        color: var(--text-muted);
        max-width: 480px;
        margin: 0 auto;
        line-height: 1.5;
    }}

    /* Badges & entity chips */
    .ds-pill {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 10px;
        margin: 3px 4px 3px 0;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        background: var(--bg-sidebar);
        color: var(--text-main);
        border: 1px solid var(--border);
    }}
    .ds-pill-peach {{
        background: var(--soft-peach);
        border-color: #F4D8CB;
    }}
    .ds-pill-rose {{
        background: var(--pastel-blush);
        border-color: #EDC7CC;
    }}
    .ds-pill-count {{
        font-size: 0.72rem;
        color: var(--text-muted);
        font-weight: 600;
    }}
    .ds-status {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }}
    .ds-status-ready {{ background: {PALETTE["success_bg"]}; color: {PALETTE["success_text"]}; }}
    .ds-status-warn {{ background: {PALETTE["warn_bg"]}; color: {PALETTE["warn_text"]}; }}
    .ds-status-err {{ background: {PALETTE["error_bg"]}; color: {PALETTE["error_text"]}; }}

    /* Chat bubbles for Ask Your Document */
    .ds-msg-user {{
        background: var(--soft-peach);
        border: 1px solid #F4D8CB;
        border-radius: 14px 14px 4px 14px;
        padding: 0.85rem 1.05rem;
        margin: 0.6rem 0 0.4rem auto;
        max-width: 82%;
        font-size: 0.91rem;
        line-height: 1.5;
    }}
    .ds-msg-assistant {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px 14px 14px 4px;
        padding: 0.95rem 1.15rem;
        margin: 0.4rem auto 0.65rem 0;
        max-width: 90%;
        font-size: 0.91rem;
        line-height: 1.6;
        box-shadow: 0 1px 3px rgba(73, 54, 61, 0.03);
    }}
    .ds-msg-meta {{
        font-size: 0.74rem;
        color: var(--text-muted);
        margin-bottom: 0.3rem;
        font-weight: 600;
    }}

    /* Callout boxes */
    .ds-callout {{
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        font-size: 0.88rem;
        line-height: 1.5;
        margin: 0.5rem 0 0.9rem 0;
        border: 1px solid var(--border);
        background: var(--bg-sidebar);
        color: var(--text-main);
    }}
    .ds-callout-warn {{
        background: {PALETTE["warn_bg"]};
        border-color: #F2DEC3;
        color: {PALETTE["warn_text"]};
    }}
    .ds-callout-err {{
        background: {PALETTE["error_bg"]};
        border-color: #F2D1D5;
        color: {PALETTE["error_text"]};
    }}

    /* File uploader dropzone polish */
    [data-testid="stFileUploader"] section {{
        background-color: var(--bg-card) !important;
        border: 1.5px dashed var(--dusty-rose) !important;
        border-radius: 14px !important;
        padding: 1.1rem !important;
    }}

    /* Keep button text crisp and prevent awkward truncation */
    .stMain .stButton > button,
    .stDownloadButton > button {{
        white-space: nowrap !important;
        padding: 0.48rem 0.9rem !important;
        font-size: 0.85rem !important;
    }}

    /* Tabs polish */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 2px;
        overflow-x: auto;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0;
        padding: 0.45rem 0.85rem;
        font-size: 0.84rem;
        font-weight: 500;
        color: var(--text-muted);
        background: transparent;
        white-space: nowrap;
    }}
    .stTabs [aria-selected="true"] {{
        color: var(--text-main) !important;
        background: var(--bg-sidebar) !important;
        border-bottom: 2px solid var(--accent) !important;
        font-weight: 600;
    }}

    /* Expanders & inputs */
    div[data-testid="stExpander"] {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }}
    div[data-baseweb="select"] > div,
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {{
        background-color: var(--bg-card) !important;
        border-color: var(--border) !important;
        border-radius: 10px !important;
        color: var(--text-main) !important;
    }}

    /* Divider */
    hr {{
        border-color: var(--border) !important;
    }}

    /* Sidebar status pill */
    .ds-sidebar-status {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 11px;
        padding: 0.7rem 0.85rem;
        font-size: 0.78rem;
        color: var(--text-muted);
        line-height: 1.45;
        margin-top: 1.2rem;
    }}
    .ds-dot {{
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }}
    .ds-dot-on {{ background: #5B9E70; }}
    .ds-dot-off {{ background: #D5A267; }}

    /* Workflow step cards (About page) */
    .ds-step-num {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 7px;
        background: var(--pastel-blush);
        color: var(--text-main);
        font-size: 0.76rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }}

    /* Table styling */
    .ds-table-wrap {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 1px 4px rgba(73, 54, 61, 0.025);
    }}
    table.ds-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
    }}
    table.ds-table thead th {{
        background: var(--bg-sidebar);
        color: var(--text-muted);
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        text-align: left;
        padding: 0.72rem 1rem;
        border-bottom: 1px solid var(--border);
    }}
    table.ds-table tbody td {{
        padding: 0.78rem 1rem;
        border-bottom: 1px solid #F7ECEA;
        color: var(--text-main);
    }}
    table.ds-table tbody tr:last-child td {{
        border-bottom: none;
    }}
    table.ds-table tbody tr:hover {{
        background: #FFFDFC;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent title + subtitle header at the top of each page."""
    st.markdown(
        f"""
        <div class="ds-page-title">{html.escape(title)}</div>
        <div class="ds-page-subtitle">{html.escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, caption: str, icon_name: str = "doc") -> None:
    """Render a subtle pastel SaaS KPI card."""
    icon_svg = ICONS.get(icon_name, ICONS["doc"])
    st.markdown(
        f"""
        <div class="ds-kpi-card">
            <div class="ds-kpi-header">
                <span class="ds-kpi-label">{html.escape(label)}</span>
                <span class="ds-kpi-icon">{icon_svg}</span>
            </div>
            <div class="ds-kpi-value">{html.escape(value)}</div>
            <div class="ds-kpi-caption">{html.escape(caption)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str) -> None:
    """Render a clean bordered empty-state placeholder card."""
    st.markdown(
        f"""
        <div class="ds-empty">
            <div class="ds-empty-title">{html.escape(title)}</div>
            <div class="ds-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status: str) -> str:
    """Return an HTML badge reflecting actual document processing status."""
    mapping = {
        "ready": ("Processed", "ds-status-ready"),
        "analysed": ("Analysed", "ds-status-ready"),
        "ocr_required": ("OCR Required", "ds-status-warn"),
        "empty": ("No Text", "ds-status-warn"),
        "corrupted": ("Corrupted", "ds-status-err"),
        "invalid": ("Invalid", "ds-status-err"),
    }
    label, css_class = mapping.get(status, (status.title(), "ds-status-warn"))
    return f'<span class="ds-status {css_class}">{html.escape(label)}</span>'


def render_chip_group(items: list[str], variant: str = "default") -> None:
    """Render a clean wrapping group of pill tags."""
    if not items:
        st.markdown('<span class="ds-muted">None identified.</span>', unsafe_allow_html=True)
        return
    st.markdown(build_chips_html(items, variant=variant), unsafe_allow_html=True)


def build_chips_html(items: list[str], variant: str = "default") -> str:
    """Return HTML string for wrapping pill tags (safe to embed inside card HTML)."""
    if not items:
        return '<span class="ds-muted">None identified.</span>'
    extra_cls = {
        "peach": " ds-pill-peach",
        "rose": " ds-pill-rose",
    }.get(variant, "")
    chips = "".join(f'<span class="ds-pill{extra_cls}">{html.escape(str(item))}</span>' for item in items)
    return f'<div style="margin: 4px 0 2px 0;">{chips}</div>'


def render_chip_card(
    title: str,
    items: list[str],
    variant: str = "default",
    subtitle: str = "",
    min_height: int | None = None,
) -> None:
    """Render a single self-contained white card containing a heading and pill tags."""
    sub_html = f' <span class="ds-muted" style="font-weight:400;">{html.escape(subtitle)}</span>' if subtitle else ""
    chips_html = build_chips_html(items, variant=variant)
    height_css = f"min-height:{min_height}px;" if min_height else "height:100%;"
    card_html = (
        f'<div class="ds-card" style="{height_css}">'
        f'<div class="ds-card-title">{html.escape(title)}{sub_html}</div>'
        f'{chips_html}</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def short_label(text: str, max_len: int = 20) -> str:
    """Truncate long filenames cleanly for charts, legends, and compact card titles."""
    clean = str(text or "")
    if clean.lower().endswith(".pdf"):
        clean = clean[:-4]
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip("_- ") + "…"


def render_callout(message: str, kind: str = "info") -> None:
    """Render a styled notice box matching the pastel theme."""
    cls = {
        "warn": "ds-callout ds-callout-warn",
        "error": "ds-callout ds-callout-err",
    }.get(kind, "ds-callout")
    st.markdown(f'<div class="{cls}">{html.escape(message)}</div>', unsafe_allow_html=True)


def style_plotly_figure(fig, height: int = 340, title: str = "", bottom_legend: bool = False):
    """Apply consistent warm-ivory typography, generous margins, and colors to Plotly figures."""
    bottom_margin = 76 if bottom_legend else 48
    top_margin = 54 if title else 28
    layout_kwargs = dict(
        title=dict(
            text=title,
            font=dict(size=13, color=PALETTE["text_main"], family="Inter, sans-serif"),
            x=0.02,
            xanchor="left",
            y=0.96,
        )
        if title
        else None,
        paper_bgcolor=PALETTE["bg_card"],
        plot_bgcolor=PALETTE["bg_card"],
        font=dict(family="Inter, sans-serif", color=PALETTE["text_main"], size=11),
        height=height,
        margin=dict(l=46, r=28, t=top_margin, b=bottom_margin),
        colorway=CHART_COLORS,
        hoverlabel=dict(
            bgcolor=PALETTE["bg_card"],
            bordercolor=PALETTE["border"],
            font=dict(color=PALETTE["text_main"], family="Inter, sans-serif"),
        ),
    )
    if bottom_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=PALETTE["text_muted"]),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#F5EAE7",
        linecolor=PALETTE["border"],
        tickfont=dict(color=PALETTE["text_muted"], size=10.5),
        title_font=dict(color=PALETTE["text_muted"], size=11),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F5EAE7",
        linecolor=PALETTE["border"],
        tickfont=dict(color=PALETTE["text_muted"], size=10.5),
        title_font=dict(color=PALETTE["text_muted"], size=11),
        automargin=True,
    )
    return fig


def get_logo_path() -> str | None:
    """Locate assets/logo.png relative to the project root."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "assets", "logo.png")
    return path if os.path.exists(path) else None
