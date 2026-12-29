"""DocuSense AI - Main Streamlit Application Entry Point."""

from __future__ import annotations

import base64
import streamlit as st

from modules.ai_service import get_ai_status
from modules.entity_extractor import check_spacy_status
from modules.state import NAV_PAGES, init_session_state
from modules.ui_theme import apply_custom_theme, get_logo_path

from views.about import render_about
from views.analytics import render_analytics
from views.ask_document import render_ask_document
from views.compare_documents import render_compare_documents
from views.dashboard import render_dashboard
from views.document_analysis import render_document_analysis
from views.upload_documents import render_upload_documents

# Must be the very first Streamlit call.
st.set_page_config(
    page_title="DocuSense AI — Intelligent Document Analysis",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _logo_data_uri() -> str | None:
    """Encode assets/logo.png as a base64 data URI for clean HTML sidebar alignment."""
    path = get_logo_path()
    if not path:
        return None
    try:
        with open(path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


def _render_sidebar() -> str:
    """Render the fixed blush sidebar with logo, tagline, navigation, and live engine status."""
    with st.sidebar:
        logo_uri = _logo_data_uri()
        if logo_uri:
            img_html = f'<img src="{logo_uri}" alt="DocuSense AI" width="38" height="38" style="border-radius:10px;" />'
        else:
            img_html = '<div style="width:38px;height:38px;border-radius:10px;background:#C9828A;"></div>'

        st.markdown(
            f"""
            <div class="ds-brand-row">
                {img_html}
                <div>
                    <div class="ds-brand-title">DocuSense AI</div>
                </div>
            </div>
            <div class="ds-brand-tagline">Understand Documents. Discover Insights.</div>
            <div class="ds-nav-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        current_page = st.session_state["current_page"]
        for page in NAV_PAGES:
            is_active = current_page == page
            if st.button(
                page,
                key=f"nav_{page}",
                type="primary" if is_active else "secondary",
                width='stretch',
            ):
                if current_page != page:
                    st.session_state["current_page"] = page
                    st.rerun()

        # Subtle real-time engine readiness indicator (never displays API keys)
        ai_status = get_ai_status()
        spacy_status = check_spacy_status()
        ai_dot = "ds-dot-on" if ai_status["ready"] else "ds-dot-off"
        sp_dot = "ds-dot-on" if spacy_status["available"] else "ds-dot-off"
        ai_lbl = f"Gemini ready ({ai_status['model']})" if ai_status["ready"] else "Gemini key not set"
        sp_lbl = "spaCy NER ready" if spacy_status["available"] else "spaCy model missing"

        st.markdown(
            f"""
            <div class="ds-sidebar-status">
                <div style="font-weight:600; color:#49363D; margin-bottom:4px;">System Status</div>
                <div><span class="ds-dot {ai_dot}"></span>{ai_lbl}</div>
                <div style="margin-top:2px;"><span class="ds-dot {sp_dot}"></span>{sp_lbl}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["current_page"]


def main() -> None:
    """Bootstrap theme, state, sidebar navigation, and active page view."""
    apply_custom_theme()
    init_session_state()

    active_page = _render_sidebar()

    page_router = {
        "Dashboard": render_dashboard,
        "Upload Documents": render_upload_documents,
        "Document Analysis": render_document_analysis,
        "Ask Your Document": render_ask_document,
        "Compare Documents": render_compare_documents,
        "Analytics": render_analytics,
        "About Project": render_about,
    }
    page_fn = page_router.get(active_page, render_dashboard)
    page_fn()


if __name__ == "__main__":
    main()
