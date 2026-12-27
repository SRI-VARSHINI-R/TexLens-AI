"""Shared SaaS design system, custom header, sidebar navigation, and cached loaders.

Uses lazy imports inside cached functions so the Streamlit shell, Overview,
Fabric Gallery, Evaluation, and About pages render immediately without waiting
for heavy ML libraries (PyTorch, Transformers, FAISS, OpenCV) to import.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from config import (
    BASE_DIR,
    COLOR_FEATURES_PATH,
    EMBEDDINGS_PATH,
    EVALUATION_CSV_PATH,
    EVALUATION_REPORT_PATH,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
    METADATA_PATH,
    THUMBNAILS_DIR,
)

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from src.embedding import ImageEmbedder
    from src.vector_store import VectorStore

logger = logging.getLogger("texlens_ai")

LOGO_SVG_PATH: Path = BASE_DIR / "assets" / "texlens_logo.svg"
APP_VERSION: str = "v1.0.0"

GLOBAL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }

    /* Hide default Streamlit branding & developer chrome while preserving sidebar toggle */
    #MainMenu,
    footer,
    [data-testid="stDeployButton"],
    [data-testid="stAppDeployButton"],
    [data-testid="stDecoration"],
    [data-testid="stMainMenu"],
    [data-testid="stToolbarActions"],
    [data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* Keep header minimal & transparent so sidebar expand/collapse remains usable */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        height: 2.1rem !important;
        min-height: 2.1rem !important;
    }

    /* Eliminate excessive top whitespace above main content */
    .main .block-container,
    [data-testid="stMainBlockContainer"],
    .stMainBlockContainer {
        padding-top: 1.05rem !important;
        padding-bottom: 1.75rem !important;
        padding-left: 1.85rem !important;
        padding-right: 1.85rem !important;
        max-width: 1440px !important;
    }

    /* Sidebar container — compact width and tight top padding */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1E293B !important;
        width: 248px !important;
        min-width: 240px !important;
    }
    section[data-testid="stSidebar"][aria-expanded="false"] {
        width: 0 !important;
        min-width: 0 !important;
    }
    section[data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {
        padding-top: 0.75rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-bottom: 0.75rem !important;
    }
    [data-testid="stSidebarHeader"] {
        height: 1.75rem !important;
        min-height: 1.75rem !important;
        padding-top: 0.25rem !important;
        padding-bottom: 0 !important;
    }

    /* Sidebar branding block */
    .tex-brand-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0 0.1rem 0.15rem 0.1rem;
    }
    .tex-brand-logo {
        width: 34px;
        height: 34px;
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .tex-brand-logo svg {
        width: 34px;
        height: 34px;
    }
    .tex-brand-name {
        font-size: 1.12rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .tex-brand-tagline {
        font-size: 0.7rem;
        color: #94A3B8;
        font-weight: 500;
        line-height: 1.25;
        margin-top: 0.08rem;
    }
    .tex-sidebar-divider {
        border: 0;
        border-top: 1px solid #334155;
        margin: 0.68rem 0 0.68rem 0;
    }
    .tex-sidebar-section {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #64748B;
        text-transform: uppercase;
        padding: 0 0.25rem 0.35rem 0.25rem;
    }

    /* Compact custom sidebar navigation links (~38px height) */
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
        border-radius: 8px;
        padding: 0.42rem 0.65rem;
        min-height: 38px;
        margin-bottom: 0.12rem;
        border: 1px solid transparent;
        color: #CBD5E1;
        font-size: 0.87rem;
        font-weight: 500;
        transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] span,
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p {
        color: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
        background-color: #1E293B;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover span,
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover p {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
        background-color: rgba(20, 184, 166, 0.16);
        border: 1px solid rgba(20, 184, 166, 0.4);
        color: #14B8A6;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] span,
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] p {
        color: #14B8A6 !important;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] {
        font-size: 1.05rem !important;
        color: inherit !important;
    }

    /* Harden dark theme for widgets/inputs even if config.toml is missing on cloud */
    label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"] p,
    [data-testid="stRadio"] label p,
    [data-testid="stRadio"] span {
        color: #E2E8F0 !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #94A3B8 !important;
        opacity: 1 !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] span,
    [data-testid="stSelectbox"] div[data-baseweb="select"] svg {
        color: #F8FAFC !important;
        fill: #CBD5E1 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
    }
    ul[role="listbox"] li,
    div[role="option"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
    }
    ul[role="listbox"] li:hover,
    div[role="option"]:hover,
    div[role="option"][aria-selected="true"] {
        background-color: rgba(20, 184, 166, 0.2) !important;
        color: #F8FAFC !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #1E293B !important;
        border: 1px dashed #475569 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] section *,
    [data-testid="stFileUploader"] small {
        color: #CBD5E1 !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #0B1120 !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"],
    [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: #CBD5E1 !important;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }
    .stButton > button:disabled {
        background-color: #1E293B !important;
        border-color: #334155 !important;
        color: #64748B !important;
        opacity: 0.75 !important;
    }
    /* Sidebar collapse/expand icon visibility on dark background */
    header[data-testid="stHeader"] button,
    [data-testid="stSidebarCollapseButton"] button {
        color: #CBD5E1 !important;
    }

    .tex-sidebar-status {
        background-color: #0B1120;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.6rem 0.78rem;
        margin-top: 0.25rem;
    }
    .tex-status-row {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .tex-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }
    .tex-sidebar-footer {
        font-size: 0.7rem;
        color: #64748B;
        margin-top: 0.55rem;
        padding: 0 0.12rem;
        line-height: 1.4;
    }

    /* Compact custom application top header (48px) */
    .tex-app-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        height: 48px;
        padding: 0 1rem;
        margin-bottom: 1rem;
        background-color: #111827;
        border: 1px solid #1E293B;
        border-bottom: 1px solid #334155;
        border-radius: 10px;
    }
    .tex-header-crumb {
        font-size: 0.82rem;
        font-weight: 500;
        color: #94A3B8;
    }
    .tex-header-crumb strong {
        color: #F8FAFC;
        font-weight: 600;
    }
    .tex-header-status {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
    }

    /* Main page headings (compact SaaS scale) */
    .tex-page-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.025em;
        line-height: 1.18;
        margin: 0;
    }
    .tex-page-subtitle {
        font-size: 0.9rem;
        color: #94A3B8;
        margin-top: 0.22rem;
        margin-bottom: 1rem;
        line-height: 1.4;
    }
    .tex-section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.1rem;
        margin-bottom: 0.55rem;
        letter-spacing: -0.01em;
    }

    /* Cards */
    .tex-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.65rem;
    }
    .tex-metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        min-height: 92px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .tex-metric-label {
        color: #94A3B8;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .tex-metric-value {
        color: #F8FAFC;
        font-size: 1.5rem;
        font-weight: 700;
        line-height: 1.15;
        margin: 0.22rem 0 0.08rem 0;
    }
    .tex-metric-sub {
        color: #64748B;
        font-size: 0.74rem;
    }

    /* Compact CTA banner container styling */
    .tex-cta-box {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-left: 3px solid #14B8A6;
        border-radius: 10px;
        padding: 0.78rem 1.1rem;
    }
    .tex-cta-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
    }
    .tex-cta-desc {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-top: 0.14rem;
    }

    /* Badges */
    .tex-badge {
        display: inline-block;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        background-color: rgba(20, 184, 166, 0.14);
        color: #14B8A6;
        border: 1px solid rgba(20, 184, 166, 0.35);
    }
    .tex-badge-success {
        background-color: rgba(34, 197, 94, 0.14);
        color: #22C55E;
        border: 1px solid rgba(34, 197, 94, 0.35);
    }
    .tex-badge-warning {
        background-color: rgba(245, 158, 11, 0.14);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .tex-badge-error {
        background-color: rgba(239, 68, 68, 0.14);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .tex-badge-slate {
        background-color: rgba(148, 163, 184, 0.14);
        color: #CBD5E1;
        border: 1px solid #475569;
    }

    /* Subtle progress bar inside result cards */
    .tex-score-bar-bg {
        width: 100%;
        height: 5px;
        background-color: #0B1120;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.18rem 0 0.38rem 0;
    }
    .tex-score-bar-fill {
        height: 100%;
        background-color: #14B8A6;
        border-radius: 999px;
    }
    .tex-score-bar-fill-muted {
        height: 100%;
        background-color: #64748B;
        border-radius: 999px;
    }

    /* Compact workflow steps */
    .tex-step {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.45rem;
    }
    .tex-step:last-child {
        margin-bottom: 0;
    }
    .tex-step-num {
        width: 21px;
        height: 21px;
        border-radius: 5px;
        background-color: rgba(20, 184, 166, 0.16);
        border: 1px solid rgba(20, 184, 166, 0.35);
        color: #14B8A6;
        font-size: 0.7rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .tex-step-text {
        font-size: 0.83rem;
        color: #F8FAFC;
        line-height: 1.3;
    }
    .tex-step-sub {
        font-size: 0.74rem;
        color: #94A3B8;
    }

    /* Consistent buttons */
    .stButton > button[kind="primary"] {
        background-color: #14B8A6;
        border: 1px solid #14B8A6;
        color: #0B1120;
        font-weight: 700;
        border-radius: 8px;
        min-height: 38px;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0D9488;
        border-color: #0D9488;
        color: #F8FAFC;
    }
    .stButton > button[kind="secondary"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        color: #F8FAFC;
        border-radius: 8px;
        min-height: 38px;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #14B8A6;
        color: #14B8A6;
    }

    div[data-testid="stImage"] img {
        border-radius: 8px;
        object-fit: cover;
    }

    .tex-muted {
        color: #94A3B8;
        font-size: 0.86rem;
        line-height: 1.48;
    }
    .tex-result-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.65rem;
        margin-top: 0.3rem;
    }
    .tex-gallery-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.5rem 0.65rem;
        margin-top: 0.25rem;
        margin-bottom: 0.7rem;
    }
</style>
"""


def inject_theme_css() -> None:
    """Apply the TexLens AI global dark navy and teal design system."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def _load_logo_svg() -> str:
    """Load the local textile-inspired SVG logo markup."""
    if LOGO_SVG_PATH.is_file():
        return LOGO_SVG_PATH.read_text(encoding="utf-8")
    return ""


def check_system_readiness() -> dict[str, bool]:
    """Check whether all required dataset and index artifacts exist on disk."""
    summary = get_readiness_summary()
    return {
        "metadata_csv": summary["metadata_csv"],
        "faiss_index": summary["faiss_index"],
        "embeddings_npy": summary["embeddings_npy"],
        "color_features_npy": summary["color_features_npy"],
        "index_manifest": summary["index_manifest"],
        "dataset_images": summary["images_complete"],
    }


@st.cache_data(show_spinner=False, ttl=60)
def get_readiness_summary() -> dict[str, Any]:
    """Compute genuine readiness status including actual accessible image counts."""
    checks = {
        "metadata_csv": METADATA_PATH.is_file(),
        "faiss_index": FAISS_INDEX_PATH.is_file(),
        "embeddings_npy": EMBEDDINGS_PATH.is_file(),
        "color_features_npy": COLOR_FEATURES_PATH.is_file(),
        "index_manifest": INDEX_METADATA_PATH.is_file(),
    }
    indexed_count = 0
    available_images = 0
    if checks["metadata_csv"]:
        import pandas as pd

        df = pd.read_csv(METADATA_PATH)
        indexed_count = len(df)
        for _, row in df.iterrows():
            rel = str(row.get("relative_path", ""))
            fname = str(row.get("filename", ""))
            if rel and (BASE_DIR / rel).is_file():
                available_images += 1
            elif fname and (THUMBNAILS_DIR / fname).is_file():
                available_images += 1

    images_complete = indexed_count > 0 and available_images == indexed_count
    artifacts_ready = all(checks.values())
    all_ready = artifacts_ready and images_complete

    return {
        **checks,
        "indexed_count": indexed_count,
        "available_images": available_images,
        "images_complete": images_complete,
        "artifacts_ready": artifacts_ready,
        "all_ready": all_ready,
    }


def render_sidebar(nav_items: list[tuple[Any, str, str]]) -> None:
    """Render the sidebar in the exact required top-to-bottom SaaS order."""
    logo_svg = _load_logo_svg()
    summary = get_readiness_summary()
    all_ready = summary["all_ready"]
    artifacts_ready = summary["artifacts_ready"]
    avail = summary["available_images"]
    total = summary["indexed_count"]

    with st.sidebar:
        st.markdown(
            f"""
            <div class="tex-brand-wrap">
                <div class="tex-brand-logo">{logo_svg}</div>
                <div>
                    <div class="tex-brand-name">TexLens AI</div>
                    <div class="tex-brand-tagline">Intelligent Textile Visual Search</div>
                </div>
            </div>
            <hr class="tex-sidebar-divider" />
            <div class="tex-sidebar-section">WORKSPACE</div>
            """,
            unsafe_allow_html=True,
        )

        for page_obj, label, icon in nav_items:
            st.page_link(page_obj, label=label, icon=icon, width="stretch")

        st.markdown('<hr class="tex-sidebar-divider" />', unsafe_allow_html=True)

        if all_ready:
            dot_color = "#22C55E"
            status_text = "System Ready"
            status_sub = f"{avail}/{total} images · Index Ready"
        elif artifacts_ready:
            dot_color = "#F59E0B"
            status_text = "Images Missing"
            status_sub = f"{avail}/{total} images available"
        else:
            dot_color = "#EF4444"
            status_text = "Setup Required"
            status_sub = "Required index artifacts missing"

        st.markdown(
            f"""
            <div class="tex-sidebar-status">
                <div class="tex-status-row" style="color: {dot_color};">
                    <span class="tex-dot" style="background-color: {dot_color};"></span>
                    {status_text}
                </div>
                <div style="font-size: 0.72rem; color: #94A3B8; margin-top: 0.18rem;">
                    {status_sub}<br/>CLIP lazy-loaded on CPU
                </div>
            </div>
            <div class="tex-sidebar-footer">
                TexLens AI {APP_VERSION}<br/>
                CLIP ViT-B/32 · FAISS IndexFlatIP
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page_header(breadcrumb_current: str, title: str, subtitle: str) -> None:
    """Render a compact 48px app header bar followed by the page title and subtitle."""
    summary = get_readiness_summary()
    if summary["all_ready"]:
        status_color = "#22C55E"
        status_bg = "rgba(34, 197, 94, 0.12)"
        status_border = "rgba(34, 197, 94, 0.35)"
        status_label = "Index Ready · CLIP Lazy"
    elif summary["artifacts_ready"]:
        status_color = "#F59E0B"
        status_bg = "rgba(245, 158, 11, 0.12)"
        status_border = "rgba(245, 158, 11, 0.35)"
        status_label = f"Images: {summary['available_images']}/{summary['indexed_count']}"
    else:
        status_color = "#EF4444"
        status_bg = "rgba(239, 68, 68, 0.12)"
        status_border = "rgba(239, 68, 68, 0.35)"
        status_label = "Setup Required"

    st.markdown(
        f"""
        <div class="tex-app-header">
            <div class="tex-header-crumb">Workspace / <strong>{breadcrumb_current}</strong></div>
            <div class="tex-header-status" style="color:{status_color}; background:{status_bg}; border:1px solid {status_border};">
                <span class="tex-dot" style="background-color:{status_color};"></span>
                {status_label}
            </div>
        </div>
        <h1 class="tex-page-title">{title}</h1>
        <div class="tex-page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    sublabel: str = "",
    badge_html: str = "",
) -> None:
    """Render a uniform-height dark navy metric card."""
    display_val = badge_html if badge_html else value
    sub_html = f'<div class="tex-metric-sub">{sublabel}</div>' if sublabel else ""
    st.markdown(
        f"""
        <div class="tex-metric-card">
            <div class="tex-metric-label">{label}</div>
            <div class="tex-metric-value">{display_val}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_artifacts_notice(status: dict[str, bool]) -> None:
    """Show clear setup instructions if any required artifact is missing."""
    missing = [name for name, ok in status.items() if not ok]
    st.error(
        f"System is not ready. Missing artifact(s): {', '.join(missing)}.\n\n"
        "Run the following commands in your project terminal:\n"
        "```bash\n"
        "python -m scripts.prepare_dataset\n"
        "python -m scripts.build_index\n"
        "```"
    )


def render_score_bar(value_0_to_1: float, muted: bool = False) -> str:
    """Return HTML for a subtle progress bar clamped to [0, 100]%."""
    pct = max(0.0, min(100.0, float(value_0_to_1) * 100.0))
    fill_cls = "tex-score-bar-fill-muted" if muted else "tex-score-bar-fill"
    return (
        f'<div class="tex-score-bar-bg">'
        f'<div class="{fill_cls}" style="width: {pct:.1f}%;"></div>'
        f"</div>"
    )


@st.cache_resource(show_spinner="Loading CLIP vision model (openai/clip-vit-base-patch32)...")
def get_embedder() -> "ImageEmbedder":
    """Load and cache the pre-trained CLIP ImageEmbedder once per server process."""
    from src.embedding import ImageEmbedder

    return ImageEmbedder()


@st.cache_data(show_spinner=False)
def get_metadata() -> "pd.DataFrame":
    """Load and cache dataset metadata.csv."""
    from src.dataset import load_metadata

    return load_metadata(METADATA_PATH)


@st.cache_data(show_spinner=False)
def get_index_manifest() -> dict[str, Any]:
    """Load and cache artifacts/index_metadata.json."""
    return json.loads(INDEX_METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading FAISS vector index...")
def get_vector_store() -> "VectorStore":
    """Load and cache the FAISS IndexFlatIP store."""
    from src.vector_store import VectorStore

    df = get_metadata()
    return VectorStore.load(df, index_path=FAISS_INDEX_PATH, manifest_path=INDEX_METADATA_PATH)


@st.cache_resource(show_spinner="Loading precomputed HSV colour features...")
def get_color_features() -> "np.ndarray":
    """Load and cache precomputed HSV colour histograms."""
    from src.color_features import load_color_features

    return load_color_features(COLOR_FEATURES_PATH)


@st.cache_data(show_spinner=False)
def get_evaluation_summary() -> dict[str, Any] | None:
    """Load and cache reports/evaluation_summary.json if available."""
    if not EVALUATION_REPORT_PATH.is_file():
        return None
    return json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_evaluation_df() -> "pd.DataFrame | None":
    """Load and cache reports/evaluation_results.csv if available."""
    if not EVALUATION_CSV_PATH.is_file():
        return None
    import pandas as pd

    return pd.read_csv(EVALUATION_CSV_PATH)


def get_abs_image_path(relative_path: str) -> Path:
    """Resolve an indexed image path cross-platform, preferring originals with thumbnail fallback."""
    normalized = str(relative_path).replace("\\", "/")
    orig_path = BASE_DIR / Path(normalized)
    if orig_path.is_file():
        return orig_path
    thumb_path = THUMBNAILS_DIR / Path(normalized).name
    if thumb_path.is_file():
        return thumb_path
    return orig_path
