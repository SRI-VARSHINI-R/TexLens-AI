"""Overview Dashboard page for TexLens AI."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui_utils import (
    get_index_manifest,
    get_metadata,
    get_readiness_summary,
    render_metric_card,
    render_missing_artifacts_notice,
    render_page_header,
)

render_page_header(
    breadcrumb_current="Overview",
    title="Textile Intelligence Dashboard",
    subtitle="Discover visually similar fabrics with AI-powered search.",
)

readiness = get_readiness_summary()
if not readiness["artifacts_ready"]:
    render_missing_artifacts_notice(
        {
            k: readiness[k]
            for k in (
                "metadata_csv",
                "faiss_index",
                "embeddings_npy",
                "color_features_npy",
                "index_manifest",
            )
        }
    )
    st.stop()

metadata_df = get_metadata()
manifest = get_index_manifest()

indexed_count = int(manifest.get("indexed_image_count", len(metadata_df)))
embedding_dim = int(manifest.get("embedding_dimension", 0))
index_type = str(manifest.get("index_type", "Unknown"))
category_count = int(metadata_df["category"].nunique()) if "category" in metadata_df.columns else 0

# Section 2: Five equally sized metric cards
m1, m2, m3, m4, m5 = st.columns(5, gap="medium")
with m1:
    render_metric_card("Indexed Fabrics", f"{indexed_count:,}", "Unique DTD images")
with m2:
    render_metric_card("Embedding Dim", f"{embedding_dim}", "CLIP L2-normalized")
with m3:
    render_metric_card("Fabric Categories", f"{category_count}", "Pattern classes")
with m4:
    render_metric_card("FAISS Index Type", index_type, "Exact cosine search")
with m5:
    avail_imgs = readiness["available_images"]
    tot_imgs = readiness["indexed_count"]
    if readiness["all_ready"]:
        render_metric_card(
            "System Readiness",
            "",
            f"{avail_imgs}/{tot_imgs} images ready",
            badge_html='<span class="tex-badge tex-badge-success">● Ready</span>',
        )
    else:
        render_metric_card(
            "System Readiness",
            "",
            f"{avail_imgs}/{tot_imgs} images found",
            badge_html='<span class="tex-badge tex-badge-warning">● Images Missing</span>',
        )

# Section 3: Compact visual search call-to-action banner
with st.container(border=True):
    cta_left, cta_right = st.columns([4, 1.3], gap="medium", vertical_alignment="center")
    with cta_left:
        st.markdown(
            """
            <div class="tex-cta-title">Discover your next fabric match.</div>
            <div class="tex-cta-desc">
                Upload a reference image and explore visually similar textile patterns.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cta_right:
        if st.button(
            "Start Visual Search",
            type="primary",
            icon=":material/image_search:",
            width="stretch",
        ):
            st.switch_page("pages/visual_search.py")

# Section 4: Two-column compact dashboard layout
left_col, right_col = st.columns([1.45, 1], gap="large")

with left_col:
    st.markdown('<div class="tex-section-title">Dataset Category Distribution</div>', unsafe_allow_html=True)
    cat_counts = (
        metadata_df["category"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Images")
        .sort_values("Category")
    )
    fig = px.bar(
        cat_counts,
        x="Category",
        y="Images",
        text="Images",
        color_discrete_sequence=["#14B8A6"],
    )
    fig.update_layout(
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font=dict(color="#F8FAFC", family="Inter, sans-serif", size=11),
        xaxis=dict(title="", tickangle=-22, gridcolor="rgba(51,65,85,0.35)"),
        yaxis=dict(
            title="Images",
            gridcolor="rgba(51,65,85,0.35)",
            range=[0, int(cat_counts["Images"].max()) * 1.22],
        ),
        margin=dict(l=12, r=12, t=12, b=16),
        height=265,
        showlegend=False,
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color="#CBD5E1", size=10),
        marker_line_width=0,
    )
    st.plotly_chart(fig, width="stretch")

with right_col:
    st.markdown('<div class="tex-section-title">How Visual Search Works</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tex-card" style="min-height: 265px; display:flex; flex-direction:column; justify-content:center;">
            <div class="tex-step">
                <div class="tex-step-num">1</div>
                <div class="tex-step-text"><strong>Image upload</strong> — <span class="tex-step-sub">JPG, JPEG, or PNG reference</span></div>
            </div>
            <div class="tex-step">
                <div class="tex-step-num">2</div>
                <div class="tex-step-text"><strong>Image preprocessing</strong> — <span class="tex-step-sub">EXIF fix &amp; RGB conversion</span></div>
            </div>
            <div class="tex-step">
                <div class="tex-step-num">3</div>
                <div class="tex-step-text"><strong>CLIP embedding</strong> — <span class="tex-step-sub">512-D L2-normalized vector</span></div>
            </div>
            <div class="tex-step">
                <div class="tex-step-num">4</div>
                <div class="tex-step-text"><strong>FAISS retrieval</strong> — <span class="tex-step-sub">Exact cosine candidates</span></div>
            </div>
            <div class="tex-step">
                <div class="tex-step-num">5</div>
                <div class="tex-step-text"><strong>Hybrid ranking</strong> — <span class="tex-step-sub">Optional HSV colour blend</span></div>
            </div>
            <div class="tex-step">
                <div class="tex-step-num">6</div>
                <div class="tex-step-text"><strong>Top-five results</strong> — <span class="tex-step-sub">Ranked matches &amp; latency</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
