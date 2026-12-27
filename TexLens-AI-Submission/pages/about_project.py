"""About Project page explaining architecture, algorithms, and limitations."""

from __future__ import annotations

import streamlit as st

from src.ui_utils import render_page_header

render_page_header(
    breadcrumb_current="About Project",
    title="About TexLens AI",
    subtitle="System architecture, model choices, improvements and project scope.",
)

st.info(
    "**Scope Notice:** TexLens AI is a **visual similarity search** application that retrieves "
    "visually and colour-similar fabric patterns from an indexed catalogue. It is **not** a "
    "physical fiber-composition identifier or fabric authentication system."
)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="tex-section-title">Overview &amp; Problem Statement</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tex-card tex-muted">
            <p style="margin-top:0;"><strong style="color:#F8FAFC;">Problem:</strong> Apparel designers
            and textile sourcing teams work with large swatch collections where text labels are often
            incomplete or inconsistent across suppliers.</p>
            <p><strong style="color:#F8FAFC;">Objective:</strong> Build a CPU-friendly visual similarity
            search system that indexes real fabric/pattern imagery with pre-trained CLIP embeddings,
            supports exact FAISS retrieval, and lets users blend in HSV colour matching.</p>
            <p style="margin-bottom:0;"><strong style="color:#F8FAFC;">Author:</strong> Sri Varshini R<br/>
            AI/ML Engineer Internship Assessment<br/>
            LabhTex Consulting LLP</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="tex-section-title">Core Algorithms &amp; Concepts</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tex-card tex-muted">
            <p style="margin-top:0;"><strong style="color:#F8FAFC;">CLIP (openai/clip-vit-base-patch32):</strong>
            Pre-trained vision-language transformer projecting images into a 512-D semantic space.</p>
            <p><strong style="color:#F8FAFC;">Cosine Similarity &amp; L2 Normalization:</strong>
            Scaling each embedding to unit length makes inner product equal cosine similarity.</p>
            <p><strong style="color:#F8FAFC;">FAISS IndexFlatIP:</strong>
            Vector similarity search library performing exact inner-product search in milliseconds on CPU.</p>
            <p><strong style="color:#F8FAFC;">HSV Colour Histograms:</strong>
            OpenCV RGB→HSV conversion with 16×16 Hue-Saturation bins (L1-normalized), compared via
            histogram intersection in [0, 1].</p>
            <p style="margin-bottom:0;"><strong style="color:#F8FAFC;">Hybrid Ranking:</strong>
            Retrieves top-50 CLIP candidates and re-ranks with
            <code>hybrid = w_v × ((cos + 1)/2) + w_c × hist_intersection</code>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown('<div class="tex-section-title">Offline &amp; Online Architecture</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tex-card">
            <div style="font-size:0.74rem; font-weight:700; color:#14B8A6; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.45rem;">
                Offline Indexing Workflow
            </div>
            <div style="padding:0.6rem 0.75rem; background:#0B1120; border:1px solid #334155; border-radius:8px; font-size:0.84rem; color:#F8FAFC; margin-bottom:0.85rem;">
                Dataset (800 images) → SHA-256 Deduplication → RGB Preprocessing →
                <strong>CLIP 512-D + L2 Norm</strong> → <code>fabric.index</code><br/>
                <span style="color:#94A3B8; font-size:0.78rem;">Parallel pipeline: RGB → HSV 16×16 L1 Hist → <code>color_features.npy</code></span>
            </div>
            <div style="font-size:0.74rem; font-weight:700; color:#14B8A6; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.45rem;">
                Online Search Workflow
            </div>
            <div style="padding:0.6rem 0.75rem; background:#0B1120; border:1px solid #334155; border-radius:8px; font-size:0.84rem; color:#F8FAFC;">
                User Upload → Validate &amp; RGB → Query CLIP Embedding (+ HSV Hist) →
                FAISS Retrieval (Top-5 / Top-50) → Optional Colour Re-ranking → Top-5 Cards
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="tex-section-title">Technology Selection &amp; Improvements</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tex-card tex-muted">
            <p style="margin-top:0;"><strong style="color:#F8FAFC;">Stack:</strong> Python, PyTorch (CPU),
            Hugging Face Transformers, FAISS-CPU, OpenCV, Pillow, NumPy, Pandas, Plotly, Streamlit.</p>
            <p><strong style="color:#F8FAFC;">Comparisons:</strong> CLIP ViT-B/32 vs. SigLIP (lower CPU
            token count for 32×32 patches); FAISS IndexFlatIP vs. Chroma (simpler exact search for
            800 static items). See <code>reports/technology_comparison.md</code>.</p>
            <p><strong style="color:#F8FAFC;">Implemented Improvement:</strong> Hybrid CLIP + HSV colour
            histogram re-ranking with honest Precision@5 evaluation (<code>reports/improvement_report.md</code>).</p>
            <p style="margin-bottom:0;"><strong style="color:#F8FAFC;">Future Improvements:</strong>
            Textile-specific LoRA/contrastive fine-tuning and approximate FAISS HNSW indexing for
            100,000+ SKU catalogues.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="tex-section-title">Assumptions &amp; Limitations</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="tex-card tex-muted">
            <ul style="margin:0; padding-left:1.2rem;">
                <li>Dataset uses DTD v1.0.1 surface pattern categories rather than fiber content or GSM metadata.</li>
                <li>Global HSV histograms ignore spatial colour layout and are sensitive to lighting shifts.</li>
                <li>Similarity scores are ranking metrics, not calibrated probabilities or accuracy scores.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
