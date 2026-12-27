"""Visual Search page supporting Baseline, Hybrid, and Before/After Comparison."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import streamlit as st

from config import DEFAULT_VISUAL_WEIGHT, MAX_IMAGE_FILE_SIZE_MB
from src.preprocessing import InvalidImageError, load_and_preprocess_image
from src.ui_utils import (
    get_abs_image_path,
    get_color_features,
    get_embedder,
    get_metadata,
    get_readiness_summary,
    get_vector_store,
    render_missing_artifacts_notice,
    render_page_header,
    render_score_bar,
)

logger = logging.getLogger("texlens_ai")

render_page_header(
    breadcrumb_current="Visual Search",
    title="Visual Search",
    subtitle="Find visually similar textile designs from the indexed collection.",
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
if not readiness["images_complete"]:
    st.warning(
        f"Only **{readiness['available_images']} / {readiness['indexed_count']}** display images "
        "were found in `data/images/` or `data/thumbnails/`. Search scores still use the "
        "real FAISS index, but missing images cannot be previewed."
    )


def _render_result_cards(results: list[dict[str, Any]], mode_label: str) -> None:
    """Render top-5 matching fabric cards with score progress indicators."""
    if not results:
        st.info("No matching fabrics were returned for this query.")
        return

    cols = st.columns(5, gap="medium")
    for col, item in zip(cols, results):
        with col:
            img_path = get_abs_image_path(item["relative_path"])
            if img_path.is_file():
                st.image(str(img_path), width="stretch")
            else:
                st.warning("Image missing")

            rank_change_html = ""
            rc = item.get("rank_change")
            if rc:
                badge_cls = "tex-badge-slate"
                if rc == "New in Top 5" or rc.startswith("+"):
                    badge_cls = "tex-badge-success"
                elif rc.startswith("-"):
                    badge_cls = "tex-badge-warning"
                rank_change_html = f' <span class="tex-badge {badge_cls}">{rc}</span>'

            if mode_label == "baseline":
                cos_val = float(item["cosine_similarity"])
                vis_scaled = float(item["visual_score"])
                score_block = (
                    f'<div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#94A3B8;">'
                    f"<span>Cosine Sim</span><strong style='color:#14B8A6;'>{cos_val:.4f}</strong></div>"
                    f"{render_score_bar(vis_scaled)}"
                    f'<div style="font-size:0.74rem; color:#94A3B8;">Visual (scaled): '
                    f'<code style="color:#CBD5E1;">{vis_scaled:.4f}</code></div>'
                )
            else:
                hyb_val = float(item["hybrid_score"])
                vis_val = float(item["visual_score"])
                col_val = float(item["color_score"])
                score_block = (
                    f'<div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#94A3B8;">'
                    f"<span>Hybrid Score</span><strong style='color:#14B8A6;'>{hyb_val:.4f}</strong></div>"
                    f"{render_score_bar(hyb_val)}"
                    f'<div style="display:flex; justify-content:space-between; font-size:0.72rem; color:#94A3B8;">'
                    f"<span>Visual</span><span style='color:#CBD5E1;'>{vis_val:.4f}</span></div>"
                    f"{render_score_bar(vis_val, muted=True)}"
                    f'<div style="display:flex; justify-content:space-between; font-size:0.72rem; color:#94A3B8;">'
                    f"<span>Colour (HSV)</span><span style='color:#CBD5E1;'>{col_val:.4f}</span></div>"
                    f"{render_score_bar(col_val, muted=True)}"
                )

            st.markdown(
                f"""
                <div class="tex-result-card">
                    <div style="margin-bottom: 0.4rem;">
                        <span class="tex-badge">#{item['rank']}</span>{rank_change_html}
                    </div>
                    <div style="font-weight: 700; font-size: 0.92rem; color: #F8FAFC;">{item['image_id']}</div>
                    <div style="font-size: 0.78rem; color: #94A3B8; margin-bottom: 0.5rem;">
                        Category: <strong style="color:#CBD5E1;">{item['category']}</strong>
                    </div>
                    {score_block}
                </div>
                """,
                unsafe_allow_html=True,
            )


# Track uploader reset key so "Clear / replace image" works cleanly
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<div class="tex-section-title">1. Upload Reference Fabric</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drag and drop a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        key=f"fabric_uploader_{st.session_state['uploader_key']}",
        help=f"Maximum file size: {MAX_IMAGE_FILE_SIZE_MB:.0f} MB. Uploaded images stay in memory only.",
    )

    valid_query_img = None
    query_bytes = None
    if uploaded_file is not None:
        query_bytes = uploaded_file.getvalue()
        size_kb = len(query_bytes) / 1024.0
        try:
            valid_query_img = load_and_preprocess_image(query_bytes)
            w, h = valid_query_img.size
            p_img, p_meta = st.columns([1, 1], gap="medium")
            with p_img:
                st.image(valid_query_img, width="stretch")
            with p_meta:
                st.markdown(
                    f"""
                    <div class="tex-card" style="margin-bottom: 0.65rem;">
                        <div class="tex-metric-label">Image Details</div>
                        <div style="font-size: 0.86rem; color: #F8FAFC; margin-top: 0.35rem; word-break: break-word;">
                            <strong>Filename:</strong> {uploaded_file.name}
                        </div>
                        <div style="font-size: 0.84rem; color: #94A3B8; margin-top: 0.25rem;">
                            <strong>Dimensions:</strong> {w} × {h} px<br/>
                            <strong>File size:</strong> {size_kb:.1f} KB<br/>
                            <strong>Colour mode:</strong> RGB
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Clear / Replace Image", icon=":material/close:", width="stretch"):
                    st.session_state["uploader_key"] += 1
                    st.session_state.pop("last_search_key", None)
                    st.session_state.pop("last_search_result", None)
                    st.rerun()
        except InvalidImageError as exc:
            st.error(f"Invalid image upload: {exc}")
            valid_query_img = None
    else:
        st.markdown(
            """
            <div class="tex-card" style="text-align: center; padding: 1.75rem 1rem;">
                <div style="font-size: 0.92rem; color: #CBD5E1; font-weight: 600;">No image selected</div>
                <div class="tex-muted" style="font-size: 0.82rem; margin-top: 0.25rem;">
                    Upload a textile swatch or pattern image above to preview it and enable search.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_col:
    st.markdown('<div class="tex-section-title">2. Search Configuration</div>', unsafe_allow_html=True)
    with st.container(border=True):
        mode_choice = st.radio(
            "Search Mode",
            options=[
                "Baseline CLIP Search",
                "Hybrid Visual + Colour Search",
                "Compare (Before vs After)",
            ],
            index=2,
            help="Compare mode runs both Baseline and Hybrid using a single query embedding pass.",
        )

        if mode_choice == "Baseline CLIP Search":
            visual_weight = float(DEFAULT_VISUAL_WEIGHT)
            color_weight = round(1.0 - visual_weight, 2)
            st.caption(
                "Uses L2-normalized 512-D CLIP embeddings and FAISS IndexFlatIP exact cosine "
                "similarity. Best for matching patterns and textures regardless of colour."
            )
        else:
            visual_weight = st.slider(
                "Visual Similarity Weight",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_VISUAL_WEIGHT),
                step=0.05,
                help="Colour similarity weight is automatically calculated as (1.0 − Visual weight).",
            )
            color_weight = round(1.0 - visual_weight, 2)
            w1, w2 = st.columns(2)
            w1.metric("Visual Weight", f"{visual_weight * 100:.0f}%")
            w2.metric("Colour Weight (auto)", f"{color_weight * 100:.0f}%")

            if mode_choice == "Hybrid Visual + Colour Search":
                st.caption(
                    "Retrieves top-50 CLIP candidates from FAISS and re-ranks them using a "
                    "weighted blend of scaled visual similarity and 16×16 HSV histogram intersection."
                )
            else:
                st.caption(
                    "Runs Baseline CLIP Search and Hybrid Visual + Colour Search on the same "
                    "query embedding to compare ranking changes side by side."
                )

        search_clicked = st.button(
            "Search Similar Fabrics",
            type="primary",
            icon=":material/search:",
            disabled=(valid_query_img is None),
            width="stretch",
        )

if search_clicked and valid_query_img is not None and query_bytes is not None:
    file_hash = hashlib.sha256(query_bytes).hexdigest()[:16]
    cache_key = f"{file_hash}|{mode_choice}|{visual_weight:.2f}"

    if st.session_state.get("last_search_key") != cache_key:
        try:
            with st.spinner("Encoding image and searching indexed fabrics on CPU..."):
                from src.search import (
                    compare_baseline_vs_hybrid,
                    search_hybrid_fabrics,
                    search_similar_fabrics,
                )

                embedder = get_embedder()
                store = get_vector_store()
                metadata_df = get_metadata()

                if mode_choice == "Baseline CLIP Search":
                    payload = search_similar_fabrics(
                        image_source=valid_query_img,
                        top_k=5,
                        embedder=embedder,
                        vector_store=store,
                        metadata_df=metadata_df,
                    )
                elif mode_choice == "Hybrid Visual + Colour Search":
                    color_features = get_color_features()
                    payload = search_hybrid_fabrics(
                        image_source=valid_query_img,
                        top_k=5,
                        visual_weight=visual_weight,
                        color_weight=color_weight,
                        embedder=embedder,
                        vector_store=store,
                        metadata_df=metadata_df,
                        color_features=color_features,
                    )
                else:
                    color_features = get_color_features()
                    payload = compare_baseline_vs_hybrid(
                        image_source=valid_query_img,
                        top_k=5,
                        visual_weight=visual_weight,
                        color_weight=color_weight,
                        embedder=embedder,
                        vector_store=store,
                        metadata_df=metadata_df,
                        color_features=color_features,
                    )

                payload["query_name"] = uploaded_file.name if uploaded_file else "uploaded_image"
                st.session_state["last_search_key"] = cache_key
                st.session_state["last_search_result"] = payload
        except InvalidImageError as exc:
            st.error(f"Could not process the uploaded image: {exc}")
        except FileNotFoundError as exc:
            st.error(f"Required index artifact is missing: {exc}")
        except Exception as exc:
            logger.exception("Search inference failed")
            st.error(
                "An unexpected error occurred during visual search. "
                "Please verify artifacts are intact and try a different image."
            )

result_payload = st.session_state.get("last_search_result")
if result_payload is not None:
    st.markdown("<hr class='tex-sidebar-divider' />", unsafe_allow_html=True)
    mode = result_payload["mode"]

    if mode in ("baseline", "hybrid"):
        t1, t2, t3 = st.columns(3, gap="medium")
        t1.metric("Embedding Time", f"{result_payload['embedding_time_ms']:.1f} ms")
        t2.metric("Retrieval / Re-ranking Time", f"{result_payload['retrieval_time_ms']:.1f} ms")
        t3.metric("Total Search Time", f"{result_payload['search_duration_ms']:.1f} ms")

        heading = (
            "Top 5 Matches — Baseline CLIP Similarity"
            if mode == "baseline"
            else f"Top 5 Matches — Hybrid Similarity ({result_payload['visual_weight']*100:.0f}% Visual / {result_payload['color_weight']*100:.0f}% Colour)"
        )
        st.markdown(f'<div class="tex-section-title" style="margin-top: 1rem;">{heading}</div>', unsafe_allow_html=True)
        _render_result_cards(result_payload["results"], mode_label=mode)

    else:
        t1, t2, t3, t4 = st.columns(4, gap="medium")
        t1.metric("Query Embedding Time", f"{result_payload['embedding_time_ms']:.1f} ms")
        t2.metric("Baseline Retrieval", f"{result_payload['baseline_retrieval_ms']:.1f} ms")
        t3.metric("Hybrid Retrieval", f"{result_payload['hybrid_retrieval_ms']:.1f} ms")
        t4.metric("Total Comparison Time", f"{result_payload['total_time_ms']:.1f} ms")

        st.markdown(
            '<div class="tex-section-title" style="margin-top: 1rem;">Before Improvement: CLIP Similarity</div>',
            unsafe_allow_html=True,
        )
        _render_result_cards(result_payload["baseline_results"], mode_label="baseline")

        st.markdown(
            f'<div class="tex-section-title" style="margin-top: 1.35rem;">'
            f'After Improvement: Hybrid Similarity '
            f'({result_payload["visual_weight"]*100:.0f}% Visual / {result_payload["color_weight"]*100:.0f}% Colour)</div>',
            unsafe_allow_html=True,
        )
        _render_result_cards(result_payload["hybrid_results"], mode_label="hybrid")

    st.caption(
        "Similarity scores measure geometric/colour resemblance in embedding or histogram space. "
        "They are ranking metrics — not classification accuracy or calibrated probabilities. "
        "Higher hybrid scores do not by themselves imply higher retrieval accuracy."
    )
