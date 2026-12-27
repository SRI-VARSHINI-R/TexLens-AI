"""Paginated Fabric Gallery page for browsing the indexed dataset."""

from __future__ import annotations

import math

import streamlit as st

from src.ui_utils import (
    check_system_readiness,
    get_abs_image_path,
    get_metadata,
    render_missing_artifacts_notice,
    render_page_header,
)

ITEMS_PER_PAGE = 15

render_page_header(
    breadcrumb_current="Fabric Gallery",
    title="Fabric Gallery",
    subtitle="Explore, filter and inspect the indexed textile pattern collection.",
)

readiness = check_system_readiness()
if not readiness["metadata_csv"]:
    render_missing_artifacts_notice(readiness)
    st.stop()

metadata_df = get_metadata()
total_dataset_count = len(metadata_df)
categories = ["All"] + sorted(metadata_df["category"].dropna().unique().tolist())

if "gallery_category" not in st.session_state:
    st.session_state["gallery_category"] = "All"
if "gallery_query" not in st.session_state:
    st.session_state["gallery_query"] = ""
if "gallery_page" not in st.session_state:
    st.session_state["gallery_page"] = 1

f1, f2, f3 = st.columns([2, 2, 1], gap="medium", vertical_alignment="bottom")
with f1:
    selected_cat = st.selectbox(
        "Filter by Category",
        options=categories,
        key="gallery_category",
    )
with f2:
    search_text = st.text_input(
        "Search by Image ID or Filename",
        placeholder="e.g. TEX_0012 or striped",
        key="gallery_query",
    ).strip().lower()
with f3:
    if st.button("Clear Filters", icon=":material/filter_alt_off:", width="stretch"):
        st.session_state["gallery_category"] = "All"
        st.session_state["gallery_query"] = ""
        st.session_state["gallery_page"] = 1
        st.rerun()

filtered_df = metadata_df
if selected_cat != "All":
    filtered_df = filtered_df[filtered_df["category"] == selected_cat]
if search_text:
    mask = (
        filtered_df["image_id"].astype(str).str.lower().str.contains(search_text, na=False)
        | filtered_df["filename"].astype(str).str.lower().str.contains(search_text, na=False)
        | filtered_df["category"].astype(str).str.lower().str.contains(search_text, na=False)
    )
    filtered_df = filtered_df[mask]

total_matches = len(filtered_df)
total_pages = max(1, math.ceil(total_matches / ITEMS_PER_PAGE))
if st.session_state["gallery_page"] > total_pages:
    st.session_state["gallery_page"] = 1

s1, s2, s3 = st.columns([2, 1, 1], gap="medium", vertical_alignment="center")
with s1:
    st.markdown(
        f'<div class="tex-muted">Showing <strong>{total_matches}</strong> matching images '
        f'out of <strong>{total_dataset_count:,}</strong> indexed fabrics</div>',
        unsafe_allow_html=True,
    )
with s2:
    if st.button(
        "Previous Page",
        icon=":material/arrow_back:",
        disabled=(st.session_state["gallery_page"] <= 1),
        width="stretch",
    ):
        st.session_state["gallery_page"] -= 1
        st.rerun()
with s3:
    if st.button(
        "Next Page",
        icon=":material/arrow_forward:",
        disabled=(st.session_state["gallery_page"] >= total_pages),
        width="stretch",
    ):
        st.session_state["gallery_page"] += 1
        st.rerun()

if total_matches == 0:
    st.info("No fabrics match your current filter criteria. Click 'Clear Filters' to reset.")
    st.stop()

st.caption(f"Page **{st.session_state['gallery_page']}** of **{total_pages}** ({ITEMS_PER_PAGE} images per page)")

start_idx = (st.session_state["gallery_page"] - 1) * ITEMS_PER_PAGE
end_idx = min(start_idx + ITEMS_PER_PAGE, total_matches)
page_df = filtered_df.iloc[start_idx:end_idx]

grid_cols = st.columns(5, gap="medium")
for idx, (_, row) in enumerate(page_df.iterrows()):
    col = grid_cols[idx % 5]
    with col:
        img_path = get_abs_image_path(str(row["relative_path"]))
        if img_path.is_file():
            st.image(str(img_path), width="stretch")
        else:
            st.warning("Missing image")
        st.markdown(
            f"""
            <div class="tex-gallery-card">
                <div style="font-weight: 700; font-size: 0.88rem; color: #F8FAFC;">{row['image_id']}</div>
                <div style="margin: 0.25rem 0;">
                    <span class="tex-badge">{row['category']}</span>
                </div>
                <div style="font-size: 0.74rem; color: #94A3B8;">
                    {int(row['width'])} × {int(row['height'])} px
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
