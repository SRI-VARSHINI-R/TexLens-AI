"""Evaluation Dashboard page (reads genuine Day 3 evaluation reports)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui_utils import (
    get_evaluation_df,
    get_evaluation_summary,
    render_metric_card,
    render_page_header,
)

render_page_header(
    breadcrumb_current="Evaluation",
    title="Model Evaluation Dashboard",
    subtitle="Quantitative benchmark comparing Baseline CLIP vs Hybrid Visual + Colour retrieval.",
)

summary = get_evaluation_summary()
pq_df = get_evaluation_df()

if summary is None or pq_df is None:
    st.warning(
        "Evaluation results are not available. Generate genuine reports by running:\n\n"
        "```powershell\n"
        "python -m scripts.run_evaluation\n"
        "```"
    )
    st.stop()

pp_diff = float(summary.get("precision_at_5_diff_pp", 0.0))
diff_badge_cls = "tex-badge-success" if pp_diff > 0 else ("tex-badge-error" if pp_diff < 0 else "tex-badge-slate")
diff_label = f"{pp_diff:+.2f} pp"

# Primary KPI cards
m1, m2, m3, m4 = st.columns(4, gap="medium")
with m1:
    render_metric_card(
        "Evaluated Test Queries",
        f"{summary['num_test_queries']}",
        f"Separate from {summary.get('dev_set_queries', 0)} dev queries",
    )
with m2:
    render_metric_card(
        "Baseline Precision@5",
        f"{summary['baseline_mean_precision_at_5']:.4f}",
        f"Avg retrieval: {summary['baseline_avg_retrieval_ms']:.2f} ms",
    )
with m3:
    render_metric_card(
        "Hybrid Precision@5",
        f"{summary['hybrid_mean_precision_at_5']:.4f}",
        f"Avg retrieval: {summary['hybrid_avg_retrieval_ms']:.2f} ms",
    )
with m4:
    render_metric_card(
        "Difference (Hybrid − Base)",
        "",
        f"Weights: {summary['visual_weight']:.2f} V / {summary['color_weight']:.2f} C",
        badge_html=f'<span class="tex-badge {diff_badge_cls}">{diff_label}</span>',
    )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# Outcome breakdown cards
o1, o2, o3, o4 = st.columns(4, gap="medium")
with o1:
    render_metric_card("Improved Queries", f"{summary['queries_improved']}", "Hybrid P@5 > Baseline P@5")
with o2:
    render_metric_card("Unchanged Queries", f"{summary['queries_unchanged']}", "Hybrid P@5 == Baseline P@5")
with o3:
    render_metric_card("Worsened Queries", f"{summary['queries_worsened']}", "Hybrid P@5 < Baseline P@5")
with o4:
    render_metric_card(
        "End-to-End Avg Latency",
        f"{summary['baseline_avg_e2e_ms']:.0f} / {summary['hybrid_avg_e2e_ms']:.0f} ms",
        "Baseline / Hybrid (CPU)",
    )

st.markdown('<div class="tex-section-title" style="margin-top:0.75rem;">Category-Level Precision@5 Comparison</div>', unsafe_allow_html=True)
cat_summary = (
    pq_df.groupby("category")[["baseline_p5", "hybrid_p5"]]
    .mean()
    .reset_index()
    .melt(id_vars="category", var_name="Method", value_name="Precision@5")
)
cat_summary["Method"] = cat_summary["Method"].map(
    {"baseline_p5": "Baseline (CLIP)", "hybrid_p5": "Hybrid (CLIP + HSV)"}
)
fig = px.bar(
    cat_summary,
    x="category",
    y="Precision@5",
    color="Method",
    barmode="group",
    color_discrete_map={
        "Baseline (CLIP)": "#64748B",
        "Hybrid (CLIP + HSV)": "#14B8A6",
    },
)
fig.update_layout(
    paper_bgcolor="#1E293B",
    plot_bgcolor="#1E293B",
    font=dict(color="#F8FAFC", family="Inter, sans-serif", size=12),
    xaxis=dict(title="", tickangle=-20, gridcolor="rgba(51,65,85,0.4)"),
    yaxis=dict(title="Mean Precision@5", range=[0, 1.08], gridcolor="rgba(51,65,85,0.4)"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=16, r=16, t=30, b=24),
    height=295,
)
st.plotly_chart(fig, width="stretch")

st.markdown('<div class="tex-section-title" style="margin-top:0.5rem;">Per-Query Evaluation Results</div>', unsafe_allow_html=True)
st.dataframe(pq_df, width="stretch", hide_index=True)

st.markdown('<div class="tex-section-title" style="margin-top:0.5rem;">Cases Where Hybrid Performs Worse</div>', unsafe_allow_html=True)
worse_df = pq_df[pq_df["outcome"] == "worsened"]
if worse_df.empty:
    st.info("No held-out test queries showed lower Precision@5 under the hybrid method.")
else:
    st.dataframe(worse_df, width="stretch", hide_index=True)

st.markdown('<div class="tex-section-title" style="margin-top:0.5rem;">Evaluation Methodology &amp; Precision@5</div>', unsafe_allow_html=True)
st.markdown(
    f"""
    <div class="tex-card tex-muted">
        <p style="margin-top:0;"><strong>Precision@5 Definition:</strong> Measures the proportion of relevant
        fabrics among the five retrieved results (<code>relevant_in_top_5 / 5</code>).</p>
        <p style="margin-bottom:0;">{summary.get('relevance_methodology', '')}</p>
    </div>
    """,
    unsafe_allow_html=True,
)
