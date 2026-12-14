"""Phase 4: 4-Page Executive O2C ERP Intelligence & Delivery Optimization DSS."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import APP_DATA_DIR, MODELS_DIR, PALETTE, REPORTS_DIR
from src.optimizer import evaluate_intervention_policy
from src.train_ml import CATEGORICAL_FEATURES, NUMERIC_FEATURES, _group_feature_name

# Page configuration (must be first Streamlit call)
st.set_page_config(
    page_title="O2C ERP Intelligence & Delivery DSS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply corporate MIS styling (Navy, Teal, Coral Red on #F4F6F9)."""
    st.markdown(
        f"""
        <style>
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {{
                background-color: {PALETTE["bg"]};
                color: #1E293B;
                font-family: 'Inter', 'Segoe UI', sans-serif;
            }}
            [data-testid="stHeader"] {{
                background-color: {PALETTE["bg"]};
            }}
            [data-testid="stMain"] h1,
            [data-testid="stMain"] h2,
            [data-testid="stMain"] h3,
            [data-testid="stMain"] h4,
            [data-testid="stMain"] p,
            [data-testid="stMain"] span,
            [data-testid="stMain"] label,
            [data-testid="stWidgetLabel"] p {{
                color: #1E293B;
            }}
            [data-testid="stMain"] .section-header,
            [data-testid="stMain"] .section-header h1,
            [data-testid="stMain"] .section-header h2,
            [data-testid="stMain"] .section-header h3,
            [data-testid="stMain"] .section-header span {{
                color: #FFFFFF !important;
            }}
            [data-testid="stMain"] .section-header p {{
                color: #CBD5E1 !important;
            }}
            [data-testid="stExpander"] {{
                background-color: {PALETTE["card"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 10px;
            }}
            [data-testid="stExpander"] details summary,
            [data-testid="stExpander"] details summary p,
            [data-testid="stExpander"] details summary svg {{
                background-color: {PALETTE["card"]};
                color: {PALETTE["navy"]} !important;
                fill: {PALETTE["navy"]} !important;
                font-weight: 600;
            }}
            [data-testid="stForm"] {{
                background-color: {PALETTE["card"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 10px;
                padding: 16px;
            }}
            .stTabs [data-baseweb="tab"] {{
                color: {PALETTE["slate"]};
                font-weight: 600;
            }}
            .stTabs [aria-selected="true"] {{
                color: {PALETTE["navy"]} !important;
            }}
            section[data-testid="stSidebar"] {{
                background-color: {PALETTE["navy"]};
                color: #FFFFFF;
            }}
            section[data-testid="stSidebar"] * {{
                color: #F8FAFC !important;
            }}
            section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] *,
            section[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] * {{
                color: #1E293B !important;
            }}
            .kpi-card {{
                background: {PALETTE["card"]};
                border: 1px solid {PALETTE["border"]};
                border-top: 4px solid {PALETTE["navy"]};
                border-radius: 10px;
                padding: 14px 16px;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
                margin-bottom: 10px;
            }}
            .kpi-card.teal {{ border-top-color: {PALETTE["teal"]}; }}
            .kpi-card.coral {{ border-top-color: {PALETTE["coral"]}; }}
            .kpi-label {{
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: {PALETTE["slate"]} !important;
                margin-bottom: 4px;
            }}
            .kpi-value {{
                font-size: 1.55rem;
                font-weight: 700;
                color: {PALETTE["navy"]} !important;
                line-height: 1.2;
            }}
            .kpi-sub {{
                font-size: 0.76rem;
                color: {PALETTE["slate"]} !important;
                margin-top: 4px;
            }}
            .section-header {{
                background: linear-gradient(90deg, {PALETTE["navy"]} 0%, #274C77 100%);
                color: #FFFFFF;
                padding: 16px 22px;
                border-radius: 10px;
                margin-bottom: 18px;
            }}
            .section-header h1,
            .section-header h2 {{
                margin: 0;
                font-size: 1.4rem;
                font-weight: 700;
                color: #FFFFFF !important;
            }}
            .section-header p {{
                margin: 4px 0 0 0;
                font-size: 0.9rem;
                color: #CBD5E1 !important;
            }}
            .insight-box {{
                background: #FFFFFF;
                color: #1E293B;
                border-left: 4px solid {PALETTE["teal"]};
                padding: 12px 16px;
                border-radius: 6px;
                border: 1px solid {PALETTE["border"]};
                border-left-width: 4px;
                margin-bottom: 12px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_plotly(fig: go.Figure) -> None:
    """Apply crisp Light-Mode corporate styling and disable Streamlit dark-theme override."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        title_font=dict(color=PALETTE["navy"], size=15),
        legend=dict(font=dict(color="#1E293B"), bgcolor="rgba(255,255,255,0.85)"),
    )
    fig.update_xaxes(
        title_font=dict(color=PALETTE["navy"]),
        tickfont=dict(color="#334155"),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
    )
    fig.update_yaxes(
        title_font=dict(color=PALETTE["navy"]),
        tickfont=dict(color="#334155"),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
    )
    if "yaxis2" in fig.layout:
        fig.update_layout(yaxis2=dict(showgrid=False, title_font=dict(color=PALETTE["navy"]), tickfont=dict(color="#334155")))
    st.plotly_chart(fig, width="stretch", theme=None)


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "navy") -> None:
    cls = "kpi-card" if accent == "navy" else f"kpi-card {accent}"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_app_datasets() -> dict[str, Any]:
    """Load cloud-ready Parquet & JSON artifacts."""
    orders = pd.read_parquet(APP_DATA_DIR / "orders_summary.parquet")
    orders["purchase_date"] = pd.to_datetime(orders["purchase_date"])
    sellers = pd.read_parquet(APP_DATA_DIR / "seller_clusters.parquet")
    customers = pd.read_parquet(APP_DATA_DIR / "customer_rfm.parquet")
    ml_preds = pd.read_parquet(APP_DATA_DIR / "ml_test_predictions.parquet")
    seller_priors = pd.read_parquet(APP_DATA_DIR / "seller_priors.parquet")

    with open(APP_DATA_DIR / "executive_kpis.json", encoding="utf-8") as fh:
        exec_kpis = json.load(fh)
    with open(REPORTS_DIR / "statistical_tests.json", encoding="utf-8") as fh:
        stat_tests = json.load(fh)
    with open(REPORTS_DIR / "model_metrics.json", encoding="utf-8") as fh:
        model_metrics = json.load(fh)
    with open(REPORTS_DIR / "shap_summary.json", encoding="utf-8") as fh:
        shap_summary = json.load(fh)
    with open(REPORTS_DIR / "optimization_summary.json", encoding="utf-8") as fh:
        opt_summary = json.load(fh)
    cluster_summary = pd.read_csv(REPORTS_DIR / "cluster_summary.csv")

    return {
        "orders": orders,
        "sellers": sellers,
        "customers": customers,
        "ml_preds": ml_preds,
        "seller_priors": seller_priors,
        "exec_kpis": exec_kpis,
        "stat_tests": stat_tests,
        "model_metrics": model_metrics,
        "shap_summary": shap_summary,
        "opt_summary": opt_summary,
        "cluster_summary": cluster_summary,
    }


@st.cache_resource(show_spinner=False)
def load_ml_pipeline() -> Any:
    return joblib.load(MODELS_DIR / "late_delivery_model.joblib")


def page_executive_overview(data: dict[str, Any]) -> None:
    orders = data["orders"]
    st.markdown(
        """
        <div class="section-header">
            <h2>Executive MIS Overview — Order-to-Cash (O2C) Performance</h2>
            <p>Consolidated financial, fulfillment, and customer satisfaction telemetry across Brazilian ERP operations</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Interactive Slice Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        min_dt = orders["purchase_date"].min().date()
        max_dt = orders["purchase_date"].max().date()
        with f1:
            date_range = st.date_input("Purchase Date Range", value=(min_dt, max_dt), min_value=min_dt, max_value=max_dt)
        with f2:
            regions = sorted(orders["customer_region"].dropna().unique().tolist())
            sel_regions = st.multiselect("Customer Region (All if empty)", regions, default=regions)
        with f3:
            top_cats = orders["category_en"].value_counts().nlargest(20).index.tolist()
            sel_cats = st.multiselect("Product Category (Top 20 or All if empty)", top_cats, default=[])

    mask = pd.Series(True, index=orders.index)
    if sel_regions:
        mask &= orders["customer_region"].isin(sel_regions)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        mask &= (orders["purchase_date"].dt.date >= date_range[0]) & (orders["purchase_date"].dt.date <= date_range[1])
    if sel_cats:
        mask &= orders["category_en"].isin(sel_cats)

    df_f = orders.loc[mask].copy()
    if df_f.empty:
        st.warning("No orders match the current filter selection.")
        return

    delivered = df_f[df_f["order_status"] == "delivered"]
    gmv = float(df_f["gmv_brl"].sum())
    net_rev = float(df_f["net_revenue_brl"].sum())
    total_orders = int(len(df_f))
    otd_pct = float(100.0 * (1.0 - delivered["is_late_delivery"].mean())) if not delivered.empty else 0.0
    avg_cycle = float(delivered["total_o2c_cycle_days"].mean()) if not delivered.empty else 0.0
    avg_rev = float(df_f["review_score"].mean())

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Gross Merchandise Value", f"R$ {gmv / 1e6:,.2f}M", f"Net Prod: R$ {net_rev / 1e6:,.2f}M")
    with c2:
        render_kpi_card("Total Orders", f"{total_orders:,}", f"Avg Order: R$ {gmv / max(total_orders, 1):,.1f}")
    with c3:
        render_kpi_card("On-Time Delivery %", f"{otd_pct:.1f}%", f"Late Rate: {100.0 - otd_pct:.1f}%", accent="teal" if otd_pct >= 90 else "coral")
    with c4:
        render_kpi_card("Avg O2C Cycle", f"{avg_cycle:.1f} d", "Purchase to Customer", accent="teal")
    with c5:
        render_kpi_card("Avg Review Score", f"{avg_rev:.2f} / 5.0", f"Neg (1-2★): {100.0 * df_f['is_negative_review'].mean():.1f}%", accent="teal" if avg_rev >= 4.0 else "coral")
    with c6:
        render_kpi_card("Freight Share", f"{100.0 * df_f['freight_brl'].sum() / max(gmv, 1):.1f}%", f"Total: R$ {df_f['freight_brl'].sum() / 1e6:,.2f}M")

    # Monthly trend + State OTD
    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        monthly = (
            df_f.groupby("year_month", as_index=False)
            .agg(gmv_brl=("gmv_brl", "sum"), orders=("order_id", "count"), late_rate=("is_late_delivery", "mean"))
            .sort_values("year_month")
        )
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Bar(
                x=monthly["year_month"],
                y=monthly["gmv_brl"],
                name="GMV (BRL)",
                marker_color=PALETTE["navy"],
                opacity=0.88,
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["orders"],
                name="Order Count",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=PALETTE["teal"], width=2.5),
            )
        )
        fig_trend.update_layout(
            title="Monthly GMV & Order Volume Trend",
            plot_bgcolor="white",
            paper_bgcolor="white",
            yaxis=dict(title="GMV (BRL)"),
            yaxis2=dict(title="Orders", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            height=400,
            margin=dict(t=60, b=40, l=50, r=50),
        )
        render_plotly(fig_trend)

    with col_right:
        state_perf = (
            delivered.groupby(["customer_state", "customer_region"], as_index=False)
            .agg(orders=("order_id", "count"), late_rate=("is_late_delivery", "mean"), avg_cycle=("total_o2c_cycle_days", "mean"))
        )
        state_perf["otd_pct"] = (1.0 - state_perf["late_rate"]) * 100.0
        state_perf = state_perf[state_perf["orders"] >= 20].sort_values("otd_pct", ascending=True).head(15)
        fig_state = px.bar(
            state_perf,
            x="otd_pct",
            y="customer_state",
            color="customer_region",
            orientation="h",
            title="Lowest 15 States by On-Time Delivery % (min 20 orders)",
            labels={"otd_pct": "On-Time Delivery %", "customer_state": "State"},
            color_discrete_sequence=[PALETTE["coral"], PALETTE["amber"], PALETTE["navy"], PALETTE["teal"], PALETTE["slate"]],
        )
        fig_state.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=400, margin=dict(t=60, b=40, l=40, r=20))
        render_plotly(fig_state)


def page_bottlenecks_and_stats(data: dict[str, Any]) -> None:
    orders = data["orders"]
    st_res = data["stat_tests"]
    delivered = orders[orders["order_status"] == "delivered"].copy()

    st.markdown(
        """
        <div class="section-header">
            <h2>O2C Process Mining & Statistical Impact Diagnostics</h2>
            <p>End-to-end stage latency decomposition (Approval → Seller Handling → Carrier Transit) & hypothesis validation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mw = st_res["mann_whitney_u"]
    sp = st_res["spearman_correlation"]
    desc = st_res["group_descriptive_stats"]
    logit = st_res["logistic_regression"]

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("On-Time vs Late Review", f"{desc['on_time_mean_review']:.2f} vs {desc['late_mean_review']:.2f}", f"Drop: -{desc['mean_review_drop']:.2f} ★ (95% CI)", accent="coral")
    with s2:
        render_kpi_card("Mann-Whitney U Test", f"p = {mw['p_value']:.2e}", f"Rank-biserial r = {mw['rank_biserial_effect_size']:.3f}", accent="navy")
    with s3:
        render_kpi_card("Spearman Delay Corr.", f"ρ = {sp['positive_delay_vs_review_rho']:.3f}", f"p = {sp['positive_delay_p_value']:.2e}", accent="teal")
    with s4:
        or_late = logit["coefficients"]["is_late_delivery"]["odds_ratio"]
        render_kpi_card("Negative Review Odds", f"{or_late:.2f}x", f"Late neg rate: {100*logit['late_negative_review_rate']:.1f}% vs {100*logit['on_time_negative_review_rate']:.1f}%", accent="coral")

    c1, c2 = st.columns(2)
    with c1:
        reg_stages = (
            delivered.groupby("customer_region", as_index=False)
            .agg(
                approval_days=("approval_hours", lambda s: float(s.mean() / 24.0)),
                seller_handling_days=("seller_handling_days", "mean"),
                carrier_transit_days=("carrier_transit_days", "mean"),
            )
        )
        reg_melt = reg_stages.melt(id_vars="customer_region", var_name="O2C Stage", value_name="Avg Days")
        fig_stages = px.bar(
            reg_melt,
            x="Avg Days",
            y="customer_region",
            color="O2C Stage",
            orientation="h",
            barmode="stack",
            title="O2C Stage Latency Breakdown by Customer Region",
            color_discrete_map={
                "approval_days": PALETTE["slate"],
                "seller_handling_days": PALETTE["teal"],
                "carrier_transit_days": PALETTE["navy"],
            },
        )
        fig_stages.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=390)
        render_plotly(fig_stages)

    with c2:
        bucket_df = pd.DataFrame(st_res["delay_bucket_impact"])
        fig_bucket = go.Figure()
        fig_bucket.add_trace(
            go.Bar(
                x=bucket_df["delay_bucket"],
                y=bucket_df["avg_review_score"],
                name="Avg Review Score (1-5)",
                marker_color=PALETTE["navy"],
            )
        )
        fig_bucket.add_trace(
            go.Scatter(
                x=bucket_df["delay_bucket"],
                y=bucket_df["negative_review_pct"],
                name="Negative Review % (1-2★)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=PALETTE["coral"], width=3),
            )
        )
        fig_bucket.update_layout(
            title="Customer Satisfaction Cliff vs. Delivery Delay Buckets",
            plot_bgcolor="white",
            paper_bgcolor="white",
            yaxis=dict(title="Avg Review Score", range=[1, 5]),
            yaxis2=dict(title="Negative Review %", overlaying="y", side="right", range=[0, 100]),
            legend=dict(orientation="h", y=1.12),
            height=390,
        )
        render_plotly(fig_bucket)

    st.subheader("Worst-Performing O2C Routes & Categories (Min 50 Orders)")
    route_df = (
        delivered.assign(route=delivered["seller_state"].fillna("?") + " → " + delivered["customer_state"].fillna("?"))
        .groupby(["route", "category_en"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv_brl=("gmv_brl", "sum"),
            late_pct=("is_late_delivery", lambda s: round(100.0 * s.mean(), 2)),
            avg_handling_days=("seller_handling_days", lambda s: round(float(s.mean()), 2)),
            avg_transit_days=("carrier_transit_days", lambda s: round(float(s.mean()), 2)),
            avg_review=("review_score", lambda s: round(float(s.mean()), 2)),
        )
    )
    worst = route_df[route_df["orders"] >= 50].sort_values("late_pct", ascending=False).head(15)
    st.dataframe(worst, width="stretch", hide_index=True)


def page_segmentation(data: dict[str, Any]) -> None:
    sellers = data["sellers"]
    customers = data["customers"]
    summary = data["cluster_summary"]

    st.markdown(
        """
        <div class="section-header">
            <h2>Seller & Customer Segmentation (Standardized PCA + K-Means)</h2>
            <p>Structure-detecting multivariate clustering for SLA governance and CRM retention</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_seller, tab_cust = st.tabs(["Seller Operational Tiers", "Customer RFM Value Tiers"])

    with tab_seller:
        c1, c2 = st.columns([1.35, 1.0])
        with c1:
            fig_s = px.scatter(
                sellers,
                x="pca_1",
                y="pca_2",
                color="cluster_name",
                size="total_orders",
                hover_data=["seller_state", "total_orders", "late_delivery_pct", "avg_review_score"],
                title=f"Seller Operational Clusters in 2D PCA Space (n={len(sellers):,} sellers)",
                color_discrete_sequence=[PALETTE["navy"], PALETTE["teal"], PALETTE["coral"], PALETTE["amber"]],
            )
            fig_s.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=440)
            render_plotly(fig_s)
        with c2:
            s_prof = summary[summary["entity_type"] == "Seller"][
                ["cluster_name", "entity_count", "avg_orders", "avg_gmv_brl", "late_delivery_pct", "avg_handling_days", "avg_review_score"]
            ]
            st.markdown("**Seller Tier Profiles**")
            st.dataframe(s_prof, width="stretch", hide_index=True)
            st.markdown(
                """
                <div class="insight-box">
                <strong>Consulting Action Plan:</strong><br/>
                • <b>Delay-Prone / SLA Risk:</b> Enforce automated shipping-limit escalation & move high-volume SKUs to fulfillment-by-Olist.<br/>
                • <b>High-Volume Top Performers:</b> Eligible for fast-track badge & preferred marketplace buy-box weighting.<br/>
                • <b>Boutique Reliable Specialists:</b> Expand SKU assortment via low-cost working capital incentives.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_cust:
        c1, c2 = st.columns([1.35, 1.0])
        with c1:
            cust_sample = customers.sample(n=min(6000, len(customers)), random_state=42)
            fig_c = px.scatter(
                cust_sample,
                x="pca_1",
                y="pca_2",
                color="cluster_name",
                hover_data=["customer_state", "recency_days", "frequency_orders", "monetary_brl", "avg_review_score"],
                title=f"Customer RFM Clusters in 2D PCA Space (6,000-customer visual sample of {len(customers):,})",
                opacity=0.68,
                color_discrete_sequence=[PALETTE["teal"], PALETTE["navy"], PALETTE["amber"], PALETTE["coral"]],
            )
            fig_c.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=440)
            render_plotly(fig_c)
        with c2:
            c_prof = summary[summary["entity_type"] == "Customer_RFM"][
                ["cluster_name", "entity_count", "avg_recency_days", "avg_frequency", "avg_monetary_brl", "late_delivery_pct", "avg_review_score"]
            ]
            st.markdown("**Customer RFM Tier Profiles**")
            st.dataframe(c_prof, width="stretch", hide_index=True)
            st.markdown(
                """
                <div class="insight-box">
                <strong>CRM Retention Strategy:</strong><br/>
                • <b>At-Risk / SLA-Impacted:</b> Trigger automatic recovery voucher when delivery exceeds SLA by &gt;3 days.<br/>
                • <b>Recent Active Buyers:</b> Convert single-order satisfied customers into repeat buyers via targeted cross-sell.<br/>
                • <b>Champions &amp; Repeat Loyalists:</b> Enroll in free-shipping loyalty tier.
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_ml_and_optimizer(data: dict[str, Any]) -> None:
    ml_preds = data["ml_preds"]
    mm = data["model_metrics"]
    shap_sum = data["shap_summary"]
    opt_sum = data["opt_summary"]
    seller_priors = data["seller_priors"]

    champ = mm["champion_model"]
    cm = mm["models"][champ]

    st.markdown(
        """
        <div class="section-header">
            <h2>Live Late-Delivery Risk Scorer & Prescriptive Cost Optimizer</h2>
            <p>Leakage-free LightGBM predictions, SHAP explainability, and scipy/Monte Carlo cost optimization</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Champion Model", champ.upper(), f"Out-of-time test n={mm['test_orders']:,}", accent="navy")
    with m2:
        render_kpi_card("ROC-AUC / PR-AUC", f"{cm['roc_auc']:.3f} / {cm['pr_auc']:.3f}", f"LogReg AUC: {mm['models']['logistic_regression']['roc_auc']:.3f}", accent="teal")
    with m3:
        render_kpi_card("Precision @ Top 10%", f"{100.0 * cm['precision_at_top10_pct']:.1f}%", f"{cm['lift_at_top10_pct']:.2f}x lift over base rate", accent="teal")
    with m4:
        render_kpi_card("Optimal SLA Buffer", f"+{opt_sum['sla_buffer_optimization']['optimal_sla_buffer_days']:.1f} d", f"Late: {opt_sum['sla_buffer_optimization']['baseline_late_rate_pct']}% → {opt_sum['sla_buffer_optimization']['projected_late_rate_pct']}%", accent="navy")

    # Cost Optimization Simulator
    st.subheader("1. Prescriptive Cost Optimization Simulator")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        int_cost = st.slider("Expedited Intervention Cost (R$)", min_value=4.0, max_value=40.0, value=8.0, step=1.0)
    with s2:
        late_pen = st.slider("Late Churn/Refund Penalty (R$)", min_value=20.0, max_value=160.0, value=95.0, step=5.0)
    with s3:
        eff = st.slider("Mitigation Effectiveness (%)", min_value=30, max_value=95, value=75, step=5) / 100.0
    with s4:
        sel_thr = st.slider("Risk Intervention Threshold P(Late)", min_value=0.05, max_value=0.80, value=float(opt_sum["optimal_policy"]["threshold"]), step=0.02)

    probs = ml_preds["pred_late_prob"].to_numpy(dtype=np.float64)
    y_true = ml_preds["is_late_delivery"].to_numpy(dtype=np.float64)

    sim_eval = evaluate_intervention_policy(probs, y_true, threshold=sel_thr, intervention_cost=int_cost, late_penalty=late_pen, mitigation_effectiveness=eff)
    curve_rows = [
        evaluate_intervention_policy(probs, y_true, threshold=float(t), intervention_cost=int_cost, late_penalty=late_pen, mitigation_effectiveness=eff)
        for t in np.linspace(0.05, 0.85, 41)
    ]
    curve_df = pd.DataFrame(curve_rows)
    best_pt = curve_df.loc[curve_df["net_savings_brl"].idxmax()]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Baseline Late Cost", f"R$ {sim_eval['baseline_cost_brl']:,.0f}", "Test window (no action)", accent="coral")
    with k2:
        render_kpi_card("Optimized Total Cost", f"R$ {sim_eval['optimized_cost_brl']:,.0f}", f"Intervene on {sim_eval['intervention_rate_pct']}% of orders", accent="teal")
    with k3:
        render_kpi_card("Net Cost Savings", f"R$ {sim_eval['net_savings_brl']:,.0f}", f"{sim_eval['net_savings_pct']:.2f}% cost reduction", accent="teal" if sim_eval["net_savings_brl"] > 0 else "coral")
    with k4:
        render_kpi_card("Optimal Threshold", f"P ≥ {best_pt['threshold']:.2f}", f"Max savings: R$ {best_pt['net_savings_brl']:,.0f}", accent="navy")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig_opt = go.Figure()
        fig_opt.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df["net_savings_brl"],
                mode="lines+markers",
                name="Net Savings (BRL)",
                line=dict(color=PALETTE["teal"], width=3),
            )
        )
        fig_opt.add_vline(x=sel_thr, line_dash="dash", line_color=PALETTE["coral"], annotation_text=f"Selected ({sel_thr:.2f})")
        fig_opt.add_vline(x=float(best_pt["threshold"]), line_dash="dot", line_color=PALETTE["navy"], annotation_text=f"Optimal ({best_pt['threshold']:.2f})")
        fig_opt.update_layout(title="Net Cost Savings vs. Risk Intervention Threshold", xaxis_title="Risk Probability Threshold", yaxis_title="Net Savings (BRL)", plot_bgcolor="white", paper_bgcolor="white", height=360)
        render_plotly(fig_opt)

    with col_c2:
        shap_df = pd.DataFrame(shap_sum["global_feature_importance"]).head(12).sort_values("mean_abs_shap", ascending=True)
        fig_shap = px.bar(
            shap_df,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Global SHAP Feature Importance (Top 12 Pre-Fulfillment Drivers)",
            color_discrete_sequence=[PALETTE["navy"]],
        )
        fig_shap.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=360, xaxis_title="Mean |SHAP| Impact on Log-Odds")
        render_plotly(fig_shap)

    # Interactive Single-Order Risk Scorer
    st.subheader("2. Interactive Single-Order Late-Delivery Risk Scorer (Live Inference + SHAP)")
    pipe = load_ml_pipeline()
    states = sorted(ml_preds["customer_state"].dropna().unique().tolist())
    seller_states = sorted(ml_preds["seller_state"].dropna().unique().tolist())
    cats = sorted(ml_preds["category_en"].dropna().unique().tolist())

    with st.form("live_order_scorer"):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        with r1c1:
            in_seller_state = st.selectbox("Seller State", seller_states, index=seller_states.index("SP") if "SP" in seller_states else 0)
            in_cust_state = st.selectbox("Customer State", states, index=states.index("RJ") if "RJ" in states else 0)
        with r1c2:
            in_cat = st.selectbox("Product Category", cats, index=0)
            in_price = st.number_input("Product Price (BRL)", min_value=10.0, max_value=5000.0, value=149.0, step=10.0)
        with r1c3:
            in_freight = st.number_input("Freight Cost (BRL)", min_value=1.0, max_value=500.0, value=28.0, step=2.0)
            in_dist = st.number_input("Haversine Distance (km)", min_value=1.0, max_value=4500.0, value=550.0, step=50.0)
        with r1c4:
            in_sla = st.number_input("Promised SLA (Days)", min_value=2.0, max_value=60.0, value=14.0, step=1.0)
            in_seller_rate = st.slider("Seller Trailing Delay Rate", min_value=0.0, max_value=0.60, value=float(seller_priors["smoothed_delay_rate"].median()), step=0.01)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        with r2c1:
            in_weight = st.number_input("Product Weight (g)", min_value=50.0, max_value=30000.0, value=1200.0, step=100.0)
        with r2c2:
            in_installments = st.number_input("Payment Installments", min_value=1, max_value=24, value=3, step=1)
        with r2c3:
            in_month = st.selectbox("Purchase Month", list(range(1, 13)), index=10)
        with r2c4:
            in_pay = st.selectbox("Payment Type", ["credit_card", "boleto", "voucher", "debit_card"], index=0)

        submitted = st.form_submit_button("Score Order & Explain Risk")

    region_map = {
        "SP": "Southeast", "RJ": "Southeast", "MG": "Southeast", "ES": "Southeast",
        "PR": "South", "SC": "South", "RS": "South",
        "BA": "Northeast", "PE": "Northeast", "CE": "Northeast", "RN": "Northeast",
        "PB": "Northeast", "AL": "Northeast", "SE": "Northeast", "PI": "Northeast", "MA": "Northeast",
        "DF": "Center-West", "GO": "Center-West", "MT": "Center-West", "MS": "Center-West",
    }
    row_dict = {
        "price": in_price,
        "freight_value": in_freight,
        "freight_to_price_ratio": in_freight / max(in_price, 1.0),
        "order_item_count": 1,
        "product_weight_g": in_weight,
        "product_volume_cm3": 4500.0,
        "product_photos_qty": 2,
        "haversine_distance_km": in_dist,
        "is_same_state": int(in_seller_state == in_cust_state),
        "promised_sla_days": in_sla,
        "payment_installments": in_installments,
        "purchase_month": in_month,
        "purchase_dayofweek": 2,
        "purchase_hour": 14,
        "is_weekend": 0,
        "seller_hist_orders": 25.0,
        "seller_trailing_delay_rate": in_seller_rate,
        "route_hist_orders": 120.0,
        "route_trailing_delay_rate": 0.08,
        "category_en": in_cat,
        "seller_state": in_seller_state,
        "customer_state": in_cust_state,
        "customer_region": region_map.get(in_cust_state, "North"),
        "primary_payment_type": in_pay,
    }
    X_single = pd.DataFrame([row_dict])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    prob_single = float(pipe.predict_proba(X_single)[0, 1])

    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    X_trans = pre.transform(X_single)
    feat_names = [_group_feature_name(fn) for fn in pre.get_feature_names_out()]
    if champ == "lightgbm":
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):
            sv = sv[1]
        sv_vec = np.asarray(sv)[0]
    else:
        # Exact linear SHAP contribution around training mean (0 in scaled space)
        sv_vec = np.asarray(X_trans)[0] * clf.coef_[0]

    contrib = (
        pd.DataFrame({"feature": feat_names, "shap": sv_vec})
        .groupby("feature", as_index=False)["shap"]
        .sum()
        .assign(abs_shap=lambda d: d["shap"].abs())
        .sort_values("abs_shap", ascending=False)
        .head(8)
        .sort_values("shap", ascending=True)
    )

    res_l, res_r = st.columns([0.8, 1.4])
    with res_l:
        decision = "INTERVENE (Expedite Shipping)" if prob_single >= sel_thr else "STANDARD DISPATCH"
        accent = "coral" if prob_single >= sel_thr else "teal"
        render_kpi_card("Predicted Late-Delivery Risk", f"{100.0 * prob_single:.1f}%", f"Action at thr {sel_thr:.2f}: {decision}", accent=accent)
    with res_r:
        colors = [PALETTE["coral"] if v > 0 else PALETTE["teal"] for v in contrib["shap"]]
        fig_local = go.Figure(
            go.Bar(x=contrib["shap"], y=contrib["feature"], orientation="h", marker_color=colors)
        )
        fig_local.update_layout(
            title="Per-Order SHAP Explanation (Red = Increases Delay Risk, Teal = Reduces Risk)",
            plot_bgcolor="white",
            paper_bgcolor="white",
            height=290,
            margin=dict(t=45, b=30, l=140, r=20),
        )
        render_plotly(fig_local)


def main() -> None:
    inject_custom_css()
    data = load_app_datasets()

    with st.sidebar:
        st.markdown("## O2C ERP Intelligence")
        st.caption("M.Sc. BI & Data Science Portfolio DSS")
        page = st.radio(
            "Navigation",
            [
                "1. Executive MIS Overview",
                "2. O2C Process & Statistical Proof",
                "3. Seller & Customer Segmentation",
                "4. ML Risk & Cost Optimizer",
            ],
        )
        st.markdown("---")
        kpis = data["exec_kpis"]
        st.markdown(f"**Orders:** {int(kpis['total_orders']):,}")
        st.markdown(f"**Customers:** {int(kpis['total_unique_customers']):,}")
        st.markdown(f"**OTD SLA:** {kpis['on_time_delivery_pct']:.2f}%")
        st.markdown(f"**Champion ML:** {data['model_metrics']['champion_model'].upper()}")

    if page.startswith("1."):
        page_executive_overview(data)
    elif page.startswith("2."):
        page_bottlenecks_and_stats(data)
    elif page.startswith("3."):
        page_segmentation(data)
    else:
        page_ml_and_optimizer(data)


if __name__ == "__main__":
    main()
