"""Phase 5: Export publication-grade PNG charts and 2-page Consulting Report PDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF, XPos, YPos

from src.config import APP_DATA_DIR, CHARTS_DIR, PALETTE, REPORTS_DIR, ensure_directories

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _load_artifacts() -> dict[str, Any]:
    orders = pd.read_parquet(APP_DATA_DIR / "orders_summary.parquet")
    sellers = pd.read_parquet(APP_DATA_DIR / "seller_clusters.parquet")
    customers = pd.read_parquet(APP_DATA_DIR / "customer_rfm.parquet")
    ml_preds = pd.read_parquet(APP_DATA_DIR / "ml_test_predictions.parquet")

    with open(APP_DATA_DIR / "executive_kpis.json", encoding="utf-8") as fh:
        kpis = json.load(fh)
    with open(REPORTS_DIR / "statistical_tests.json", encoding="utf-8") as fh:
        stat_tests = json.load(fh)
    with open(REPORTS_DIR / "model_metrics.json", encoding="utf-8") as fh:
        model_metrics = json.load(fh)
    with open(REPORTS_DIR / "shap_summary.json", encoding="utf-8") as fh:
        shap_summary = json.load(fh)
    with open(REPORTS_DIR / "optimization_summary.json", encoding="utf-8") as fh:
        opt_summary = json.load(fh)

    return {
        "orders": orders,
        "sellers": sellers,
        "customers": customers,
        "ml_preds": ml_preds,
        "kpis": kpis,
        "stat_tests": stat_tests,
        "model_metrics": model_metrics,
        "shap_summary": shap_summary,
        "opt_summary": opt_summary,
    }


def chart_01_executive_trend(data: dict[str, Any]) -> Path:
    orders = data["orders"]
    delivered = orders[orders["order_status"] == "delivered"]

    monthly = (
        orders.groupby("year_month", as_index=False)
        .agg(gmv_brl=("gmv_brl", "sum"), orders=("order_id", "count"))
        .sort_values("year_month")
    )
    reg = (
        delivered.groupby("customer_region", as_index=False)
        .agg(otd_pct=("is_late_delivery", lambda s: 100.0 * (1.0 - s.mean())), orders=("order_id", "count"))
        .sort_values("otd_pct", ascending=True)
    )

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(monthly))
    ax1.bar(x, monthly["gmv_brl"] / 1e6, color=PALETTE["navy"], alpha=0.88, label="GMV (R$ Millions)")
    ax1.set_ylabel("GMV (R$ Millions)", color=PALETTE["navy"], fontweight="bold")
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(monthly["year_month"].iloc[::2], rotation=45, ha="right", fontsize=8.5)
    ax1.set_title("Monthly GMV & Order Volume Growth", fontsize=12, fontweight="bold", color=PALETTE["navy"])

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["orders"], color=PALETTE["teal"], marker="o", linewidth=2.2, markersize=4, label="Orders")
    ax2.set_ylabel("Total Orders", color=PALETTE["teal"], fontweight="bold")
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=9)

    colors = [PALETTE["coral"] if v < 90.0 else PALETTE["teal"] for v in reg["otd_pct"]]
    bars = ax3.barh(reg["customer_region"], reg["otd_pct"], color=colors, height=0.55)
    ax3.axvline(data["kpis"]["on_time_delivery_pct"], color=PALETTE["navy"], linestyle="--", linewidth=1.4, label=f"National Avg ({data['kpis']['on_time_delivery_pct']:.1f}%)")
    ax3.set_xlim(70, 100)
    ax3.set_xlabel("On-Time Delivery (%)")
    ax3.set_title("On-Time Delivery SLA by Brazilian Region", fontsize=12, fontweight="bold", color=PALETTE["navy"])
    ax3.legend(loc="lower right", fontsize=9)
    for bar, val in zip(bars, reg["otd_pct"]):
        ax3.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")

    fig.suptitle("O2C Executive MIS Overview — Revenue Scale & Regional Fulfillment Reliability", fontsize=14, fontweight="bold", color=PALETTE["navy"], y=1.01)
    fig.tight_layout()
    out = CHARTS_DIR / "01_executive_gmv_otd_trend.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_02_bottlenecks_and_stats(data: dict[str, Any]) -> Path:
    orders = data["orders"]
    delivered = orders[orders["order_status"] == "delivered"]
    st_res = data["stat_tests"]

    reg_stages = (
        delivered.groupby("customer_region", as_index=False)
        .agg(
            approval=("approval_hours", lambda s: float(s.mean() / 24.0)),
            handling=("seller_handling_days", "mean"),
            transit=("carrier_transit_days", "mean"),
        )
        .assign(total=lambda d: d["approval"] + d["handling"] + d["transit"])
        .sort_values("total", ascending=True)
    )

    bucket_df = pd.DataFrame(st_res["delay_bucket_impact"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    y = np.arange(len(reg_stages))
    ax1.barh(y, reg_stages["approval"], color=PALETTE["slate"], label="Order Approval")
    ax1.barh(y, reg_stages["handling"], left=reg_stages["approval"], color=PALETTE["teal"], label="Seller Handling")
    ax1.barh(y, reg_stages["transit"], left=reg_stages["approval"] + reg_stages["handling"], color=PALETTE["navy"], label="Carrier Transit")
    ax1.set_yticks(y)
    ax1.set_yticklabels(reg_stages["customer_region"], fontsize=9.5)
    ax1.set_xlabel("Average Cycle Duration (Days)")
    ax1.set_title("O2C Stage Latency Decomposition by Region", fontsize=12, fontweight="bold", color=PALETTE["navy"])
    ax1.legend(loc="lower right", fontsize=9)

    bx = np.arange(len(bucket_df))
    ax2.bar(bx, bucket_df["avg_review_score"], color=PALETTE["navy"], alpha=0.88, width=0.55, label="Avg Review Score (1-5)")
    ax2.set_ylim(1.0, 5.2)
    ax2.set_ylabel("Avg Review Score (Stars)", color=PALETTE["navy"], fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(bucket_df["delay_bucket"], rotation=25, ha="right", fontsize=8.5)
    ax2.set_title("Review Score Cliff vs. Delivery Delay (Mann-Whitney p < 1e-100)", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])

    ax2_r = ax2.twinx()
    ax2_r.plot(bx, bucket_df["negative_review_pct"], color=PALETTE["coral"], marker="s", linewidth=2.5, markersize=6, label="Negative Review % (1-2★)")
    ax2_r.set_ylim(0, 100)
    ax2_r.set_ylabel("Negative Review Rate (%)", color=PALETTE["coral"], fontweight="bold")
    ax2_r.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center left", frameon=True, fontsize=8.5)

    fig.suptitle("O2C Bottleneck Diagnostics & Statistical Impact of SLA Breaches", fontsize=14, fontweight="bold", color=PALETTE["navy"], y=1.01)
    fig.tight_layout()
    out = CHARTS_DIR / "02_o2c_bottlenecks_review_impact.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_03_pca_segmentation(data: dict[str, Any]) -> Path:
    sellers = data["sellers"]
    customers = data["customers"].sample(n=min(5000, len(data["customers"])), random_state=42)

    palette_list = [PALETTE["navy"], PALETTE["teal"], PALETTE["coral"], PALETTE["amber"], PALETTE["slate"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))

    for i, (cname, grp) in enumerate(sellers.groupby("cluster_name")):
        ax1.scatter(
            grp["pca_1"],
            grp["pca_2"],
            s=np.clip(np.sqrt(grp["total_orders"]) * 8, 18, 220),
            alpha=0.72,
            color=palette_list[i % len(palette_list)],
            label=f"{cname} (n={len(grp)})",
            edgecolors="white",
            linewidth=0.4,
        )
    ax1.set_title("Seller Operational Reliability Tiers (PCA + K-Means)", fontsize=12, fontweight="bold", color=PALETTE["navy"])
    ax1.set_xlabel("PCA Component 1 (Scale & Volume)")
    ax1.set_ylabel("PCA Component 2 (SLA Delay & Dispatch Risk)")
    ax1.legend(loc="best", fontsize=8.2, frameon=True)

    for i, (cname, grp) in enumerate(customers.groupby("cluster_name")):
        ax2.scatter(
            grp["pca_1"],
            grp["pca_2"],
            s=16,
            alpha=0.55,
            color=palette_list[i % len(palette_list)],
            label=f"{cname}",
        )
    ax2.set_title("Customer RFM Value Tiers (PCA + K-Means, 5k sample)", fontsize=12, fontweight="bold", color=PALETTE["navy"])
    ax2.set_xlabel("PCA Component 1 (Spend & Loyalty)")
    ax2.set_ylabel("PCA Component 2 (Recency & SLA Friction)")
    ax2.legend(loc="best", fontsize=8.2, frameon=True)

    fig.suptitle("Multivariate Segmentation: Seller Reliability & Customer RFM Structure", fontsize=14, fontweight="bold", color=PALETTE["navy"], y=1.01)
    fig.tight_layout()
    out = CHARTS_DIR / "03_pca_kmeans_segmentation.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_04_ml_and_optimization(data: dict[str, Any]) -> Path:
    mm = data["model_metrics"]
    shap_df = pd.DataFrame(data["shap_summary"]["global_feature_importance"]).head(10).sort_values("mean_abs_shap", ascending=True)
    curve_df = pd.DataFrame(data["opt_summary"]["threshold_sensitivity_curve"])
    opt_pol = data["opt_summary"]["optimal_policy"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. ROC Curves
    rc = mm["roc_curves"]
    ax1.plot(rc["lightgbm_fpr"], rc["lightgbm_tpr"], color=PALETTE["teal"], linewidth=2.4, label=f"LightGBM (AUC={mm['models']['lightgbm']['roc_auc']:.3f})")
    ax1.plot(rc["logreg_fpr"], rc["logreg_tpr"], color=PALETTE["navy"], linestyle="--", linewidth=2.0, label=f"LogReg (AUC={mm['models']['logistic_regression']['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("Chronological Out-of-Time ROC", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax1.legend(loc="lower right", fontsize=8.5)

    # 2. Global SHAP
    ax2.barh(shap_df["feature"], shap_df["mean_abs_shap"], color=PALETTE["navy"], height=0.65)
    ax2.set_xlabel("Mean |SHAP Value| (Log-Odds)")
    ax2.set_title("Top 10 Pre-Fulfillment SHAP Drivers", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax2.tick_params(axis="y", labelsize=8.5)

    # 3. Cost Optimization Curve
    ax3.plot(curve_df["threshold"], curve_df["net_savings_brl"] / 1000.0, color=PALETTE["teal"], linewidth=2.4, marker="o", markersize=3.5)
    ax3.axvline(opt_pol["threshold"], color=PALETTE["coral"], linestyle="--", linewidth=1.6, label=f"Opt Thr={opt_pol['threshold']:.2f}\nSavings=R$ {opt_pol['net_savings_brl']/1000:.1f}k")
    ax3.axhline(0, color="#64748B", linewidth=0.9)
    ax3.set_xlabel("Intervention Threshold P(Late)")
    ax3.set_ylabel("Net Savings (R$ Thousands)")
    ax3.set_title("Prescriptive Intervention Cost Curve", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
    ax3.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Predictive ML Performance, SHAP Explainability & Cost Optimization", fontsize=13.5, fontweight="bold", color=PALETTE["navy"], y=1.02)
    fig.tight_layout()
    out = CHARTS_DIR / "04_ml_roc_shap_optimization.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


class ConsultingPDF(FPDF):
    """Custom 2-page Consulting Report PDF template."""

    def header(self) -> None:
        if self.page_no() == 1:
            self.set_fill_color(27, 54, 93)
            self.rect(0, 0, 210, 26, "F")
            self.set_xy(12, 6)
            self.set_font("Helvetica", "B", 15)
            self.set_text_color(255, 255, 255)
            self.cell(0, 7, "Enterprise O2C ERP Analytics & Delivery Optimization DSS", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.set_x(12)
            self.set_font("Helvetica", "", 9.5)
            self.set_text_color(203, 213, 225)
            self.cell(0, 5, "Executive Consulting Report | DuckDB Star Schema, Statistical Inference, ML + SHAP & Monte Carlo Optimization", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(6)
        else:
            self.set_fill_color(27, 54, 93)
            self.rect(0, 0, 210, 12, "F")
            self.set_xy(12, 3)
            self.set_font("Helvetica", "B", 9.5)
            self.set_text_color(255, 255, 255)
            self.cell(0, 6, "O2C ERP Intelligence DSS - Predictive ML, Optimization & Strategic Roadmap", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(4)

    def footer(self) -> None:
        self.set_y(-11)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 6, f"M.Sc. Business Intelligence & Data Science Portfolio (Olist ERP Benchmark) | Page {self.page_no()} / 2", align="C")


def generate_consulting_pdf(data: dict[str, Any], chart2_path: Path, chart4_path: Path) -> Path:
    kpis = data["kpis"]
    st_res = data["stat_tests"]
    mm = data["model_metrics"]
    opt = data["opt_summary"]

    desc = st_res["group_descriptive_stats"]
    mw = st_res["mann_whitney_u"]
    sp = st_res["spearman_correlation"]
    logit = st_res["logistic_regression"]
    champ = mm["champion_model"]
    cm = mm["models"][champ]
    op = opt["optimal_policy"]
    mc = opt["monte_carlo_validation"]
    sla = opt["sla_buffer_optimization"]

    pdf = ConsultingPDF()
    pdf.set_auto_page_break(auto=False)

    # --- PAGE 1 ---
    pdf.add_page()
    pdf.set_y(30)
    pdf.set_text_color(27, 54, 93)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 7, "1. Executive Summary & Reconciled O2C Warehouse KPIs", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.multi_cell(
        0,
        4.6,
        (
            f"Integrating 9 relational Olist ERP tables (1.55M raw rows) into a DuckDB Star Schema (112,650 fact order line items, "
            f"100% GMV reconciliation) reveals an enterprise GMV of R$ {kpis['total_gmv_brl']:,.2f} across {int(kpis['total_orders']):,} valid orders "
            f"and {int(kpis['total_unique_customers']):,} unique customers. While baseline On-Time Delivery (OTD) stands at {kpis['on_time_delivery_pct']:.2f}% "
            f"(avg O2C cycle: {kpis['avg_o2c_cycle_days']:.2f} days), the {kpis['late_delivery_pct']:.2f}% of orders breaching SLA drive severe customer satisfaction loss."
        ),
    )
    pdf.ln(3)

    # KPI summary boxes
    kpi_items = [
        ("Total GMV", f"R$ {kpis['total_gmv_brl']/1e6:,.2f}M"),
        ("Total Orders", f"{int(kpis['total_orders']):,}"),
        ("On-Time SLA", f"{kpis['on_time_delivery_pct']:.2f}%"),
        ("Avg O2C Cycle", f"{kpis['avg_o2c_cycle_days']:.2f} days"),
        ("Avg Review", f"{kpis['avg_review_score']:.2f} / 5.0"),
    ]
    box_w = 35.6
    start_x = 12
    y_box = pdf.get_y()
    for i, (lbl, val) in enumerate(kpi_items):
        x = start_x + i * (box_w + 2)
        pdf.set_fill_color(244, 246, 249)
        pdf.set_draw_color(203, 213, 225)
        pdf.rect(x, y_box, box_w, 15, "FD")
        pdf.set_xy(x + 2, y_box + 2)
        pdf.set_font("Helvetica", "B", 7.5)
        pdf.set_text_color(90, 107, 124)
        pdf.cell(box_w - 4, 4, lbl, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_x(x + 2)
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(27, 54, 93)
        pdf.cell(box_w - 4, 6, val)

    pdf.set_y(y_box + 19)
    pdf.set_text_color(27, 54, 93)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 7, "2. Quantitative Validation: Delivery Delay Impact on Customer Satisfaction", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 9.2)
    or_late = logit["coefficients"]["is_late_delivery"]["odds_ratio"]
    pdf.multi_cell(
        0,
        4.6,
        (
            f"- Mann-Whitney U Test (n={st_res['sample_size_orders']:,} orders): On-time orders average {desc['on_time_mean_review']:.2f} stars vs. "
            f"{desc['late_mean_review']:.2f} stars for late orders - a statistically significant drop of -{desc['mean_review_drop']:.2f} stars "
            f"(p={mw['p_value']:.2e}, rank-biserial r={mw['rank_biserial_effect_size']:.3f}).\n"
            f"- Spearman Rank Correlation: Positive delay days correlate negatively with review score (rho={sp['positive_delay_vs_review_rho']:.3f}, p={sp['positive_delay_p_value']:.2e}).\n"
            f"- Logistic Regression (1-2 Star Risk): Late delivery increases negative-review odds by {or_late:.2f}x "
            f"(late negative-review rate {100*logit['late_negative_review_rate']:.1f}% vs. {100*logit['on_time_negative_review_rate']:.1f}% on-time)."
        ),
    )
    pdf.ln(3)
    pdf.image(str(chart2_path), x=10, y=pdf.get_y(), w=190)

    # --- PAGE 2 ---
    pdf.add_page()
    pdf.set_y(16)
    pdf.set_text_color(27, 54, 93)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 7, "3. Leakage-Free Machine Learning & Prescriptive Optimization Results", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.multi_cell(
        0,
        4.6,
        (
            f"- Chronological 80/20 Validation (Cutoff: {mm['split_cutoff_timestamp'][:10]}): Using strictly pre-fulfillment features "
            f"(causal seller trailing delay rate, Haversine distance, freight ratio, weight/volume, promised SLA), {champ.upper()} achieved "
            f"ROC-AUC={cm['roc_auc']:.4f}, PR-AUC={cm['pr_auc']:.4f}, Brier={cm['brier_score']:.4f}, and Precision@Top10%={100*cm['precision_at_top10_pct']:.1f}% "
            f"({cm['lift_at_top10_pct']:.2f}x lift vs. baseline), outperforming LightGBM (ROC-AUC={mm['models']['lightgbm']['roc_auc']:.4f}) under post-strike distribution shift.\n"
            f"- Scipy Cost Optimization: Intervening with expedited shipping (R$ {opt['parameters']['intervention_cost_brl']:.0f}/order) at "
            f"optimal risk threshold P(Late) >= {op['threshold']:.2f} reduces out-of-time test operational cost from R$ {op['baseline_cost_brl']:,.0f} "
            f"to R$ {op['optimized_cost_brl']:,.0f} - delivering R$ {op['net_savings_brl']:,.0f} net savings ({op['net_savings_pct']:.2f}%, "
            f"annualized R$ {op['annualized_net_savings_brl']:,.0f}/yr).\n"
            f"- Monte Carlo Robustness (1,000 trials): 90% CI net savings [R$ {mc['p05_net_savings_brl']:,.0f}, R$ {mc['p95_net_savings_brl']:,.0f}] "
            f"with P(ROI > 0) = {100*mc['prob_positive_roi']:.1f}%.\n"
            f"- SLA Buffer Calibration: Adding +{sla['optimal_sla_buffer_days']:.2f} buffer days reduces SLA breach rate from "
            f"{sla['baseline_late_rate_pct']:.2f}% to {sla['projected_late_rate_pct']:.2f}%."
        ),
    )
    pdf.ln(3)
    pdf.image(str(chart4_path), x=10, y=pdf.get_y(), w=190)

    pdf.set_y(pdf.get_y() + 65)
    pdf.set_text_color(27, 54, 93)
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.cell(0, 7, "4. Strategic ERP & Supply-Chain Recommendations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 9.2)
    pdf.multi_cell(
        0,
        4.6,
        (
            "1. Automate Risk-Gated Expedited Routing: Integrate the LightGBM scorer into ERP order confirmation so orders with P(Late) >= "
            f"{op['threshold']:.2f} automatically route to priority carriers.\n"
            "2. Enforce Seller SLA Governance by Cluster: Require 'Delay-Prone / SLA Risk' sellers (PCA+KMeans Tier) to pre-stage top SKUs in "
            "regional cross-docks or face automated buy-box throttling.\n"
            "3. Proactive Churn Recovery for High-Ticket Segments: Pair late-delivery alerts with automated recovery vouchers for 'High-Ticket Buyers' "
            "and 'Champions' to prevent 1-2 star review attrition."
        ),
    )

    out_pdf = REPORTS_DIR / "o2c_consulting_report.pdf"
    pdf.output(str(out_pdf))
    return out_pdf


def export_all() -> dict[str, str]:
    ensure_directories()
    data = _load_artifacts()
    c1 = chart_01_executive_trend(data)
    c2 = chart_02_bottlenecks_and_stats(data)
    c3 = chart_03_pca_segmentation(data)
    c4 = chart_04_ml_and_optimization(data)
    pdf_path = generate_consulting_pdf(data, c2, c4)
    return {
        "chart_01": str(c1),
        "chart_02": str(c2),
        "chart_03": str(c3),
        "chart_04": str(c4),
        "pdf_report": str(pdf_path),
    }


def main() -> None:
    outputs = export_all()
    for key, val in outputs.items():
        print(f"[export] Generated {key}: {val}")


if __name__ == "__main__":
    main()
