"""Phase 2: Formal Statistical Inference & PCA/K-Means Segmentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import REPORTS_DIR, WAREHOUSE_PATH, ensure_directories


def _spearman_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Compute 95% CI for Spearman correlation using Bonett-Wright SE."""
    if n <= 3 or abs(r) >= 1.0:
        return (r, r)
    z = np.arctanh(r)
    se = np.sqrt((1.0 + (r**2) / 2.0) / (n - 3))
    z_crit = stats.norm.ppf(1 - alpha / 2.0)
    return (float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se)))


def run_statistical_tests(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Test whether delivery delays beyond SLA reduce customer review scores."""
    df = con.execute(
        """
        SELECT
            order_id,
            AVG(review_score) AS review_score,
            MAX(is_negative_review) AS is_negative_review,
            MAX(is_late_delivery) AS is_late_delivery,
            MAX(delivery_delay_days) AS delivery_delay_days,
            MAX(positive_delay_days) AS positive_delay_days,
            SUM(price) AS order_price,
            SUM(freight_value) AS order_freight,
            AVG(haversine_distance_km) AS avg_distance_km,
            MAX(total_o2c_cycle_days) AS total_o2c_cycle_days
        FROM analytics.fact_order_items
        WHERE order_status = 'delivered'
          AND review_score IS NOT NULL
          AND is_late_delivery IS NOT NULL
        GROUP BY order_id
        """
    ).fetchdf()

    df["freight_ratio"] = np.where(df["order_price"] > 0, df["order_freight"] / df["order_price"], 0.0)
    df["log_price"] = np.log1p(df["order_price"].clip(lower=0.0))
    df["avg_distance_km"] = df["avg_distance_km"].fillna(df["avg_distance_km"].median())

    on_time = df.loc[df["is_late_delivery"] == 0, "review_score"].to_numpy()
    late = df.loc[df["is_late_delivery"] == 1, "review_score"].to_numpy()

    # 1. Mann-Whitney U test (two-sided and one-sided directional)
    u_stat, p_mw = stats.mannwhitneyu(on_time, late, alternative="two-sided")
    n1, n2 = len(on_time), len(late)
    # Rank-biserial correlation: positive means on_time reviews > late reviews
    rank_biserial_r = float((2.0 * u_stat) / (n1 * n2) - 1.0)

    # Normal-approx 95% CI for mean difference (large-sample CLT)
    mean_diff = float(np.mean(on_time) - np.mean(late))
    se_diff = float(np.sqrt(np.var(on_time, ddof=1) / n1 + np.var(late, ddof=1) / n2))
    ci_diff = [round(mean_diff - 1.96 * se_diff, 4), round(mean_diff + 1.96 * se_diff, 4)]

    # 2. Spearman rank correlation
    rho_pos, p_spear_pos = stats.spearmanr(df["positive_delay_days"], df["review_score"])
    ci_pos = _spearman_ci(float(rho_pos), len(df))

    rho_signed, p_spear_signed = stats.spearmanr(df["delivery_delay_days"], df["review_score"])
    ci_signed = _spearman_ci(float(rho_signed), len(df))

    # 3. OLS Regression with HC3 robust SE
    ols_features = ["positive_delay_days", "freight_ratio", "log_price", "avg_distance_km"]
    X_ols = sm.add_constant(df[ols_features])
    ols_model = sm.OLS(df["review_score"], X_ols).fit(cov_type="HC3")
    ols_ci = ols_model.conf_int()

    ols_results = {
        "n_obs": int(ols_model.nobs),
        "r_squared": round(float(ols_model.rsquared), 4),
        "adj_r_squared": round(float(ols_model.rsquared_adj), 4),
        "f_pvalue": float(ols_model.f_pvalue),
        "coefficients": {
            name: {
                "estimate": round(float(ols_model.params[name]), 5),
                "std_err": round(float(ols_model.bse[name]), 5),
                "p_value": float(ols_model.pvalues[name]),
                "ci_95": [round(float(ols_ci.loc[name, 0]), 5), round(float(ols_ci.loc[name, 1]), 5)],
            }
            for name in ols_model.params.index
        },
    }

    # 4. Logistic Regression predicting negative review (1-2 stars)
    logit_features = ["is_late_delivery", "positive_delay_days", "freight_ratio", "avg_distance_km"]
    X_logit = sm.add_constant(df[logit_features])
    logit_model = sm.Logit(df["is_negative_review"], X_logit).fit(disp=False)
    logit_ci = logit_model.conf_int()

    logit_results = {
        "n_obs": int(logit_model.nobs),
        "mcfadden_pseudo_r2": round(float(logit_model.prsquared), 4),
        "llr_pvalue": float(logit_model.llr_pvalue),
        "baseline_negative_review_rate": round(float(df["is_negative_review"].mean()), 4),
        "on_time_negative_review_rate": round(float(df.loc[df["is_late_delivery"] == 0, "is_negative_review"].mean()), 4),
        "late_negative_review_rate": round(float(df.loc[df["is_late_delivery"] == 1, "is_negative_review"].mean()), 4),
        "coefficients": {
            name: {
                "log_odds": round(float(logit_model.params[name]), 5),
                "odds_ratio": round(float(np.exp(logit_model.params[name])), 4),
                "p_value": float(logit_model.pvalues[name]),
                "odds_ratio_ci_95": [
                    round(float(np.exp(logit_ci.loc[name, 0])), 4),
                    round(float(np.exp(logit_ci.loc[name, 1])), 4),
                ],
            }
            for name in logit_model.params.index
        },
    }

    # Delay bucket breakdown for chart rendering
    bins = [-999, -7, 0, 3, 7, 14, 999]
    labels = ["Early (>7d)", "On-Time (0-7d early)", "Late 1-3d", "Late 4-7d", "Late 8-14d", "Late >14d"]
    df["delay_bucket"] = pd.cut(df["delivery_delay_days"], bins=bins, labels=labels)
    bucket_summary = (
        df.groupby("delay_bucket", observed=False)
        .agg(
            orders=("order_id", "count"),
            avg_review_score=("review_score", "mean"),
            negative_review_pct=("is_negative_review", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )
    bucket_summary["avg_review_score"] = bucket_summary["avg_review_score"].round(3)
    bucket_summary["negative_review_pct"] = bucket_summary["negative_review_pct"].round(2)

    return {
        "sample_size_orders": int(len(df)),
        "group_descriptive_stats": {
            "on_time_orders": int(n1),
            "late_orders": int(n2),
            "on_time_mean_review": round(float(np.mean(on_time)), 4),
            "on_time_median_review": round(float(np.median(on_time)), 4),
            "late_mean_review": round(float(np.mean(late)), 4),
            "late_median_review": round(float(np.median(late)), 4),
            "mean_review_drop": round(mean_diff, 4),
            "mean_review_drop_ci_95": ci_diff,
        },
        "mann_whitney_u": {
            "u_statistic": float(u_stat),
            "p_value": float(p_mw),
            "rank_biserial_effect_size": round(rank_biserial_r, 4),
            "significant_at_0_01": bool(p_mw < 0.01),
        },
        "spearman_correlation": {
            "positive_delay_vs_review_rho": round(float(rho_pos), 4),
            "positive_delay_p_value": float(p_spear_pos),
            "positive_delay_ci_95": [round(ci_pos[0], 4), round(ci_pos[1], 4)],
            "signed_delay_vs_review_rho": round(float(rho_signed), 4),
            "signed_delay_p_value": float(p_spear_signed),
            "signed_delay_ci_95": [round(ci_signed[0], 4), round(ci_signed[1], 4)],
        },
        "ols_regression": ols_results,
        "logistic_regression": logit_results,
        "delay_bucket_impact": bucket_summary.to_dict(orient="records"),
    }


def _evaluate_kmeans(X_scaled: np.ndarray, k_range: range, sample_size: int = 12000) -> tuple[list[dict[str, Any]], int]:
    """Evaluate Elbow inertia and Silhouette scores across k_range and pick optimal k."""
    rng = np.random.default_rng(42)
    if len(X_scaled) > sample_size:
        idx = rng.choice(len(X_scaled), size=sample_size, replace=False)
        X_sil = X_scaled[idx]
    else:
        X_sil = X_scaled

    metrics: list[dict[str, Any]] = []
    best_k = k_range.start
    best_sil = -1.0

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil_labels = km.predict(X_sil) if len(X_scaled) > sample_size else labels
        sil = float(silhouette_score(X_sil, sil_labels))
        metrics.append({"k": int(k), "inertia": round(float(km.inertia_), 2), "silhouette": round(sil, 4)})
        if sil > best_sil:
            best_sil = sil
            best_k = int(k)
    return metrics, best_k


def _assign_seller_tier_names(profiles: pd.DataFrame) -> dict[int, str]:
    """Deterministically name seller clusters based on volume, delay rate, and review score."""
    names: dict[int, str] = {}
    remaining = profiles.copy()

    # 1. Highest late delivery rate cluster -> High-Volume / Delay Risk
    worst_idx = remaining["late_delivery_pct"].idxmax()
    names[int(remaining.loc[worst_idx, "cluster_id"])] = "Delay-Prone / SLA Risk"
    remaining = remaining.drop(index=worst_idx)

    # 2. Highest GMV / orders among remaining -> Strategic Top Performers
    if not remaining.empty:
        top_vol_idx = remaining["avg_gmv_brl"].idxmax()
        names[int(remaining.loc[top_vol_idx, "cluster_id"])] = "High-Volume Top Performers"
        remaining = remaining.drop(index=top_vol_idx)

    # 3. Highest review score among remaining -> Boutique / Low-Risk Specialists
    if not remaining.empty:
        best_rev_idx = remaining["avg_review_score"].idxmax()
        names[int(remaining.loc[best_rev_idx, "cluster_id"])] = "Boutique Reliable Specialists"
        remaining = remaining.drop(index=best_rev_idx)

    for idx, row in remaining.iterrows():
        names[int(row["cluster_id"])] = f"Standard Tier {int(row['cluster_id']) + 1}"
    return names


def _assign_customer_tier_names(profiles: pd.DataFrame) -> dict[int, str]:
    """Deterministically name customer RFM clusters from centroid RFM and SLA values."""
    names: dict[int, str] = {}
    remaining = profiles.copy()

    # 1. Highest frequency / monetary -> Champions & Repeat Loyalists
    if "avg_frequency" in remaining.columns:
        vip_idx = (remaining["avg_frequency"].rank() + remaining["avg_monetary_brl"].rank()).idxmax()
        names[int(remaining.loc[vip_idx, "cluster_id"])] = "Champions & Repeat Loyalists"
        remaining = remaining.drop(index=vip_idx)

    # 2. SLA-impacted / dissatisfied cluster -> At-Risk / SLA-Impacted
    if not remaining.empty:
        at_risk = remaining[(remaining["avg_review_score"] < 3.5) | (remaining["late_delivery_pct"] > 50.0)]
        if not at_risk.empty:
            worst_idx = at_risk["avg_review_score"].idxmin()
            names[int(remaining.loc[worst_idx, "cluster_id"])] = "At-Risk / SLA-Impacted"
            remaining = remaining.drop(index=worst_idx)

    # 3. Lowest recency_days (most recent) -> Recent Active Buyers
    if not remaining.empty:
        rec_idx = remaining["avg_recency_days"].idxmin()
        names[int(remaining.loc[rec_idx, "cluster_id"])] = "Recent Active Buyers"
        remaining = remaining.drop(index=rec_idx)

    # 4. Remaining -> Dormant / Infrequent
    for _, row in remaining.iterrows():
        names[int(row["cluster_id"])] = "Dormant / Infrequent"
    return names


def run_segmentation(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run standardized PCA + K-Means on Sellers and Customers and persist to DuckDB."""
    # --- 1. Seller Operational Reliability Segmentation ---
    sellers_df = con.execute(
        """
        SELECT
            f.seller_id,
            ANY_VALUE(s.seller_state) AS seller_state,
            ANY_VALUE(s.seller_region) AS seller_region,
            COUNT(DISTINCT f.order_id) AS total_orders,
            COUNT(*) AS total_items,
            ROUND(SUM(f.item_gross_value), 2) AS total_gmv_brl,
            ROUND(100.0 * AVG(COALESCE(f.is_late_delivery, 0)), 2) AS late_delivery_pct,
            ROUND(100.0 * AVG(COALESCE(f.is_seller_late_dispatch, 0)), 2) AS late_dispatch_pct,
            ROUND(AVG(CASE WHEN f.seller_handling_days >= 0 THEN f.seller_handling_days END), 2) AS avg_handling_days,
            ROUND(AVG(f.review_score), 3) AS avg_review_score
        FROM analytics.fact_order_items f
        LEFT JOIN analytics.dim_sellers s ON f.seller_id = s.seller_id
        WHERE f.order_status = 'delivered'
        GROUP BY f.seller_id
        """
    ).fetchdf()

    sellers_df["avg_handling_days"] = sellers_df["avg_handling_days"].fillna(sellers_df["avg_handling_days"].median())
    sellers_df["avg_review_score"] = sellers_df["avg_review_score"].fillna(sellers_df["avg_review_score"].median())
    sellers_df["log_orders"] = np.log1p(sellers_df["total_orders"])
    sellers_df["log_gmv"] = np.log1p(sellers_df["total_gmv_brl"].clip(lower=0.0))

    seller_cols = [
        "log_orders",
        "log_gmv",
        "late_delivery_pct",
        "late_dispatch_pct",
        "avg_handling_days",
        "avg_review_score",
    ]
    seller_scaler = StandardScaler()
    X_seller = seller_scaler.fit_transform(sellers_df[seller_cols])

    seller_pca = PCA(n_components=2, random_state=42)
    seller_coords = seller_pca.fit_transform(X_seller)
    sellers_df["pca_1"] = seller_coords[:, 0].round(4)
    sellers_df["pca_2"] = seller_coords[:, 1].round(4)

    seller_k_eval, seller_best_k = _evaluate_kmeans(X_seller, range(3, 7))
    # Prefer k=4 if silhouette is close to best, for clear 4-tier operational segmentation
    seller_k = 4 if any(m["k"] == 4 and m["silhouette"] >= 0.22 for m in seller_k_eval) else seller_best_k
    seller_km = KMeans(n_clusters=seller_k, random_state=42, n_init=10)
    sellers_df["cluster_id"] = seller_km.fit_predict(X_seller)

    seller_profiles = (
        sellers_df.groupby("cluster_id")
        .agg(
            entity_count=("seller_id", "count"),
            avg_orders=("total_orders", "mean"),
            avg_gmv_brl=("total_gmv_brl", "mean"),
            total_gmv_brl=("total_gmv_brl", "sum"),
            late_delivery_pct=("late_delivery_pct", "mean"),
            late_dispatch_pct=("late_dispatch_pct", "mean"),
            avg_handling_days=("avg_handling_days", "mean"),
            avg_review_score=("avg_review_score", "mean"),
        )
        .reset_index()
    )
    seller_names = _assign_seller_tier_names(seller_profiles)
    sellers_df["cluster_name"] = sellers_df["cluster_id"].map(seller_names)
    seller_profiles["cluster_name"] = seller_profiles["cluster_id"].map(seller_names)
    seller_profiles["entity_type"] = "Seller"

    # --- 2. Customer RFM Segmentation ---
    rfm_df = con.execute("SELECT * FROM analytics.vw_rfm_features").fetchdf()
    rfm_df["avg_review_score"] = rfm_df["avg_review_score"].fillna(rfm_df["avg_review_score"].median())
    rfm_df["log_recency"] = np.log1p(rfm_df["recency_days"].clip(lower=0))
    rfm_df["log_frequency"] = np.log1p(rfm_df["frequency_orders"].clip(lower=0))
    rfm_df["log_monetary"] = np.log1p(rfm_df["monetary_brl"].clip(lower=0.0))

    cust_cols = ["log_recency", "log_frequency", "log_monetary", "avg_review_score", "late_order_pct"]
    cust_scaler = StandardScaler()
    X_cust = cust_scaler.fit_transform(rfm_df[cust_cols])

    cust_pca = PCA(n_components=2, random_state=42)
    cust_coords = cust_pca.fit_transform(X_cust)
    rfm_df["pca_1"] = cust_coords[:, 0].round(4)
    rfm_df["pca_2"] = cust_coords[:, 1].round(4)

    cust_k_eval, cust_best_k = _evaluate_kmeans(X_cust, range(3, 7))
    cust_k = 4 if any(m["k"] == 4 and m["silhouette"] >= 0.25 for m in cust_k_eval) else cust_best_k
    cust_km = KMeans(n_clusters=cust_k, random_state=42, n_init=10)
    rfm_df["cluster_id"] = cust_km.fit_predict(X_cust)

    cust_profiles = (
        rfm_df.groupby("cluster_id")
        .agg(
            entity_count=("customer_unique_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency_orders", "mean"),
            avg_monetary_brl=("monetary_brl", "mean"),
            total_gmv_brl=("monetary_brl", "sum"),
            late_delivery_pct=("late_order_pct", "mean"),
            avg_review_score=("avg_review_score", "mean"),
        )
        .reset_index()
    )
    cust_names = _assign_customer_tier_names(cust_profiles)
    rfm_df["cluster_name"] = rfm_df["cluster_id"].map(cust_names)
    cust_profiles["cluster_name"] = cust_profiles["cluster_id"].map(cust_names)
    cust_profiles["entity_type"] = "Customer_RFM"

    # Persist back into DuckDB analytics schema
    seller_out = sellers_df[
        [
            "seller_id",
            "seller_state",
            "seller_region",
            "total_orders",
            "total_items",
            "total_gmv_brl",
            "late_delivery_pct",
            "late_dispatch_pct",
            "avg_handling_days",
            "avg_review_score",
            "pca_1",
            "pca_2",
            "cluster_id",
            "cluster_name",
        ]
    ]
    cust_out = rfm_df[
        [
            "customer_unique_id",
            "customer_state",
            "customer_region",
            "recency_days",
            "frequency_orders",
            "monetary_brl",
            "avg_order_value_brl",
            "avg_review_score",
            "late_order_pct",
            "r_score",
            "f_score",
            "m_score",
            "pca_1",
            "pca_2",
            "cluster_id",
            "cluster_name",
        ]
    ]

    con.register("_seller_clusters_df", seller_out)
    con.execute("CREATE OR REPLACE TABLE analytics.dim_seller_clusters AS SELECT * FROM _seller_clusters_df;")
    con.unregister("_seller_clusters_df")

    con.register("_cust_rfm_df", cust_out)
    con.execute("CREATE OR REPLACE TABLE analytics.dim_customer_rfm AS SELECT * FROM _cust_rfm_df;")
    con.unregister("_cust_rfm_df")

    # Unified summary CSV
    summary_df = pd.concat([seller_profiles, cust_profiles], ignore_index=True)
    for col in summary_df.select_dtypes(include=[np.number]).columns:
        if col not in ("cluster_id", "entity_count"):
            summary_df[col] = summary_df[col].round(3)

    diagnostics = {
        "seller_segmentation": {
            "n_sellers": int(len(sellers_df)),
            "selected_k": int(seller_k),
            "pca_explained_variance_ratio": [round(float(x), 4) for x in seller_pca.explained_variance_ratio_],
            "k_evaluation": seller_k_eval,
        },
        "customer_rfm_segmentation": {
            "n_customers": int(len(rfm_df)),
            "selected_k": int(cust_k),
            "pca_explained_variance_ratio": [round(float(x), 4) for x in cust_pca.explained_variance_ratio_],
            "k_evaluation": cust_k_eval,
        },
    }
    return summary_df, diagnostics


def run_quantitative_analysis(warehouse_path: Path = WAREHOUSE_PATH) -> dict[str, Any]:
    """Execute Phase 2 statistical tests and PCA/K-Means segmentation."""
    ensure_directories()
    con = duckdb.connect(str(warehouse_path))
    try:
        stat_results = run_statistical_tests(con)
        cluster_summary, cluster_diag = run_segmentation(con)
    finally:
        con.close()

    with open(REPORTS_DIR / "statistical_tests.json", "w", encoding="utf-8") as fh:
        json.dump(stat_results, fh, indent=2)

    cluster_summary.to_csv(REPORTS_DIR / "cluster_summary.csv", index=False)

    with open(REPORTS_DIR / "clustering_diagnostics.json", "w", encoding="utf-8") as fh:
        json.dump(cluster_diag, fh, indent=2)

    return {"statistical_tests": stat_results, "clustering_diagnostics": cluster_diag}


def main() -> None:
    res = run_quantitative_analysis()
    st = res["statistical_tests"]
    mw = st["mann_whitney_u"]
    sp = st["spearman_correlation"]
    cd = res["clustering_diagnostics"]
    print(
        f"[quant] Mann-Whitney U={mw['u_statistic']:.1f}, p={mw['p_value']:.2e}, "
        f"mean review drop={st['group_descriptive_stats']['mean_review_drop']:.3f} stars"
    )
    print(f"[quant] Spearman rho(positive_delay, review)={sp['positive_delay_vs_review_rho']:.4f} (p={sp['positive_delay_p_value']:.2e})")
    print(f"[quant] Seller clusters: k={cd['seller_segmentation']['selected_k']}, Customer RFM clusters: k={cd['customer_rfm_segmentation']['selected_k']}")


if __name__ == "__main__":
    main()
