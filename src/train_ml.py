"""Phase 3A: Leakage-Free Late-Delivery Risk Prediction (Chronological Split + SHAP)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    APP_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    WAREHOUSE_PATH,
    ensure_directories,
)

NUMERIC_FEATURES = [
    "price",
    "freight_value",
    "freight_to_price_ratio",
    "order_item_count",
    "product_weight_g",
    "product_volume_cm3",
    "product_photos_qty",
    "haversine_distance_km",
    "is_same_state",
    "promised_sla_days",
    "payment_installments",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "is_weekend",
    "seller_hist_orders",
    "seller_trailing_delay_rate",
    "route_hist_orders",
    "route_trailing_delay_rate",
]

CATEGORICAL_FEATURES = [
    "category_en",
    "seller_state",
    "customer_state",
    "customer_region",
    "primary_payment_type",
]


def _compute_causal_trailing_rate(
    df: pd.DataFrame,
    group_col: str,
    prior_rate: float,
    smoothing: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal trailing delivery count & Bayesian smoothed delay rate.

    For each order placed at purchase_ts, only orders in the same group whose
    actual delivery timestamp (order_delivered_customer_ts) occurred strictly BEFORE
    purchase_ts are included—preventing any target leakage across overlapping orders.
    """
    n = len(df)
    hist_counts = np.zeros(n, dtype=np.float64)
    hist_rates = np.full(n, prior_rate, dtype=np.float64)

    purchase_ns = pd.to_datetime(df["order_purchase_ts"]).astype("datetime64[ns]").astype("int64").to_numpy()
    delivered_ns = pd.to_datetime(df["order_delivered_customer_ts"]).astype("datetime64[ns]").astype("int64").to_numpy()
    late_vals = df["is_late_delivery"].astype(np.float64).to_numpy()

    for _, idx in df.groupby(group_col, sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        if len(pos) <= 1:
            continue

        d_times = delivered_ns[pos]
        d_late = late_vals[pos]
        order = np.argsort(d_times, kind="mergesort")
        sorted_d = d_times[order]
        cum_late = np.cumsum(d_late[order])

        p_times = purchase_ns[pos]
        # Number of prior deliveries strictly completed before purchase_ts
        k = np.searchsorted(sorted_d, p_times, side="left")
        counts = k.astype(np.float64)
        late_sums = np.where(k > 0, cum_late[np.maximum(k - 1, 0)], 0.0)

        hist_counts[pos] = counts
        hist_rates[pos] = (late_sums + smoothing * prior_rate) / (counts + smoothing)

    return hist_counts, hist_rates


def load_order_modeling_frame(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Extract delivered order-level dataset with strictly pre-fulfillment features."""
    df = con.execute(
        """
        WITH item_ranked AS (
            SELECT
                f.*,
                COALESCE(p.category_en, 'uncategorized') AS category_en,
                p.product_weight_g,
                p.product_volume_cm3,
                p.product_photos_qty,
                ROW_NUMBER() OVER (PARTITION BY f.order_id ORDER BY f.price DESC, f.order_item_id ASC) AS rn
            FROM analytics.fact_order_items f
            LEFT JOIN analytics.dim_products p
              ON f.product_id = p.product_id
            WHERE f.order_status = 'delivered'
              AND f.order_purchase_ts IS NOT NULL
              AND f.order_delivered_customer_ts IS NOT NULL
              AND f.order_estimated_delivery_ts IS NOT NULL
              AND f.is_late_delivery IS NOT NULL
        ),
        order_agg AS (
            SELECT
                order_id,
                SUM(price) AS price,
                SUM(freight_value) AS freight_value,
                MAX(order_item_count) AS order_item_count,
                AVG(haversine_distance_km) AS haversine_distance_km,
                MAX(is_same_state) AS is_same_state,
                MAX(promised_sla_days) AS promised_sla_days,
                MAX(payment_installments) AS payment_installments,
                MAX(is_late_delivery) AS is_late_delivery,
                MAX(delivery_delay_days) AS delivery_delay_days,
                MAX(positive_delay_days) AS positive_delay_days,
                AVG(review_score) AS review_score
            FROM item_ranked
            GROUP BY order_id
        )
        SELECT
            ir.order_id,
            ir.order_purchase_ts,
            ir.order_delivered_customer_ts,
            ir.seller_id,
            ir.seller_state,
            ir.customer_state,
            ir.customer_region,
            ir.category_en,
            ir.primary_payment_type,
            oa.price,
            oa.freight_value,
            oa.order_item_count,
            COALESCE(ir.product_weight_g, 0.0) AS product_weight_g,
            COALESCE(ir.product_volume_cm3, 0.0) AS product_volume_cm3,
            COALESCE(ir.product_photos_qty, 1.0) AS product_photos_qty,
            oa.haversine_distance_km,
            oa.is_same_state,
            oa.promised_sla_days,
            oa.payment_installments,
            EXTRACT(MONTH FROM ir.order_purchase_ts) AS purchase_month,
            EXTRACT(ISODOW FROM ir.order_purchase_ts) AS purchase_dayofweek,
            EXTRACT(HOUR FROM ir.order_purchase_ts) AS purchase_hour,
            CASE WHEN EXTRACT(ISODOW FROM ir.order_purchase_ts) IN (6, 7) THEN 1 ELSE 0 END AS is_weekend,
            oa.is_late_delivery,
            oa.delivery_delay_days,
            oa.positive_delay_days,
            oa.review_score
        FROM item_ranked ir
        INNER JOIN order_agg oa ON ir.order_id = oa.order_id
        WHERE ir.rn = 1
        ORDER BY ir.order_purchase_ts ASC, ir.order_id ASC
        """
    ).fetchdf()

    df["order_purchase_ts"] = pd.to_datetime(df["order_purchase_ts"])
    df["order_delivered_customer_ts"] = pd.to_datetime(df["order_delivered_customer_ts"])
    df["freight_to_price_ratio"] = np.where(df["price"] > 0, df["freight_value"] / df["price"], 0.0)
    df["route_key"] = df["seller_state"].fillna("UNK") + "_" + df["customer_state"].fillna("UNK")

    # Group rare categories to keep OHE compact and generalize cleanly
    top_cats = df["category_en"].value_counts().nlargest(25).index
    df["category_en"] = np.where(df["category_en"].isin(top_cats), df["category_en"], "other")

    return df.reset_index(drop=True)


def _evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, Brier Score, F1, and Precision@Top10% Risk."""
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    # Best F1 across thresholds + fixed 0.5 F1
    y_pred_default = (y_prob >= threshold).astype(int)
    f1_at_05 = float(f1_score(y_true, y_pred_default, zero_division=0))

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    denom = precisions + recalls
    f1_scores = np.divide(2.0 * precisions * recalls, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])
    best_f1_thr = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) > 0 else 0.5

    # Precision@Top10% Risk
    top_k = max(1, int(np.ceil(0.10 * len(y_true))))
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    precision_at_10 = float(np.mean(y_true[top_idx]))
    lift_at_10 = float(precision_at_10 / max(float(np.mean(y_true)), 1e-9))

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "f1_at_0_5": round(f1_at_05, 4),
        "best_f1": round(best_f1, 4),
        "best_f1_threshold": round(best_f1_thr, 4),
        "precision_at_top10_pct": round(precision_at_10, 4),
        "lift_at_top10_pct": round(lift_at_10, 2),
    }


def _build_preprocessor() -> ColumnTransformer:
    numeric_tf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_tf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_tf, NUMERIC_FEATURES),
            ("cat", cat_tf, CATEGORICAL_FEATURES),
        ]
    )


def _group_feature_name(encoded_name: str) -> str:
    """Map ColumnTransformer encoded column name back to original base feature name."""
    if encoded_name.startswith("num__"):
        return encoded_name[len("num__") :]
    if encoded_name.startswith("cat__"):
        rest = encoded_name[len("cat__") :]
        for cat in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if rest.startswith(cat + "_"):
                return cat
        return rest
    return encoded_name


def _compute_shap_summary(
    best_model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    sample_size: int = 1200,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute global SHAP importances and per-order top SHAP explanations."""
    rng = np.random.default_rng(42)
    if len(X_test) > sample_size:
        sample_idx = np.sort(rng.choice(len(X_test), size=sample_size, replace=False))
    else:
        sample_idx = np.arange(len(X_test))

    X_sample = X_test.iloc[sample_idx].copy()
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X_trans = pre.transform(X_sample)
    feature_names = list(pre.get_feature_names_out())

    if best_model_name == "lightgbm":
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_trans)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(base_val[1] if len(base_val) > 1 else base_val[0])
        else:
            base_val = float(base_val)
    else:
        X_bg = pre.transform(X_test.iloc[: min(300, len(X_test))])
        explainer = shap.LinearExplainer(clf, X_bg)
        shap_vals = explainer.shap_values(X_trans)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])

    # Aggregate |SHAP| by base feature
    base_names = [_group_feature_name(fn) for fn in feature_names]
    shap_df = pd.DataFrame(shap_vals, columns=base_names)
    grouped_shap = shap_df.T.groupby(level=0).sum().T

    global_importance = (
        grouped_shap.abs()
        .mean(axis=0)
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "feature", 0: "mean_abs_shap"})
    )
    global_importance["mean_abs_shap"] = global_importance["mean_abs_shap"].round(5)

    # Top 3 drivers per sampled order
    top_drivers: list[str] = []
    for i in range(len(grouped_shap)):
        row_s = grouped_shap.iloc[i]
        top3 = row_s.abs().nlargest(3).index
        parts = [f"{col} ({row_s[col]:+.2f})" for col in top3]
        top_drivers.append("; ".join(parts))

    sample_meta = pd.DataFrame(
        {
            "sample_pos": sample_idx,
            "top_shap_drivers": top_drivers,
        }
    )

    summary = {
        "model_used": best_model_name,
        "sample_size": int(len(X_sample)),
        "expected_log_odds": round(base_val, 5),
        "global_feature_importance": global_importance.to_dict(orient="records"),
    }
    return summary, sample_meta


def export_app_data(
    con: duckdb.DuckDBPyConnection,
    test_pred_df: pd.DataFrame,
    seller_stats: pd.DataFrame,
) -> dict[str, float]:
    """Export compact cloud-ready Parquet & JSON artifacts into data/app_data/ (< 25 MB)."""
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Order-level summary for Page 1 & Page 2
    orders_summary = con.execute(
        """
        WITH order_base AS (
            SELECT
                f.order_id,
                CAST(MIN(f.order_purchase_ts) AS DATE) AS purchase_date,
                STRFTIME(MIN(f.order_purchase_ts), '%Y-%m') AS year_month,
                ANY_VALUE(f.order_status) AS order_status,
                ANY_VALUE(f.customer_state) AS customer_state,
                ANY_VALUE(f.customer_region) AS customer_region,
                ANY_VALUE(f.seller_state) AS seller_state,
                ANY_VALUE(COALESCE(p.category_en, 'uncategorized')) AS category_en,
                ROUND(SUM(f.item_gross_value), 2) AS gmv_brl,
                ROUND(SUM(f.price), 2) AS net_revenue_brl,
                ROUND(SUM(f.freight_value), 2) AS freight_brl,
                ROUND(AVG(f.review_score), 2) AS review_score,
                MAX(f.is_negative_review) AS is_negative_review,
                ROUND(MAX(CASE WHEN f.approval_hours >= 0 THEN f.approval_hours END), 2) AS approval_hours,
                ROUND(MAX(CASE WHEN f.seller_handling_days >= 0 THEN f.seller_handling_days END), 2) AS seller_handling_days,
                ROUND(MAX(CASE WHEN f.carrier_transit_days >= 0 THEN f.carrier_transit_days END), 2) AS carrier_transit_days,
                ROUND(MAX(CASE WHEN f.total_o2c_cycle_days >= 0 THEN f.total_o2c_cycle_days END), 2) AS total_o2c_cycle_days,
                ROUND(MAX(f.promised_sla_days), 2) AS promised_sla_days,
                ROUND(MAX(f.delivery_delay_days), 2) AS delivery_delay_days,
                ROUND(MAX(f.positive_delay_days), 2) AS positive_delay_days,
                MAX(f.is_late_delivery) AS is_late_delivery,
                ROUND(AVG(f.haversine_distance_km), 1) AS haversine_distance_km
            FROM analytics.fact_order_items f
            LEFT JOIN analytics.dim_products p ON f.product_id = p.product_id
            WHERE f.order_status NOT IN ('canceled', 'unavailable')
            GROUP BY f.order_id
        )
        SELECT * FROM order_base
        """
    ).fetchdf()
    orders_summary.to_parquet(APP_DATA_DIR / "orders_summary.parquet", index=False, compression="zstd")

    # 2. Seller clusters
    seller_clusters = con.execute("SELECT * FROM analytics.dim_seller_clusters").fetchdf()
    seller_clusters.to_parquet(APP_DATA_DIR / "seller_clusters.parquet", index=False, compression="zstd")

    # 3. Customer RFM (compact subset of columns for cloud size)
    cust_rfm = con.execute(
        """
        SELECT
            customer_unique_id,
            customer_state,
            customer_region,
            recency_days,
            frequency_orders,
            monetary_brl,
            avg_review_score,
            late_order_pct,
            pca_1,
            pca_2,
            cluster_id,
            cluster_name
        FROM analytics.dim_customer_rfm
        """
    ).fetchdf()
    cust_rfm.to_parquet(APP_DATA_DIR / "customer_rfm.parquet", index=False, compression="zstd")

    # 4. ML Test Predictions
    test_pred_df.to_parquet(APP_DATA_DIR / "ml_test_predictions.parquet", index=False, compression="zstd")

    # 5. Seller & Route priors for live order scorer
    seller_stats.to_parquet(APP_DATA_DIR / "seller_priors.parquet", index=False, compression="zstd")

    kpis_row = con.execute("SELECT * FROM analytics.vw_executive_kpis").fetchdf().to_dict(orient="records")[0]
    kpis = {k: (float(v) if hasattr(v, "item") else v) for k, v in kpis_row.items()}
    with open(APP_DATA_DIR / "executive_kpis.json", "w", encoding="utf-8") as fh:
        json.dump(kpis, fh, indent=2)

    sizes_mb = {
        p.name: round(p.stat().st_size / (1024 * 1024), 3)
        for p in APP_DATA_DIR.iterdir()
        if p.is_file()
    }
    sizes_mb["total_app_data_mb"] = round(sum(sizes_mb.values()), 3)
    return sizes_mb


def train_and_evaluate(warehouse_path: Path = WAREHOUSE_PATH) -> dict[str, Any]:
    """Run leakage-free ML training, chronological evaluation, SHAP, and app export."""
    ensure_directories()
    con = duckdb.connect(str(warehouse_path))
    try:
        df = load_order_modeling_frame(con)

        # Chronological 80/20 split BEFORE computing historical priors from training period
        split_idx = int(len(df) * 0.80)
        split_ts = df.loc[split_idx, "order_purchase_ts"]
        train_prior_rate = float(df.loc[: split_idx - 1, "is_late_delivery"].mean())

        seller_cnt, seller_rate = _compute_causal_trailing_rate(df, "seller_id", prior_rate=train_prior_rate, smoothing=10.0)
        route_cnt, route_rate = _compute_causal_trailing_rate(df, "route_key", prior_rate=train_prior_rate, smoothing=20.0)

        df["seller_hist_orders"] = seller_cnt
        df["seller_trailing_delay_rate"] = seller_rate
        df["route_hist_orders"] = route_cnt
        df["route_trailing_delay_rate"] = route_rate

        feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        X_train, y_train = train_df[feature_cols], train_df["is_late_delivery"].astype(int).to_numpy()
        X_test, y_test = test_df[feature_cols], test_df["is_late_delivery"].astype(int).to_numpy()

        # Model 1: Logistic Regression
        logreg_pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
            ]
        )
        logreg_pipe.fit(X_train, y_train)
        logreg_prob = logreg_pipe.predict_proba(X_test)[:, 1]
        logreg_metrics = _evaluate_binary(y_test, logreg_prob)

        # Model 2: LightGBM (regularized against seasonal/strike regime shifts)
        lgbm_pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.03,
                        max_depth=4,
                        num_leaves=12,
                        reg_alpha=2.0,
                        reg_lambda=10.0,
                        subsample_for_bin=50000,
                        colsample_bytree=0.75,
                        subsample=0.8,
                        min_child_samples=150,
                        random_state=42,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        )
        lgbm_pipe.fit(X_train, y_train)
        lgbm_prob = lgbm_pipe.predict_proba(X_test)[:, 1]
        lgbm_metrics = _evaluate_binary(y_test, lgbm_prob)

        # Select champion by ROC-AUC (tie-breaker: PR-AUC)
        if (lgbm_metrics["roc_auc"], lgbm_metrics["pr_auc"]) >= (logreg_metrics["roc_auc"], logreg_metrics["pr_auc"]):
            best_name = "lightgbm"
            best_pipe = lgbm_pipe
            best_prob = lgbm_prob
        else:
            best_name = "logistic_regression"
            best_pipe = logreg_pipe
            best_prob = logreg_prob

        # Save champion pipeline
        model_path = MODELS_DIR / "late_delivery_model.joblib"
        joblib.dump(best_pipe, model_path)

        # Compute ROC curves (downsampled to 100 points for compact JSON)
        lgbm_fpr, lgbm_tpr, _ = roc_curve(y_test, lgbm_prob)
        lgbm_idx = np.linspace(0, len(lgbm_fpr) - 1, min(100, len(lgbm_fpr)), dtype=int)
        logreg_fpr, logreg_tpr, _ = roc_curve(y_test, logreg_prob)
        lr_idx = np.linspace(0, len(logreg_fpr) - 1, min(100, len(logreg_fpr)), dtype=int)

        shap_summary, shap_samples = _compute_shap_summary(best_name, best_pipe, X_test)

        # Build test prediction dataframe for optimizer & app
        test_pred_df = test_df[
            [
                "order_id",
                "order_purchase_ts",
                "seller_id",
                "seller_state",
                "customer_state",
                "customer_region",
                "category_en",
                "price",
                "freight_value",
                "haversine_distance_km",
                "promised_sla_days",
                "seller_trailing_delay_rate",
                "route_trailing_delay_rate",
                "is_late_delivery",
                "positive_delay_days",
                "review_score",
            ]
        ].copy().reset_index(drop=True)
        test_pred_df["pred_late_prob"] = np.round(best_prob, 5)
        test_pred_df["logreg_late_prob"] = np.round(logreg_prob, 5)
        test_pred_df["top_shap_drivers"] = ""
        test_pred_df.loc[shap_samples["sample_pos"].to_numpy(), "top_shap_drivers"] = shap_samples["top_shap_drivers"].to_numpy()

        # Latest seller & route priors for live scoring UI
        seller_priors = (
            df.groupby("seller_id")
            .agg(
                seller_state=("seller_state", "last"),
                total_delivered_orders=("order_id", "count"),
                historical_late_rate=("is_late_delivery", "mean"),
            )
            .reset_index()
        )
        seller_priors["smoothed_delay_rate"] = (
            (seller_priors["historical_late_rate"] * seller_priors["total_delivered_orders"] + 10.0 * train_prior_rate)
            / (seller_priors["total_delivered_orders"] + 10.0)
        ).round(4)

        app_data_sizes = export_app_data(con, test_pred_df, seller_priors)
    finally:
        con.close()

    metrics_report = {
        "split_strategy": "chronological_80_20",
        "split_cutoff_timestamp": str(split_ts),
        "train_orders": int(len(train_df)),
        "test_orders": int(len(test_df)),
        "train_late_rate": round(train_prior_rate, 4),
        "test_late_rate": round(float(np.mean(y_test)), 4),
        "features_numeric": NUMERIC_FEATURES,
        "features_categorical": CATEGORICAL_FEATURES,
        "champion_model": best_name,
        "models": {
            "logistic_regression": logreg_metrics,
            "lightgbm": lgbm_metrics,
        },
        "roc_curves": {
            "lightgbm_fpr": [round(float(x), 4) for x in lgbm_fpr[lgbm_idx]],
            "lightgbm_tpr": [round(float(x), 4) for x in lgbm_tpr[lgbm_idx]],
            "logreg_fpr": [round(float(x), 4) for x in logreg_fpr[lr_idx]],
            "logreg_tpr": [round(float(x), 4) for x in logreg_tpr[lr_idx]],
        },
        "app_data_sizes_mb": app_data_sizes,
    }

    with open(REPORTS_DIR / "model_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics_report, fh, indent=2)

    with open(REPORTS_DIR / "shap_summary.json", "w", encoding="utf-8") as fh:
        json.dump(shap_summary, fh, indent=2)

    return {"metrics": metrics_report, "shap": shap_summary}


def main() -> None:
    res = train_and_evaluate()
    m = res["metrics"]
    champ = m["champion_model"]
    cm = m["models"][champ]
    print(f"[ml] Champion: {champ} | ROC-AUC={cm['roc_auc']:.4f} | PR-AUC={cm['pr_auc']:.4f} | Brier={cm['brier_score']:.4f} | P@10%={cm['precision_at_top10_pct']:.4f}")
    print(f"[ml] App data total size: {m['app_data_sizes_mb']['total_app_data_mb']} MB")


if __name__ == "__main__":
    main()
