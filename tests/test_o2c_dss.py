"""Comprehensive pytest suite for O2C ERP Intelligence DSS."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import joblib
import pandas as pd
import pytest

ROOT_DIR_LOCAL = Path(__file__).resolve().parents[1]
if str(ROOT_DIR_LOCAL) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR_LOCAL))

from src.config import APP_DATA_DIR, MODELS_DIR, REPORTS_DIR, SQL_DIR, WAREHOUSE_PATH
from src.optimizer import evaluate_intervention_policy
from src.train_ml import CATEGORICAL_FEATURES, NUMERIC_FEATURES, _compute_causal_trailing_rate


def test_duckdb_star_schema_integrity() -> None:
    if not WAREHOUSE_PATH.exists():
        pytest.skip(f"Local DuckDB warehouse not present at {WAREHOUSE_PATH}; skipping full-dataset check.")
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'analytics'"
            ).fetchall()
        }
        expected = {
            "dim_geolocation",
            "dim_customers",
            "dim_sellers",
            "dim_products",
            "dim_date",
            "fact_order_items",
            "vw_executive_kpis",
            "vw_o2c_bottlenecks",
            "vw_rfm_features",
            "dim_seller_clusters",
            "dim_customer_rfm",
        }
        assert expected.issubset(tables), f"Missing analytics objects: {expected - tables}"

        dup_cnt = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT order_id, order_item_id
                FROM analytics.fact_order_items
                GROUP BY 1, 2
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        assert dup_cnt == 0, "Duplicate (order_id, order_item_id) found in fact_order_items"
    finally:
        con.close()


def test_sql_kpi_reconciliation() -> None:
    if not WAREHOUSE_PATH.exists():
        pytest.skip(f"Local DuckDB warehouse not present at {WAREHOUSE_PATH}; skipping full-dataset reconciliation.")
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        raw_cnt = con.execute("SELECT COUNT(*) FROM raw.olist_order_items_dataset").fetchone()[0]
        fact_cnt = con.execute("SELECT COUNT(*) FROM analytics.fact_order_items").fetchone()[0]
        assert raw_cnt == fact_cnt

        raw_gmv = con.execute("SELECT SUM(price + freight_value) FROM raw.olist_order_items_dataset").fetchone()[0]
        fact_gmv = con.execute("SELECT SUM(item_gross_value) FROM analytics.fact_order_items").fetchone()[0]
        assert abs(raw_gmv - fact_gmv) < 0.01

        kpi = con.execute("SELECT * FROM analytics.vw_executive_kpis").fetchdf().iloc[0]
        assert kpi["total_gmv_brl"] > 0
        assert kpi["total_orders"] > 90000
        assert 0.0 <= kpi["on_time_delivery_pct"] <= 100.0
        assert 1.0 <= kpi["avg_review_score"] <= 5.0
    finally:
        con.close()


def test_sql_star_schema_synthetic_in_memory() -> None:
    """Verify Star Schema & analytical SQL scripts compile and reconcile on synthetic ERP rows."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE SCHEMA raw;")
        con.execute(
            """
            CREATE TABLE raw.olist_orders_dataset AS
            SELECT
                'ord1' AS order_id, 'cust1' AS customer_id, 'delivered' AS order_status,
                TIMESTAMP '2018-06-01 10:00:00' AS order_purchase_timestamp,
                TIMESTAMP '2018-06-01 12:00:00' AS order_approved_at,
                TIMESTAMP '2018-06-02 15:00:00' AS order_delivered_carrier_date,
                TIMESTAMP '2018-06-07 14:00:00' AS order_delivered_customer_date,
                TIMESTAMP '2018-06-10 00:00:00' AS order_estimated_delivery_date;

            CREATE TABLE raw.olist_order_items_dataset AS
            SELECT
                'ord1' AS order_id, 1 AS order_item_id, 'prod1' AS product_id, 'sell1' AS seller_id,
                TIMESTAMP '2018-06-04 12:00:00' AS shipping_limit_date,
                100.0 AS price, 20.0 AS freight_value;

            CREATE TABLE raw.olist_order_payments_dataset AS
            SELECT 'ord1' AS order_id, 1 AS payment_sequential, 'credit_card' AS payment_type, 2 AS payment_installments, 120.0 AS payment_value;

            CREATE TABLE raw.olist_order_reviews_dataset AS
            SELECT 'rev1' AS review_id, 'ord1' AS order_id, 5 AS review_score, '' AS review_comment_title, '' AS review_comment_message,
                   TIMESTAMP '2018-06-08 09:00:00' AS review_creation_date, TIMESTAMP '2018-06-08 12:00:00' AS review_answer_timestamp;

            CREATE TABLE raw.olist_customers_dataset AS
            SELECT 'cust1' AS customer_id, 'uniq1' AS customer_unique_id, '20010' AS customer_zip_code_prefix, 'rio de janeiro' AS customer_city, 'RJ' AS customer_state;

            CREATE TABLE raw.olist_sellers_dataset AS
            SELECT 'sell1' AS seller_id, '01001' AS seller_zip_code_prefix, 'sao paulo' AS seller_city, 'SP' AS seller_state;

            CREATE TABLE raw.olist_products_dataset AS
            SELECT 'prod1' AS product_id, 'cama_mesa_banho' AS product_category_name, 40 AS product_name_lenght,
                   200 AS product_description_lenght, 2 AS product_photos_qty, 800.0 AS product_weight_g,
                   20.0 AS product_length_cm, 10.0 AS product_height_cm, 15.0 AS product_width_cm;

            CREATE TABLE raw.olist_geolocation_dataset AS
            SELECT '20010' AS geolocation_zip_code_prefix, -22.9068 AS geolocation_lat, -43.1729 AS geolocation_lng, 'rio de janeiro' AS geolocation_city, 'RJ' AS geolocation_state
            UNION ALL
            SELECT '01001' AS geolocation_zip_code_prefix, -23.5505 AS geolocation_lat, -46.6333 AS geolocation_lng, 'sao paulo' AS geolocation_city, 'SP' AS geolocation_state;

            CREATE TABLE raw.product_category_name_translation AS
            SELECT 'cama_mesa_banho' AS product_category_name, 'bed_bath_table' AS product_category_name_english;
            """
        )
        con.execute((SQL_DIR / "01_star_schema.sql").read_text(encoding="utf-8"))
        con.execute((SQL_DIR / "02_analytical_views.sql").read_text(encoding="utf-8"))

        kpi = con.execute("SELECT * FROM analytics.vw_executive_kpis").fetchdf().iloc[0]
        assert kpi["total_gmv_brl"] == pytest.approx(120.0, abs=0.01)
        assert kpi["on_time_delivery_pct"] == pytest.approx(100.0, abs=0.01)
        fact = con.execute("SELECT haversine_distance_km FROM analytics.fact_order_items").fetchone()[0]
        assert 340.0 < fact < 380.0
    finally:
        con.close()


def test_statistical_tests_and_segmentation_outputs() -> None:
    stat_path = REPORTS_DIR / "statistical_tests.json"
    assert stat_path.exists()
    with open(stat_path, encoding="utf-8") as fh:
        st = json.load(fh)

    assert st["mann_whitney_u"]["p_value"] < 0.01
    assert st["group_descriptive_stats"]["mean_review_drop"] > 0.5
    assert st["spearman_correlation"]["positive_delay_vs_review_rho"] < 0

    cluster_csv = REPORTS_DIR / "cluster_summary.csv"
    assert cluster_csv.exists()
    cs = pd.read_csv(cluster_csv)
    assert set(cs["entity_type"].unique()) == {"Seller", "Customer_RFM"}
    assert (cs["entity_count"] > 0).all()


def test_no_post_fulfillment_leakage_in_ml_features() -> None:
    forbidden = {
        "order_delivered_customer_ts",
        "order_delivered_carrier_ts",
        "order_delivered_customer_date",
        "order_delivered_carrier_date",
        "delivery_delay_days",
        "positive_delay_days",
        "total_o2c_cycle_days",
        "carrier_transit_days",
        "seller_handling_days",
        "review_score",
        "is_late_delivery",
        "is_on_time_delivery",
        "is_negative_review",
    }
    used = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert used.isdisjoint(forbidden), f"Leakage features detected: {used & forbidden}"


def test_causal_trailing_delay_rate_prevents_future_leakage() -> None:
    df = pd.DataFrame(
        {
            "seller_id": ["S1", "S1", "S1"],
            "order_purchase_ts": pd.to_datetime(["2018-01-01", "2018-01-05", "2018-01-20"]),
            "order_delivered_customer_ts": pd.to_datetime(["2018-01-15", "2018-01-10", "2018-01-25"]),
            "is_late_delivery": [1, 0, 0],
        }
    )
    cnts, rates = _compute_causal_trailing_rate(df, "seller_id", prior_rate=0.10, smoothing=10.0)
    assert cnts[0] == 0.0
    assert cnts[1] == 0.0
    assert rates[1] == pytest.approx(0.10, abs=1e-6)
    assert cnts[2] == 2.0
    assert rates[2] == pytest.approx((1.0 + 10.0 * 0.10) / (2.0 + 10.0), abs=1e-6)


def test_ml_model_inference_and_chronological_split() -> None:
    model_path = MODELS_DIR / "late_delivery_model.joblib"
    metrics_path = REPORTS_DIR / "model_metrics.json"
    preds_path = APP_DATA_DIR / "ml_test_predictions.parquet"
    assert model_path.exists() and metrics_path.exists() and preds_path.exists()

    with open(metrics_path, encoding="utf-8") as fh:
        mm = json.load(fh)
    assert mm["split_strategy"] == "chronological_80_20"
    champ = mm["champion_model"]
    assert mm["models"][champ]["roc_auc"] > 0.65

    preds_df = pd.read_parquet(preds_path)
    cutoff = pd.to_datetime(mm["split_cutoff_timestamp"])
    assert pd.to_datetime(preds_df["order_purchase_ts"]).min() >= cutoff

    pipe = joblib.load(model_path)
    sample_row = pd.DataFrame(
        [
            {
                "price": 120.0,
                "freight_value": 25.0,
                "freight_to_price_ratio": 25.0 / 120.0,
                "order_item_count": 1,
                "product_weight_g": 800.0,
                "product_volume_cm3": 3200.0,
                "product_photos_qty": 2,
                "haversine_distance_km": 450.0,
                "is_same_state": 0,
                "promised_sla_days": 14.0,
                "payment_installments": 2,
                "purchase_month": 11,
                "purchase_dayofweek": 3,
                "purchase_hour": 15,
                "is_weekend": 0,
                "seller_hist_orders": 20.0,
                "seller_trailing_delay_rate": 0.12,
                "route_hist_orders": 100.0,
                "route_trailing_delay_rate": 0.08,
                "category_en": "bed_bath_table",
                "seller_state": "SP",
                "customer_state": "RJ",
                "customer_region": "Southeast",
                "primary_payment_type": "credit_card",
            }
        ]
    )[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    probs = pipe.predict_proba(sample_row)
    assert probs.shape == (1, 2)
    assert 0.0 <= float(probs[0, 1]) <= 1.0


def test_optimizer_cost_bounds_and_cloud_artifact_sizes() -> None:
    opt_path = REPORTS_DIR / "optimization_summary.json"
    assert opt_path.exists()
    with open(opt_path, encoding="utf-8") as fh:
        opt = json.load(fh)

    pol = opt["optimal_policy"]
    assert pol["optimized_cost_brl"] <= pol["baseline_cost_brl"]
    assert pol["net_savings_brl"] >= 0.0

    preds_df = pd.read_parquet(APP_DATA_DIR / "ml_test_predictions.parquet")
    no_action = evaluate_intervention_policy(
        preds_df["pred_late_prob"].to_numpy(),
        preds_df["is_late_delivery"].to_numpy(),
        threshold=1.1,
    )
    assert no_action["intervened_orders"] == 0
    assert no_action["net_savings_brl"] == 0.0
    assert no_action["optimized_cost_brl"] == no_action["baseline_cost_brl"]

    total_bytes = sum(p.stat().st_size for p in APP_DATA_DIR.iterdir() if p.is_file())
    assert total_bytes < 25 * 1024 * 1024, f"app_data exceeds 25 MB: {total_bytes / 1e6:.2f} MB"


def test_streamlit_app_all_pages_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR_LOCAL / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception, f"Page 1 exception: {at.exception}"
    at.multiselect[0].set_value([]).run()
    assert not at.exception
    assert len(at.warning) == 0

    for label in [
        "2. O2C Process & Statistical Proof",
        "3. Seller & Customer Segmentation",
        "4. ML Risk & Cost Optimizer",
    ]:
        at.sidebar.radio[0].set_value(label).run()
        assert not at.exception, f"{label} exception: {at.exception}"
