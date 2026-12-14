-- Phase 1: Analytical SQL Views using CTEs and Window Functions

-- 1. Executive KPIs (Order-level deduplication for cycle/OTD + item-level financials)
CREATE OR REPLACE VIEW analytics.vw_executive_kpis AS
WITH order_level AS (
    SELECT
        order_id,
        ANY_VALUE(customer_unique_id) AS customer_unique_id,
        ANY_VALUE(order_status) AS order_status,
        ANY_VALUE(purchase_date_key) AS purchase_date_key,
        SUM(price) AS order_net_revenue,
        SUM(freight_value) AS order_freight,
        SUM(item_gross_value) AS order_gmv,
        MAX(order_payment_value) AS order_payment_value,
        AVG(review_score) AS order_review_score,
        MAX(total_o2c_cycle_days) AS total_o2c_cycle_days,
        MAX(is_on_time_delivery) AS is_on_time_delivery,
        MAX(is_late_delivery) AS is_late_delivery
    FROM analytics.fact_order_items
    GROUP BY order_id
),
valid_orders AS (
    SELECT *
    FROM order_level
    WHERE order_status NOT IN ('canceled', 'unavailable')
)
SELECT
    ROUND(SUM(order_gmv), 2) AS total_gmv_brl,
    ROUND(SUM(order_net_revenue), 2) AS net_product_revenue_brl,
    ROUND(SUM(order_freight), 2) AS total_freight_brl,
    ROUND(SUM(order_payment_value), 2) AS total_payment_value_brl,
    COUNT(DISTINCT order_id) AS total_orders,
    COUNT(DISTINCT customer_unique_id) AS total_unique_customers,
    ROUND(100.0 * AVG(CASE WHEN order_status = 'delivered' THEN is_on_time_delivery END), 2) AS on_time_delivery_pct,
    ROUND(100.0 * AVG(CASE WHEN order_status = 'delivered' THEN is_late_delivery END), 2) AS late_delivery_pct,
    ROUND(AVG(CASE WHEN order_status = 'delivered' AND total_o2c_cycle_days >= 0 THEN total_o2c_cycle_days END), 2) AS avg_o2c_cycle_days,
    ROUND(AVG(order_review_score), 3) AS avg_review_score
FROM valid_orders;

-- 2. O2C Bottlenecks by Customer State & English Category (CTEs + Window Functions)
CREATE OR REPLACE VIEW analytics.vw_o2c_bottlenecks AS
WITH delivered_items AS (
    SELECT
        f.order_id,
        f.order_item_id,
        f.customer_state,
        f.customer_region,
        COALESCE(p.category_en, 'uncategorized') AS category_en,
        f.item_gross_value,
        f.approval_hours,
        f.seller_handling_days,
        f.carrier_transit_days,
        f.total_o2c_cycle_days,
        f.delivery_delay_days,
        f.positive_delay_days,
        f.is_late_delivery,
        f.is_seller_late_dispatch,
        f.review_score,
        f.haversine_distance_km
    FROM analytics.fact_order_items f
    LEFT JOIN analytics.dim_products p
      ON f.product_id = p.product_id
    WHERE f.order_status = 'delivered'
      AND f.total_o2c_cycle_days IS NOT NULL
      AND f.total_o2c_cycle_days >= 0
),
grouped AS (
    SELECT
        customer_state,
        customer_region,
        category_en,
        COUNT(*) AS line_items,
        COUNT(DISTINCT order_id) AS order_count,
        ROUND(SUM(item_gross_value), 2) AS gmv_brl,
        ROUND(AVG(CASE WHEN approval_hours >= 0 THEN approval_hours END), 2) AS avg_approval_hours,
        ROUND(AVG(CASE WHEN seller_handling_days >= 0 THEN seller_handling_days END), 2) AS avg_seller_handling_days,
        ROUND(AVG(CASE WHEN carrier_transit_days >= 0 THEN carrier_transit_days END), 2) AS avg_carrier_transit_days,
        ROUND(AVG(total_o2c_cycle_days), 2) AS avg_total_o2c_days,
        ROUND(AVG(delivery_delay_days), 2) AS avg_sla_variance_days,
        ROUND(AVG(positive_delay_days), 2) AS avg_positive_delay_days,
        ROUND(100.0 * AVG(is_late_delivery), 2) AS late_delivery_pct,
        ROUND(100.0 * AVG(is_seller_late_dispatch), 2) AS seller_late_dispatch_pct,
        ROUND(AVG(review_score), 3) AS avg_review_score,
        ROUND(AVG(haversine_distance_km), 1) AS avg_distance_km
    FROM delivered_items
    GROUP BY customer_state, customer_region, category_en
)
SELECT
    *,
    DENSE_RANK() OVER (ORDER BY late_delivery_pct DESC, line_items DESC) AS state_category_delay_rank,
    ROUND(100.0 * gmv_brl / SUM(gmv_brl) OVER (), 4) AS share_of_total_gmv_pct
FROM grouped
WHERE line_items >= 10;

-- 3. Customer RFM Features (True customer_unique_id grain)
CREATE OR REPLACE VIEW analytics.vw_rfm_features AS
WITH order_level AS (
    SELECT
        order_id,
        ANY_VALUE(customer_unique_id) AS customer_unique_id,
        ANY_VALUE(customer_state) AS customer_state,
        ANY_VALUE(customer_region) AS customer_region,
        ANY_VALUE(order_purchase_ts) AS order_purchase_ts,
        SUM(item_gross_value) AS order_monetary_brl,
        AVG(review_score) AS order_review_score,
        MAX(is_late_delivery) AS had_late_delivery
    FROM analytics.fact_order_items
    WHERE order_status NOT IN ('canceled', 'unavailable')
    GROUP BY order_id
),
ref_date AS (
    SELECT MAX(order_purchase_ts) + INTERVAL 1 DAY AS snapshot_ts
    FROM order_level
),
customer_agg AS (
    SELECT
        o.customer_unique_id,
        ANY_VALUE(o.customer_state) AS customer_state,
        ANY_VALUE(o.customer_region) AS customer_region,
        CAST(DATE_DIFF('day', MAX(o.order_purchase_ts), r.snapshot_ts) AS INTEGER) AS recency_days,
        COUNT(DISTINCT o.order_id) AS frequency_orders,
        ROUND(SUM(o.order_monetary_brl), 2) AS monetary_brl,
        ROUND(AVG(o.order_monetary_brl), 2) AS avg_order_value_brl,
        ROUND(AVG(o.order_review_score), 3) AS avg_review_score,
        ROUND(100.0 * AVG(COALESCE(o.had_late_delivery, 0)), 2) AS late_order_pct,
        MIN(o.order_purchase_ts) AS first_purchase_ts,
        MAX(o.order_purchase_ts) AS last_purchase_ts
    FROM order_level o
    CROSS JOIN ref_date r
    GROUP BY o.customer_unique_id, r.snapshot_ts
)
SELECT
    *,
    NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
    NTILE(5) OVER (ORDER BY frequency_orders ASC, monetary_brl ASC) AS f_score,
    NTILE(5) OVER (ORDER BY monetary_brl ASC) AS m_score
FROM customer_agg;
