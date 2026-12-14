-- Phase 1: Star Schema DDL for O2C ERP Intelligence Warehouse (DuckDB)
CREATE SCHEMA IF NOT EXISTS analytics;

-- Deduplicated geolocation lookup at zip code prefix grain
CREATE OR REPLACE TABLE analytics.dim_geolocation AS
SELECT
    CAST(geolocation_zip_code_prefix AS VARCHAR) AS zip_code_prefix,
    MEDIAN(geolocation_lat) AS lat,
    MEDIAN(geolocation_lng) AS lng,
    ANY_VALUE(geolocation_city) AS city,
    ANY_VALUE(geolocation_state) AS state
FROM raw.olist_geolocation_dataset
WHERE geolocation_lat BETWEEN -35.0 AND 6.0
  AND geolocation_lng BETWEEN -75.0 AND -32.0
GROUP BY 1;

-- Customer Dimension (order-level customer_id + true entity customer_unique_id)
CREATE OR REPLACE TABLE analytics.dim_customers AS
SELECT
    c.customer_id,
    c.customer_unique_id,
    CAST(c.customer_zip_code_prefix AS VARCHAR) AS customer_zip_code_prefix,
    UPPER(TRIM(c.customer_city)) AS customer_city,
    UPPER(TRIM(c.customer_state)) AS customer_state,
    CASE
        WHEN c.customer_state IN ('SP', 'RJ', 'MG', 'ES') THEN 'Southeast'
        WHEN c.customer_state IN ('PR', 'SC', 'RS') THEN 'South'
        WHEN c.customer_state IN ('BA', 'PE', 'CE', 'RN', 'PB', 'AL', 'SE', 'PI', 'MA') THEN 'Northeast'
        WHEN c.customer_state IN ('DF', 'GO', 'MT', 'MS') THEN 'Center-West'
        ELSE 'North'
    END AS customer_region,
    g.lat AS customer_lat,
    g.lng AS customer_lng
FROM raw.olist_customers_dataset c
LEFT JOIN analytics.dim_geolocation g
  ON CAST(c.customer_zip_code_prefix AS VARCHAR) = g.zip_code_prefix;

-- Seller Dimension
CREATE OR REPLACE TABLE analytics.dim_sellers AS
SELECT
    s.seller_id,
    CAST(s.seller_zip_code_prefix AS VARCHAR) AS seller_zip_code_prefix,
    UPPER(TRIM(s.seller_city)) AS seller_city,
    UPPER(TRIM(s.seller_state)) AS seller_state,
    CASE
        WHEN s.seller_state IN ('SP', 'RJ', 'MG', 'ES') THEN 'Southeast'
        WHEN s.seller_state IN ('PR', 'SC', 'RS') THEN 'South'
        WHEN s.seller_state IN ('BA', 'PE', 'CE', 'RN', 'PB', 'AL', 'SE', 'PI', 'MA') THEN 'Northeast'
        WHEN s.seller_state IN ('DF', 'GO', 'MT', 'MS') THEN 'Center-West'
        ELSE 'North'
    END AS seller_region,
    g.lat AS seller_lat,
    g.lng AS seller_lng
FROM raw.olist_sellers_dataset s
LEFT JOIN analytics.dim_geolocation g
  ON CAST(s.seller_zip_code_prefix AS VARCHAR) = g.zip_code_prefix;

-- Product Dimension enriched with English category names
CREATE OR REPLACE TABLE analytics.dim_products AS
SELECT
    p.product_id,
    COALESCE(p.product_category_name, 'uncategorized') AS category_pt,
    COALESCE(
        t.product_category_name_english,
        REPLACE(COALESCE(p.product_category_name, 'uncategorized'), '_', ' ')
    ) AS category_en,
    CAST(p.product_name_lenght AS INTEGER) AS product_name_length,
    CAST(p.product_description_lenght AS INTEGER) AS product_description_length,
    CAST(p.product_photos_qty AS INTEGER) AS product_photos_qty,
    COALESCE(CAST(p.product_weight_g AS DOUBLE), 0.0) AS product_weight_g,
    COALESCE(CAST(p.product_length_cm AS DOUBLE), 0.0) AS product_length_cm,
    COALESCE(CAST(p.product_height_cm AS DOUBLE), 0.0) AS product_height_cm,
    COALESCE(CAST(p.product_width_cm AS DOUBLE), 0.0) AS product_width_cm,
    COALESCE(CAST(p.product_length_cm AS DOUBLE), 0.0)
      * COALESCE(CAST(p.product_height_cm AS DOUBLE), 0.0)
      * COALESCE(CAST(p.product_width_cm AS DOUBLE), 0.0) AS product_volume_cm3
FROM raw.olist_products_dataset p
LEFT JOIN raw.product_category_name_translation t
  ON p.product_category_name = t.product_category_name;

-- Date Dimension spanning full order calendar
CREATE OR REPLACE TABLE analytics.dim_date AS
WITH bounds AS (
    SELECT
        DATE_TRUNC('day', MIN(CAST(order_purchase_timestamp AS TIMESTAMP))) AS min_dt,
        DATE_TRUNC('day', MAX(CAST(order_estimated_delivery_date AS TIMESTAMP))) AS max_dt
    FROM raw.olist_orders_dataset
),
spine AS (
    SELECT UNNEST(GENERATE_SERIES(min_dt, max_dt, INTERVAL 1 DAY)) AS full_date
    FROM bounds
)
SELECT
    CAST(STRFTIME(full_date, '%Y%m%d') AS INTEGER) AS date_key,
    CAST(full_date AS DATE) AS full_date,
    EXTRACT(YEAR FROM full_date) AS year,
    EXTRACT(QUARTER FROM full_date) AS quarter,
    EXTRACT(MONTH FROM full_date) AS month,
    STRFTIME(full_date, '%Y-%m') AS year_month,
    STRFTIME(full_date, '%b %Y') AS month_label,
    EXTRACT(ISODOW FROM full_date) AS day_of_week,
    STRFTIME(full_date, '%A') AS day_name,
    CASE WHEN EXTRACT(ISODOW FROM full_date) IN (6, 7) THEN 1 ELSE 0 END AS is_weekend
FROM spine;

-- Fact Table: Order Line Items (Grain: order_id + order_item_id)
CREATE OR REPLACE TABLE analytics.fact_order_items AS
WITH order_payments AS (
    SELECT
        order_id,
        SUM(CAST(payment_value AS DOUBLE)) AS order_payment_value,
        MAX(CAST(payment_installments AS INTEGER)) AS max_installments,
        COUNT(*) AS payment_records,
        LIST(payment_type ORDER BY payment_sequential)[1] AS primary_payment_type
    FROM raw.olist_order_payments_dataset
    GROUP BY order_id
),
order_reviews AS (
    SELECT
        order_id,
        AVG(CAST(review_score AS DOUBLE)) AS review_score,
        COUNT(*) AS review_count,
        MIN(CAST(review_creation_date AS TIMESTAMP)) AS first_review_date
    FROM raw.olist_order_reviews_dataset
    GROUP BY order_id
),
item_totals AS (
    SELECT
        order_id,
        COUNT(*) AS order_item_count,
        SUM(CAST(price AS DOUBLE) + CAST(freight_value AS DOUBLE)) AS order_gross_merchandise_value
    FROM raw.olist_order_items_dataset
    GROUP BY order_id
),
base AS (
    SELECT
        oi.order_id,
        CAST(oi.order_item_id AS INTEGER) AS order_item_id,
        o.customer_id,
        c.customer_unique_id,
        oi.product_id,
        oi.seller_id,
        CAST(STRFTIME(CAST(o.order_purchase_timestamp AS TIMESTAMP), '%Y%m%d') AS INTEGER) AS purchase_date_key,
        o.order_status,
        CAST(o.order_purchase_timestamp AS TIMESTAMP) AS order_purchase_ts,
        CAST(o.order_approved_at AS TIMESTAMP) AS order_approved_ts,
        CAST(oi.shipping_limit_date AS TIMESTAMP) AS shipping_limit_ts,
        CAST(o.order_delivered_carrier_date AS TIMESTAMP) AS order_delivered_carrier_ts,
        CAST(o.order_delivered_customer_date AS TIMESTAMP) AS order_delivered_customer_ts,
        CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_delivery_ts,
        CAST(oi.price AS DOUBLE) AS price,
        CAST(oi.freight_value AS DOUBLE) AS freight_value,
        CAST(oi.price AS DOUBLE) + CAST(oi.freight_value AS DOUBLE) AS item_gross_value,
        it.order_item_count,
        COALESCE(op.order_payment_value, it.order_gross_merchandise_value) AS order_payment_value,
        CASE
            WHEN it.order_gross_merchandise_value > 0
                THEN (CAST(oi.price AS DOUBLE) + CAST(oi.freight_value AS DOUBLE))
                     / it.order_gross_merchandise_value
                     * COALESCE(op.order_payment_value, it.order_gross_merchandise_value)
            ELSE COALESCE(op.order_payment_value, 0.0) / NULLIF(it.order_item_count, 0)
        END AS allocated_payment_value,
        COALESCE(op.max_installments, 1) AS payment_installments,
        COALESCE(op.primary_payment_type, 'unknown') AS primary_payment_type,
        rev.review_score,
        CASE WHEN rev.review_score <= 2.0 THEN 1 ELSE 0 END AS is_negative_review,
        c.customer_state,
        c.customer_region,
        s.seller_state,
        s.seller_region,
        CASE WHEN c.customer_state = s.seller_state THEN 1 ELSE 0 END AS is_same_state,
        -- Haversine distance in kilometers between seller and customer zip centroids
        CASE
            WHEN c.customer_lat IS NOT NULL AND s.seller_lat IS NOT NULL THEN
                2.0 * 6371.0 * ASIN(SQRT(
                    POWER(SIN(RADIANS(c.customer_lat - s.seller_lat) / 2.0), 2)
                    + COS(RADIANS(s.seller_lat)) * COS(RADIANS(c.customer_lat))
                    * POWER(SIN(RADIANS(c.customer_lng - s.seller_lng) / 2.0), 2)
                ))
            ELSE NULL
        END AS haversine_distance_km
    FROM raw.olist_order_items_dataset oi
    INNER JOIN raw.olist_orders_dataset o
      ON oi.order_id = o.order_id
    LEFT JOIN analytics.dim_customers c
      ON o.customer_id = c.customer_id
    LEFT JOIN analytics.dim_sellers s
      ON oi.seller_id = s.seller_id
    LEFT JOIN item_totals it
      ON oi.order_id = it.order_id
    LEFT JOIN order_payments op
      ON oi.order_id = op.order_id
    LEFT JOIN order_reviews rev
      ON oi.order_id = rev.order_id
)
SELECT
    *,
    -- O2C Cycle Durations (Hours & Days)
    DATE_DIFF('minute', order_purchase_ts, order_approved_ts) / 60.0 AS approval_hours,
    DATE_DIFF('minute', order_approved_ts, order_delivered_carrier_ts) / 24.0 / 60.0 AS seller_handling_days,
    DATE_DIFF('minute', order_delivered_carrier_ts, order_delivered_customer_ts) / 24.0 / 60.0 AS carrier_transit_days,
    DATE_DIFF('minute', order_purchase_ts, order_delivered_customer_ts) / 24.0 / 60.0 AS total_o2c_cycle_days,
    DATE_DIFF('minute', order_purchase_ts, order_estimated_delivery_ts) / 24.0 / 60.0 AS promised_sla_days,
    DATE_DIFF('minute', order_estimated_delivery_ts, order_delivered_customer_ts) / 24.0 / 60.0 AS delivery_delay_days,
    GREATEST(
        0.0,
        COALESCE(DATE_DIFF('minute', order_estimated_delivery_ts, order_delivered_customer_ts) / 24.0 / 60.0, 0.0)
    ) AS positive_delay_days,
    CASE
        WHEN order_status = 'delivered' AND order_delivered_customer_ts IS NOT NULL AND order_estimated_delivery_ts IS NOT NULL
            THEN CASE WHEN order_delivered_customer_ts > order_estimated_delivery_ts THEN 1 ELSE 0 END
        ELSE NULL
    END AS is_late_delivery,
    CASE
        WHEN order_status = 'delivered' AND order_delivered_customer_ts IS NOT NULL AND order_estimated_delivery_ts IS NOT NULL
            THEN CASE WHEN order_delivered_customer_ts <= order_estimated_delivery_ts THEN 1 ELSE 0 END
        ELSE NULL
    END AS is_on_time_delivery,
    CASE
        WHEN order_delivered_carrier_ts IS NOT NULL AND shipping_limit_ts IS NOT NULL
            THEN CASE WHEN order_delivered_carrier_ts > shipping_limit_ts THEN 1 ELSE 0 END
        ELSE NULL
    END AS is_seller_late_dispatch
FROM base;
