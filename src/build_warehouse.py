"""Phase 1: Build local DuckDB Star Schema Warehouse and reconcile KPI totals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

from src.config import (
    OLIST_TABLES,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SQL_DIR,
    WAREHOUSE_PATH,
    ensure_directories,
)


def load_raw_tables(con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DATA_DIR) -> dict[str, int]:
    """Load all 9 raw Olist CSV files into the DuckDB `raw` schema."""
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")
    row_counts: dict[str, int] = {}
    for table_name, fname in OLIST_TABLES.items():
        csv_path = raw_dir / fname
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing raw CSV: {csv_path}. Run src.ingest first.")
        posix_path = csv_path.resolve().as_posix()
        con.execute(
            f"""
            CREATE OR REPLACE TABLE raw.{table_name} AS
            SELECT * FROM read_csv_auto('{posix_path}', header=true, ignore_errors=false);
            """
        )
        cnt = con.execute(f"SELECT COUNT(*) FROM raw.{table_name}").fetchone()[0]
        row_counts[f"raw.{table_name}"] = int(cnt)
    return row_counts


def run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    """Execute a SQL script file against DuckDB."""
    sql_text = sql_path.read_text(encoding="utf-8")
    con.execute(sql_text)


def verify_and_reconcile(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Verify Star Schema table counts and reconcile financial totals against raw tables."""
    analytics_tables = [
        "analytics.dim_geolocation",
        "analytics.dim_customers",
        "analytics.dim_sellers",
        "analytics.dim_products",
        "analytics.dim_date",
        "analytics.fact_order_items",
        "analytics.vw_executive_kpis",
        "analytics.vw_o2c_bottlenecks",
        "analytics.vw_rfm_features",
    ]
    counts: dict[str, int] = {}
    for tbl in analytics_tables:
        counts[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

    # Financial reconciliation checks
    raw_items_gmv = float(
        con.execute("SELECT ROUND(SUM(price + freight_value), 2) FROM raw.olist_order_items_dataset").fetchone()[0]
    )
    fact_items_gmv = float(
        con.execute("SELECT ROUND(SUM(item_gross_value), 2) FROM analytics.fact_order_items").fetchone()[0]
    )
    raw_item_count = int(con.execute("SELECT COUNT(*) FROM raw.olist_order_items_dataset").fetchone()[0])
    fact_item_count = counts["analytics.fact_order_items"]

    raw_orders_with_items_payment = float(
        con.execute(
            """
            SELECT ROUND(SUM(p.payment_value), 2)
            FROM raw.olist_order_payments_dataset p
            WHERE p.order_id IN (SELECT DISTINCT order_id FROM raw.olist_order_items_dataset)
            """
        ).fetchone()[0]
    )
    fact_allocated_payment = float(
        con.execute("SELECT ROUND(SUM(allocated_payment_value), 2) FROM analytics.fact_order_items").fetchone()[0]
    )

    kpis_row = con.execute("SELECT * FROM analytics.vw_executive_kpis").fetchdf().to_dict(orient="records")[0]
    kpis = {k: (float(v) if hasattr(v, "item") else v) for k, v in kpis_row.items()}

    reconciliation = {
        "raw_order_items_count": raw_item_count,
        "fact_order_items_count": fact_item_count,
        "item_count_exact_match": raw_item_count == fact_item_count,
        "raw_items_gmv_brl": raw_items_gmv,
        "fact_items_gmv_brl": fact_items_gmv,
        "gmv_diff_brl": round(abs(raw_items_gmv - fact_items_gmv), 2),
        "raw_orders_with_items_payment_brl": raw_orders_with_items_payment,
        "fact_allocated_payment_brl": fact_allocated_payment,
        "payment_diff_brl": round(abs(raw_orders_with_items_payment - fact_allocated_payment), 2),
    }

    return {
        "analytics_counts": counts,
        "reconciliation": reconciliation,
        "executive_kpis": kpis,
    }


def build_warehouse(
    raw_dir: Path = RAW_DATA_DIR,
    warehouse_path: Path = WAREHOUSE_PATH,
    sql_dir: Path = SQL_DIR,
) -> dict[str, Any]:
    """Build DuckDB warehouse from raw CSVs and Star Schema SQL scripts."""
    ensure_directories()
    con = duckdb.connect(str(warehouse_path))
    try:
        raw_counts = load_raw_tables(con, raw_dir=raw_dir)
        run_sql_file(con, sql_dir / "01_star_schema.sql")
        run_sql_file(con, sql_dir / "02_analytical_views.sql")
        verification = verify_and_reconcile(con)
        summary = {"raw_counts": raw_counts, **verification}
    finally:
        con.close()

    out_path = REPORTS_DIR / "warehouse_summary.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    summary = build_warehouse()
    rec = summary["reconciliation"]
    kpis = summary["executive_kpis"]
    print(f"[warehouse] Built DuckDB at {WAREHOUSE_PATH}")
    print(f"[warehouse] fact_order_items rows: {rec['fact_order_items_count']:,} (exact match: {rec['item_count_exact_match']})")
    print(f"[warehouse] GMV reconciled: raw={rec['raw_items_gmv_brl']:,.2f} vs fact={rec['fact_items_gmv_brl']:,.2f}")
    print(f"[warehouse] Executive KPIs: {kpis}")


if __name__ == "__main__":
    main()
