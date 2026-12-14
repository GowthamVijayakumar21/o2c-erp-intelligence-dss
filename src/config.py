"""Shared configuration and portable paths for the O2C ERP Intelligence DSS."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
APP_DATA_DIR = DATA_DIR / "app_data"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"

SQL_DIR = ROOT_DIR / "sql"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"
CHARTS_DIR = ASSETS_DIR / "charts"
DOCS_DIR = ROOT_DIR / "docs"

# Corporate BI palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#C0392B",
    "slate": "#5A6B7C",
    "amber": "#D97706",
    "bg": "#F4F6F9",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
}

OLIST_TABLES = {
    "olist_orders_dataset": "olist_orders_dataset.csv",
    "olist_order_items_dataset": "olist_order_items_dataset.csv",
    "olist_order_payments_dataset": "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset": "olist_order_reviews_dataset.csv",
    "olist_customers_dataset": "olist_customers_dataset.csv",
    "olist_sellers_dataset": "olist_sellers_dataset.csv",
    "olist_products_dataset": "olist_products_dataset.csv",
    "olist_geolocation_dataset": "olist_geolocation_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
}


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        APP_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        CHARTS_DIR,
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
