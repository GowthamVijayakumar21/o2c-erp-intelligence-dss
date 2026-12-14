"""Data ingestion and relational integrity audit for the Olist O2C ERP dataset."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import OLIST_TABLES, RAW_DATA_DIR, REPORTS_DIR, ensure_directories

# Verified public mirrors hosting the 9 Olist Brazilian E-Commerce CSV files.
MIRROR_BASES = [
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/",
    "https://raw.githubusercontent.com/andresionek91/olist-ecommerce-dataset/master/datasets/",
    "https://raw.githubusercontent.com/data-science-brasil/olist-dataset/main/",
]


def _try_kaggle_download(raw_dir: Path) -> bool:
    """Download the Olist dataset via Kaggle CLI/API if credentials are configured."""
    has_env = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
    if not (has_env or has_file):
        return False

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            "olistbr/brazilian-ecommerce",
            path=str(raw_dir),
            unzip=True,
            quiet=False,
        )
        return all((raw_dir / fname).exists() for fname in OLIST_TABLES.values())
    except Exception as exc:
        print(f"[ingest] Kaggle API download unavailable ({exc}); using public mirrors.")
        return False


def _download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    """Stream-download a single file from a URL to dest."""
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                return False
            tmp_path = dest.with_suffix(dest.suffix + ".part")
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
            if tmp_path.stat().st_size == 0:
                tmp_path.unlink(missing_ok=True)
                return False
            tmp_path.replace(dest)
            return True
    except Exception:
        return False


def download_olist_dataset(raw_dir: Path = RAW_DATA_DIR, force: bool = False) -> dict[str, str]:
    """Ensure all 9 Olist CSV files exist in raw_dir and return source provenance."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, str] = {}

    all_present = all((raw_dir / fname).exists() and (raw_dir / fname).stat().st_size > 0 for fname in OLIST_TABLES.values())
    if all_present and not force:
        for fname in OLIST_TABLES.values():
            provenance[fname] = "local_cache"
        print(f"[ingest] All 9 Olist CSVs already present in {raw_dir}.")
        return provenance

    if _try_kaggle_download(raw_dir):
        for fname in OLIST_TABLES.values():
            provenance[fname] = "kaggle:olistbr/brazilian-ecommerce"
        print("[ingest] Downloaded all 9 Olist CSVs via Kaggle API.")
        return provenance

    for fname in OLIST_TABLES.values():
        dest = raw_dir / fname
        if dest.exists() and dest.stat().st_size > 0 and not force:
            provenance[fname] = "local_cache"
            continue

        downloaded = False
        for base in MIRROR_BASES:
            url = f"{base}{fname}"
            print(f"[ingest] Downloading {fname} from {base} ...")
            if _download_file(url, dest):
                provenance[fname] = url
                downloaded = True
                break
            # Check zipped variant on mirror if plain csv is not hosted directly
            zip_url = f"{base}{fname}.zip"
            zip_dest = raw_dir / f"{fname}.zip"
            if _download_file(zip_url, zip_dest):
                with zipfile.ZipFile(zip_dest, "r") as zf:
                    zf.extractall(raw_dir)
                zip_dest.unlink(missing_ok=True)
                if dest.exists() and dest.stat().st_size > 0:
                    provenance[fname] = zip_url
                    downloaded = True
                    break

        if not downloaded:
            raise RuntimeError(f"Failed to download {fname} from all configured sources.")

    return provenance


def audit_raw_dataset(raw_dir: Path = RAW_DATA_DIR, provenance: dict[str, str] | None = None) -> dict[str, Any]:
    """Validate row counts, PK/FK integrity, duplicate IDs, null timestamps, and dtypes."""
    tables: dict[str, pd.DataFrame] = {}
    table_summaries: dict[str, Any] = {}

    for table_name, fname in OLIST_TABLES.items():
        path = raw_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing raw CSV: {path}")
        df = pd.read_csv(path)
        tables[table_name] = df
        table_summaries[table_name] = {
            "file": fname,
            "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "columns": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "null_counts": {col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0},
            "exact_duplicate_rows": int(df.duplicated().sum()),
        }

    orders = tables["olist_orders_dataset"]
    items = tables["olist_order_items_dataset"]
    payments = tables["olist_order_payments_dataset"]
    reviews = tables["olist_order_reviews_dataset"]
    customers = tables["olist_customers_dataset"]
    sellers = tables["olist_sellers_dataset"]
    products = tables["olist_products_dataset"]
    geo = tables["olist_geolocation_dataset"]
    cat_trans = tables["product_category_name_translation"]

    # Primary key uniqueness checks
    pk_checks = {
        "orders.order_id_duplicates": int(orders["order_id"].duplicated().sum()),
        "order_items.(order_id,order_item_id)_duplicates": int(items.duplicated(subset=["order_id", "order_item_id"]).sum()),
        "payments.(order_id,payment_sequential)_duplicates": int(payments.duplicated(subset=["order_id", "payment_sequential"]).sum()),
        "reviews.review_id_duplicates": int(reviews["review_id"].duplicated().sum()),
        "reviews.order_id_multiple_reviews": int(reviews["order_id"].duplicated().sum()),
        "customers.customer_id_duplicates": int(customers["customer_id"].duplicated().sum()),
        "customers.unique_customer_entities": int(customers["customer_unique_id"].nunique()),
        "sellers.seller_id_duplicates": int(sellers["seller_id"].duplicated().sum()),
        "products.product_id_duplicates": int(products["product_id"].duplicated().sum()),
        "geolocation.zip_prefix_duplicates": int(geo["geolocation_zip_code_prefix"].duplicated().sum()),
        "category_translation.duplicates": int(cat_trans["product_category_name"].duplicated().sum()),
    }

    # Foreign key orphan checks
    order_ids = set(orders["order_id"].dropna())
    customer_ids = set(customers["customer_id"].dropna())
    seller_ids = set(sellers["seller_id"].dropna())
    product_ids = set(products["product_id"].dropna())
    translated_cats = set(cat_trans["product_category_name"].dropna())

    fk_checks = {
        "orders_missing_customer_id": int((~orders["customer_id"].isin(customer_ids)).sum()),
        "order_items_missing_order_id": int((~items["order_id"].isin(order_ids)).sum()),
        "order_items_missing_product_id": int((~items["product_id"].isin(product_ids)).sum()),
        "order_items_missing_seller_id": int((~items["seller_id"].isin(seller_ids)).sum()),
        "payments_missing_order_id": int((~payments["order_id"].isin(order_ids)).sum()),
        "reviews_missing_order_id": int((~reviews["order_id"].isin(order_ids)).sum()),
        "products_untranslated_categories": int(
            products["product_category_name"].dropna().loc[lambda s: ~s.isin(translated_cats)].nunique()
        ),
    }

    # Timestamp & order status audit
    ts_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    null_timestamps_all = {col: int(orders[col].isna().sum()) for col in ts_cols}
    delivered_orders = orders[orders["order_status"] == "delivered"]
    null_timestamps_delivered = {col: int(delivered_orders[col].isna().sum()) for col in ts_cols}

    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance or {},
        "total_tables": len(table_summaries),
        "total_raw_rows": int(sum(t["row_count"] for t in table_summaries.values())),
        "order_status_distribution": {str(k): int(v) for k, v in orders["order_status"].value_counts().items()},
        "null_timestamps_all_orders": null_timestamps_all,
        "null_timestamps_delivered_orders": null_timestamps_delivered,
        "primary_key_checks": pk_checks,
        "foreign_key_orphan_checks": fk_checks,
        "tables": table_summaries,
    }
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and audit Olist O2C ERP dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download CSVs even if cached.")
    args = parser.parse_args()

    ensure_directories()
    provenance = download_olist_dataset(RAW_DATA_DIR, force=args.force)
    report = audit_raw_dataset(RAW_DATA_DIR, provenance=provenance)

    audit_path = REPORTS_DIR / "data_audit.json"
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"[ingest] Audited {report['total_tables']} tables ({report['total_raw_rows']:,} total rows).")
    print(f"[ingest] Audit saved to {audit_path}")


if __name__ == "__main__":
    main()
