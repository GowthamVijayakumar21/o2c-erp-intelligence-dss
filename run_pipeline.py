"""Master runner script reproducing Phases 1-5 end-to-end."""

from __future__ import annotations

import argparse

from src.build_warehouse import build_warehouse
from src.export_deliverables import export_all
from src.ingest import audit_raw_dataset, download_olist_dataset
from src.optimizer import run_optimization
from src.quantitative_analysis import run_quantitative_analysis
from src.train_ml import train_and_evaluate
from src.config import RAW_DATA_DIR, REPORTS_DIR, ensure_directories
import json


def run_all(force_download: bool = False) -> None:
    ensure_directories()

    print("=== Phase 0: Ingestion & Audit ===")
    provenance = download_olist_dataset(RAW_DATA_DIR, force=force_download)
    audit = audit_raw_dataset(RAW_DATA_DIR, provenance=provenance)
    with open(REPORTS_DIR / "data_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)
    print(f"Audited {audit['total_tables']} tables ({audit['total_raw_rows']:,} rows).")

    print("=== Phase 1: DuckDB Star Schema & Views ===")
    wh = build_warehouse()
    print(f"Fact rows: {wh['reconciliation']['fact_order_items_count']:,} | GMV diff: {wh['reconciliation']['gmv_diff_brl']}")

    print("=== Phase 2: Quantitative Inference & PCA/K-Means ===")
    quant = run_quantitative_analysis()
    print(f"Mann-Whitney p={quant['statistical_tests']['mann_whitney_u']['p_value']:.2e}")

    print("=== Phase 3A: Leakage-Free ML & SHAP ===")
    ml = train_and_evaluate()
    champ = ml["metrics"]["champion_model"]
    print(f"Champion: {champ} | ROC-AUC={ml['metrics']['models'][champ]['roc_auc']}")

    print("=== Phase 3B: Optimization & Monte Carlo ===")
    opt = run_optimization()
    print(f"Net Test Savings: R$ {opt['optimal_policy']['net_savings_brl']:,.2f}")

    print("=== Phase 5: Charts & Executive Consulting PDF ===")
    outs = export_all()
    print(f"Exported {len(outs)} visual/PDF deliverables.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete O2C ERP Intelligence DSS pipeline.")
    parser.add_argument("--force-download", action="store_true", help="Force re-download of raw Olist CSVs.")
    args = parser.parse_args()
    run_all(force_download=args.force_download)


if __name__ == "__main__":
    main()
