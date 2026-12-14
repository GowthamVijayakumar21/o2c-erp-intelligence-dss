# Enterprise Order-to-Cash (O2C) ERP Intelligence & Delivery Optimization DSS

[![CI](https://github.com/GowthamVijayakumar21/o2c-erp-intelligence-dss/actions/workflows/ci.yml/badge.svg)](https://github.com/GowthamVijayakumar21/o2c-erp-intelligence-dss/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-1B365D?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-Star%20Schema-008080)
![Streamlit](https://img.shields.io/badge/Streamlit-Executive%20DSS-C0392B?logo=streamlit&logoColor=white)

> **M.Sc. Business Intelligence & Data Science (ISM — International School of Management)** Flagship Portfolio Project  
> End-to-end **Order-to-Cash (O2C) ERP Analytics, Statistical Inference, Leakage-Free ML Risk Scoring, and Prescriptive Cost Optimization** built on the 9-table **Olist Brazilian E-Commerce** relational dataset (**1,550,922 raw rows**).

---

## Executive Summary & Verified Business Impact

In multi-vendor e-commerce ERP environments, late fulfillment erodes customer lifetime value faster than pricing or assortment gaps. Integrating **9 relational ERP tables** into a reconciled **DuckDB Star Schema** (`112,650` order line items, `0.00 BRL` GMV reconciliation variance) uncovers:

| Pillar | Key Metric | Verified Result |
|---|---|---|
| **Enterprise Scale** | Gross Merchandise Value (Valid Orders) | **R\$ 15,740,216.93** (`98,199` orders / `94,983` unique customers) |
| **O2C SLA Baseline** | On-Time Delivery Rate / Avg Cycle | **91.89% OTD** (`8.11%` late) / **12.56 days** average cycle |
| **Statistical Proof** | Late Delivery Impact on Review Score | **-1.728 stars** drop (`4.29` vs `2.57`, Mann-Whitney `p < 1e-100`, `r = 0.554`) |
| **Churn Risk Odds** | Logistic Odds Ratio (1–2 Star Review) | **6.80x higher odds** (`53.99%` negative review rate late vs `9.19%` on-time) |
| **Leakage-Free ML** | Chronological 80/20 Out-of-Time Split | **ROC-AUC = 0.7159** (`PR-AUC = 0.1049`, `1.87x` top-decile lift) |
| **Cost Optimizer** | Scipy + Monte Carlo (1,000 trials) | **R\$ 5,554/yr annualized net savings** (`93.6%` P(ROI > 0)) |
| **SLA Calibration** | Optimal Checkout SLA Buffer | **+1.90 buffer days** cuts late rate from **8.11% → 6.02%** |

📄 **Full Consulting Brief:** [Executive Consulting Report PDF](reports/o2c_consulting_report.pdf)

---

## ISM M.Sc. Curriculum & Competency Mapping

| ISM M.Sc. BI & Data Science Module | Implemented Engineering & Analytical Artifacts |
|---|---|
| **Database Systems & Information Integration** | DuckDB local warehouse (`raw` → `analytics` Star Schema), deduplicated geolocation centroids, CTEs & window functions (`vw_executive_kpis`, `vw_o2c_bottlenecks`, `vw_rfm_features`), automated PK/FK & GMV reconciliation |
| **Quantitative Methods** | Structure-validating inference (Mann-Whitney U, Spearman $\rho$, HC3-robust OLS, Logistic odds ratios) + structure-detecting multivariate **Standardized PCA + K-Means** validated by Silhouette & Elbow inertia |
| **Machine Learning & Predictive Analytics** | Strictly causal pre-fulfillment feature engineering (zero post-order leakage via timestamp-guarded trailing delay rates), chronological 80/20 evaluation comparing **Logistic Regression** vs **LightGBM**, **SHAP** global & local attributions |
| **Decision Support Systems & Prescriptive Analytics** | `scipy.optimize.minimize_scalar` threshold & SLA buffer optimizer + 1,000-trial **Monte Carlo** uncertainty simulation + interactive 4-page **Streamlit + Plotly** Management Information System |
| **Software Engineering & BI Delivery** | Reproducible CLI pipeline (`run_pipeline.py`), `pytest` verification suite, GitHub Actions CI, cloud-compact `<8 MB` Parquet/JSON artifacts, automated PNG & PDF reporting |

---

## End-to-End O2C Architecture & Star Schema

```mermaid
flowchart LR
    A["9 Olist CSVs (1.55M rows)"] --> B["src/ingest.py\nPK/FK & Null Audit"]
    B --> C["DuckDB Warehouse\nraw -> analytics Star Schema"]
    C --> D["src/quantitative_analysis.py\nStats + PCA/K-Means"]
    C --> E["src/train_ml.py\nCausal Features + SHAP"]
    E --> F["src/optimizer.py\nScipy + Monte Carlo"]
    D --> G["data/app_data/ (<8 MB)\nParquet + JSON"]
    F --> G
    G --> H["app/streamlit_app.py\n4-Page Executive DSS"]
    G --> I["src/export_deliverables.py\n4 Charts + Consulting PDF"]
```

```mermaid
erDiagram
    fact_order_items }o--|| dim_customers : "customer_id"
    fact_order_items }o--|| dim_sellers : "seller_id"
    fact_order_items }o--|| dim_products : "product_id"
    fact_order_items }o--|| dim_date : "purchase_date_key"
    dim_sellers ||--o| dim_seller_clusters : "seller_id"
    dim_customers ||--o| dim_customer_rfm : "customer_unique_id"

    fact_order_items {
        string order_id PK
        int order_item_id PK
        double price
        double freight_value
        double allocated_payment_value
        double haversine_distance_km
        double total_o2c_cycle_days
        int is_late_delivery
        double review_score
    }
    dim_customers {
        string customer_id PK
        string customer_unique_id
        string customer_state
        string customer_region
    }
    dim_sellers {
        string seller_id PK
        string seller_state
        string seller_region
    }
    dim_products {
        string product_id PK
        string category_en
        double product_weight_g
        double product_volume_cm3
    }
    dim_date {
        int date_key PK
        date full_date
        string year_month
    }
```

---

## Visual Analytics Highlights

### 1. Executive MIS Overview — Revenue Scale & Regional SLA
![Executive GMV and OTD Trend](assets/charts/01_executive_gmv_otd_trend.png)

### 2. O2C Bottleneck Decomposition & Statistical Impact of SLA Breaches
![O2C Bottlenecks and Review Impact](assets/charts/02_o2c_bottlenecks_review_impact.png)

### 3. Multivariate Seller & Customer Segmentation (PCA + K-Means)
![PCA K-Means Segmentation](assets/charts/03_pca_kmeans_segmentation.png)

### 4. Leakage-Free ML Generalization, SHAP Drivers & Cost Optimization
![ML ROC SHAP and Optimization](assets/charts/04_ml_roc_shap_optimization.png)

> **Methodological Highlight (Concept Drift Robustness):** Evaluating strictly out-of-time (`2018-05-26` cutoff) after Brazil's Feb–Apr 2018 logistics strike demonstrates why **L2-regularized Logistic Regression** (`ROC-AUC = 0.7159`) outperformed tree splits (`ROC-AUC = 0.6096`) when checkout SLA buffers shifted upward post-strike.

---

## Quickstart: Local Reproduction & Testing

```bash
# 1. Clone and create virtual environment
git clone https://github.com/GowthamVijayakumar21/o2c-erp-intelligence-dss.git
cd o2c-erp-intelligence-dss
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 2. Reproduce full ETL, Star Schema, Statistical Tests, ML, Optimization & PDF/Charts
python run_pipeline.py

# 3. Verify all engineering, leakage & financial reconciliation tests
pytest -v

# 4. Launch the 4-Page Executive DSS Web App
streamlit run app/streamlit_app.py
```

---

## 1-Click Deployment on Streamlit Community Cloud

All runtime artifacts required by the web app (`data/app_data/*.parquet`, `models/late_delivery_model.joblib`, `reports/*.json`, `reports/cluster_summary.csv`) are tracked in Git at **under 10 MB total**, so the app deploys without needing the raw 120 MB+ CSVs or local DuckDB file:

1. Push this repository to GitHub (`main` branch).
2. Open [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select repository `GowthamVijayakumar21/o2c-erp-intelligence-dss`, branch `main`, and main file path **`app/streamlit_app.py`**.
4. Click **Deploy** — the 4-page DSS boots immediately using `requirements.txt`.

---

## Repository Structure

```text
├── app/
│   └── streamlit_app.py          # 4-page corporate MIS & live SHAP risk scorer
├── assets/charts/                # 4 publication-grade PNG charts
├── docs/
│   └── linkedin_post.md          # Portfolio showcase copy
├── models/
│   └── late_delivery_model.joblib
├── reports/
│   ├── o2c_consulting_report.pdf # 2-page executive consulting deliverable
│   ├── data_audit.json           # Automated PK/FK & null timestamp audit
│   ├── statistical_tests.json    # Mann-Whitney, Spearman, OLS & Logistic results
│   ├── model_metrics.json        # Chronological split metrics & ROC curves
│   ├── shap_summary.json         # Global SHAP feature attributions
│   ├── optimization_summary.json # Scipy threshold/SLA & Monte Carlo savings
│   └── cluster_summary.csv       # Seller & Customer RFM tier profiles
├── sql/
│   ├── 01_star_schema.sql        # DuckDB Star Schema DDL + Haversine & cycle KPIs
│   └── 02_analytical_views.sql   # CTE & window-function MIS views
├── src/
│   ├── config.py                 # Portable Path(__file__) project config
│   ├── ingest.py                 # Multi-source Olist downloader + integrity audit
│   ├── build_warehouse.py        # DuckDB loader & GMV reconciliation
│   ├── quantitative_analysis.py  # Statistical inference + PCA/K-Means
│   ├── train_ml.py               # Causal trailing features + chronological ML + SHAP
│   ├── optimizer.py              # Scipy cost/SLA optimization + Monte Carlo
│   └── export_deliverables.py    # Matplotlib charts + FPDF2 consulting report
├── tests/
│   └── test_o2c_dss.py           # Pytest suite (schema, KPI, leakage, optimizer)
├── run_pipeline.py               # Single-command end-to-end runner
└── requirements.txt              # Pinned Python dependencies
```
