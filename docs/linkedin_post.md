# LinkedIn Showcase Post (Ready to Paste)

---

🚀 **Turning 1.55M E-Commerce ERP Records into Actionable Delivery & Cost Intelligence**

As part of my **M.Sc. Business Intelligence & Data Science** portfolio at **ISM (International School of Management)**, I engineered an end-to-end **Order-to-Cash (O2C) ERP Analytics & Delivery Optimization Decision Support System (DSS)** on the 9-table Olist Brazilian E-Commerce relational dataset.

Instead of stopping at descriptive dashboards, I built a fully reproducible, test-verified BI + Data Science pipeline connecting SQL data warehousing, formal econometrics, leakage-free machine learning, and prescriptive operations research:

🔹 **1. Data Engineering & Star Schema (DuckDB + SQL)**
• Integrated 9 relational ERP tables (**1,550,922 raw rows**) into an `analytics` Star Schema (**112,650** order line items, **R$ 15.74M** valid GMV across **98,199** orders) with **0.00 BRL** reconciliation discrepancy.
• Engineered Haversine origin-to-destination distance, O2C cycle stage latencies (Approval → Seller Handling → Carrier Transit), and CTE/window-function MIS views.

🔹 **2. Quantitative Proof & Multivariate Segmentation**
• Proved that SLA delivery breaches cause a **-1.73 star drop** in customer reviews (**4.29 vs. 2.57 stars**, Mann-Whitney `p < 1e-100`, Spearman `ρ = -0.300`) and multiply 1–2 star review odds by **6.80x**.
• Segmented **2,970 active sellers** and **94,983 unique customers** via **Standardized PCA + K-Means**—identifying a small **Delay-Prone seller tier (n=82)** with an **88.0% late rate** and **2.41★** average review score.

🔹 **3. Leakage-Free ML & Prescriptive Cost Optimization**
• Engineered strictly causal pre-fulfillment features (timestamp-guarded seller & route trailing delay rates) and evaluated on a **chronological 80/20 split** (**ROC-AUC = 0.7159**, **1.87x** top-decile lift) with **SHAP** explainability.
• Coupled predicted probabilities with a `scipy.optimize` + **1,000-trial Monte Carlo** simulator, identifying an optimal intervention threshold (`P ≥ 0.41`) delivering **R$ 5,554/yr annualized net savings** (**93.6% probability of positive ROI**) and a **+1.90-day SLA buffer** that cuts late deliveries from **8.11% → 6.02%**.

🔹 **4. Cloud-Ready 4-Page Executive DSS (Streamlit + Plotly)**
• Packaged into `< 8 MB` Parquet/JSON artifacts for instant deployment on Streamlit Community Cloud, backed by `pytest` unit/integration tests and GitHub Actions CI.

🔗 **Explore the code, SQL warehouse, consulting PDF & live dashboard:**  
https://github.com/GowthamVijayakumar21/o2c-erp-intelligence-dss

I am actively seeking **Werkstudent** opportunities in **Business Intelligence, Data Analytics, and Data Science** in Germany—always happy to connect and exchange ideas!

#BusinessIntelligence #DataScience #DataAnalytics #OrderToCash #SupplyChainAnalytics #DuckDB #Python #MachineLearning #Streamlit #Werkstudent #Germany #ISM
