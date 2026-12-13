# Applied AI & Data Analytics Lab
Synthetic business dataset (2,000 records, seeded) analysed end-to-end:
- DuckDB SQL profiling by region + duplicate checks
- Statsmodels OLS regression (HC3 robust SE) + SciPy Welch t-test
- Scikit-learn churn classification tuned with Optuna (15 trials, CV AUC 0.801)
- IsolationForest anomaly detection (20 flagged incl. injected outliers)
- Composite health index by region
- Secure read-only SQL guard (single SELECT only, write/DDL blocked)
Tests: 7/7. Synthetic data — local lab, not production/client work.
