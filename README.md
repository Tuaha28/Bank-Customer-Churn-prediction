# 🏦 Bank Customer Attrition Prediction & Risk Portal

An end-to-end, production-grade machine learning system designed to predict customer churn in the banking sector and serve real-time predictions via an interactive web interface.

## 🚀 Performance Milestones
Through iterative optimization, the classification pipeline was elevated from an unviable baseline to a highly calibrated production champion:
* **Baseline Logistic Regression (Imbalanced):** F1-Score: `0.3547` (Blind to 75% of churners)
* **Advanced Feature Engineering + ADASYN:** F1-Score: `0.5852` (Introduced domain interactions)
* **Optuna Bayesian Hyper-Tuned CatBoost (Champion):** F1-Score: **`0.6165`**

## 🛠️ Engineering Highlights
* **Leakage-Free Cross-Validation:** Implemented a rigorous 5-Fold Stratified Cross-Validation pipeline. Scaling (PowerTransformer) and Resampling (ADASYN) were executed *strictly inside individual training loops* to eliminate data leakage.
* **Domain Feature Extraction:** Engineered 6 multi-dimensional behavior indicators including `PointsPerProduct`, `BalanceSalaryRatio`, and `TenurePerAge` which climbed directly into the top 5 global model priorities.
* **Explainable AI (XAI):** Integrated **SHAP (Shapley Additive exPlanations)** to unpack the algorithmic "black box," shifting outputs from basic binary flags to explicit feature attribution frameworks.
* **Production Deployment:** Bundled the final champion pipeline artifacts into an interactive **Streamlit** web application utilizing the mathematically optimal `0.4654` prediction decision boundary.

## 📦 Repository Structure
* `churn-dataset.ipynb` — Comprehensive exploratory data analysis, pipeline testing, and model development history.
* `app.py` — Standalone production script for the interactive Streamlit dashboard application.
* `*.pkl` — Serialized modeling and feature transformation pipeline objects.

## ⚙️ Local App Execution
To run the web portal locally on your environment, execute the following commands:
```bash
pip install streamlit catboost scikit-learn imbalanced-learn pandas numpy shap
streamlit run app.py
