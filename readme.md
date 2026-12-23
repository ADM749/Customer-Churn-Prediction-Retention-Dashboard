# Customer Churn Prediction & Retention Dashboard (ChurnGuard Analytics)

> Predict which telecom customers are likely to churn, explain **why** using SHAP, and deliver targeted retention actions via an interactive Streamlit dashboard.






## Live Demo

**[Open the live dashboard](https://customer-churn-prediction-retention-dashboard.streamlit.app)**

![ChurnGuard dashboard](docs/dashboard.png)

## Overview

Telecom companies lose significant recurring revenue when subscribers cancel their service (churn), and retaining an existing customer costs far less than acquiring a new one. **ChurnGuard Analytics** combines machine learning, explainable AI (SHAP), and a business-ready Streamlit dashboard to catch at-risk customers early and recommend concrete retention actions.

## Key Business Findings (`clean_data.csv` — 7,043 customers)

- **Overall Churn Rate:** 26.5% (1,869 churned vs 5,174 retained), costing **$139,130.85/month** (30.5% of $456,116.60 total monthly revenue).
- **Contract Type:** Month-to-month customers churn at **42.7%** vs **11.3%** (One year) and **2.8%** (Two year).
- **Tenure:** First-year customers (0–12 mo) churn at **47.4%** vs **9.5%** for 49–72 mo customers.
- **Payment Method:** Electronic check users churn at **45.3%** vs **15.2%** for automatic credit card payments.
- **Services & Support:** Fiber optic (**41.9%**), no Tech Support (**41.6%**), and no Online Security (**41.8%**) are linked to substantially higher churn.

## Model Results (Holdout Test Set — N = 1,409; 374 Churners)

**Recall** is prioritized because missing an actual churner (False Negative) costs far more than offering a small retention discount (False Positive).

| Model | Imbalance Strategy | Recall | Precision | F1-Score | ROC-AUC | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | `scale_pos_weight` | **80.2%** | 51.4% | 62.6% | **84.4%** | 74.6% |
| LightGBM | `class_weight` | 79.9% | 51.8% | 62.9% | 84.1% | 74.9% |
| Random Forest | `class_weight` | 79.9% | 51.2% | 62.4% | 84.4% | 74.4% |
| Logistic Regression | `SMOTE` | 77.0% | 50.3% | 60.9% | 83.8% | 73.7% |
| Decision Tree | `class_weight` | 75.9% | 52.4% | 62.0% | 83.2% | 75.3% |

**XGBoost Confusion Matrix:** 300 TP · 74 FN · 751 TN · 284 FP

## Repository Structure

- `app.py` — 5-page Streamlit dashboard (Risk Prediction, SHAP & Customer Lookup, Business Insights, Retention Actions, Model Comparison)
- `ChurnGuard_Presentation.pptx` — Final 15-slide presentation
- `Models/` — Notebooks (`Preprocessong_&EDA_.ipynb`, `02_feature_engineering_baselines.ipynb`, `03_advanced_models_shap.ipynb`) and `best_model.pkl`
- `Data Processed/` — Cleaned dataset (`clean_data.csv`)
- `Dataset/` — Raw Telco Customer Churn CSV (Kaggle)
- `reports/` — `model_comparison.csv`, diagnostics, and SHAP explainability plots
- `sample_new_customers.csv` — 20 unseen-style customer rows (without `Churn`) for testing live CSV uploads

## How to Run Locally

```bash
git clone https://github.com/ChurnGuard-Analytics/Customer-Churn-Prediction-Retention-Dashboard.git
cd Customer-Churn-Prediction-Retention-Dashboard
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens automatically at `http://localhost:8501`. Upload `Data Processed/clean_data.csv` or `sample_new_customers.csv` in the sidebar to score customers, inspect SHAP explanations, and download prioritized retention action queues.

## Team & Contributions

- **Haneen Sakr (Person 1):** Data Cleaning & Exploratory Data Analysis 
- **Mohamed Sameh (Person 2):** Feature Engineering & Baseline Models 
- **Muhammed Sameh (Person 3):** Advanced Models, Hyperparameter Tuning & SHAP Explainability 
- **Adam Mohamed (Person 4):** Interactive Streamlit Dashboard, Retention Playbook, and Deployment 
