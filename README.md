# Customer Churn Prediction & Retention Dashboard

> Predict which telecom customers are likely to churn, understand why, and act before they leave.

![Status](https://img.shields.io/badge/Status-In%20Development-orange)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

Telecom companies lose significant revenue when customers cancel their subscriptions (churn), and keeping an existing customer costs far less than acquiring a new one. This project predicts which customers are likely to churn, explains **why**, and recommends actions the business can take to retain them.

## Objectives

- Analyze customer data to find the main factors behind churn
- Build and compare machine learning models that predict churn
- Explain each prediction using explainable AI (SHAP)
- Deliver an interactive dashboard that business teams can use to spot high-risk customers and plan retention actions

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle): about 7,000 customers with demographics, account details, services used, charges, and churn status.

## Methodology

1. **Data Cleaning & EDA**: handle missing values and wrong data types, visualize churn patterns
2. **Feature Engineering**: encoding, scaling, new features, and class imbalance handling (SMOTE or class weights)
3. **Modeling**: Logistic Regression and Decision Tree as baselines, then Random Forest, XGBoost, and LightGBM with hyperparameter tuning
4. **Evaluation**: Recall, F1-score, and ROC-AUC, with Recall as the priority because missing a churning customer costs the business the most
5. **Explainability**: SHAP to show which features drive each customer's churn risk
6. **Deployment**: Streamlit dashboard showing churn probability, risk level (High / Medium / Low), and recommended retention actions

## Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · XGBoost · LightGBM · SHAP · Streamlit · GitHub

## Project Status

This project is in its **early phase**. Current progress:

- [x] Project planning and team setup
- [ ] Data cleaning & EDA
- [ ] Feature engineering & baseline models
- [ ] Advanced models, tuning & explainability
- [ ] Streamlit dashboard
- [ ] Final presentation

## Expected Deliverables

- A cleaned dataset and EDA report with business insights
- A trained, evaluated churn prediction model
- SHAP explainability analysis
- An interactive Streamlit dashboard
- A final presentation

## Team

| Member | Role |
|--------|------|
| Member 1 | Data cleaning & EDA |
| Member 2 | Feature engineering & baseline models |
| Member 3 | Advanced models, tuning & explainability |
| Member 4 | Dashboard, business insights & presentation |

## Business Impact

The company can find at-risk customers early, understand why they might leave, and offer them targeted deals, which lowers churn and protects revenue.

## License

This project is licensed under the MIT License.
