import os
import joblib
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ChurnGuard Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }

    /* Main canvas with subtle geometric dot-grid texture */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #F5F7FF !important;
        background-image: radial-gradient(rgba(79, 70, 229, 0.08) 1px, transparent 1px) !important;
        background-size: 22px 22px !important;
        color: #1E1B4B !important;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(245, 247, 255, 0.88) !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(79, 70, 229, 0.10);
    }
    header[data-testid="stHeader"] * {
        color: #4338CA !important;
    }
    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1280px;
    }

    /* Typography */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #1E1B4B !important;
        letter-spacing: -0.02em;
    }
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stMarkdownContainer"] strong,
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stCaptionContainer"] {
        color: #334155 !important;
    }

    /* Light clean native inputs */
    .stMain div[data-baseweb="select"] > div,
    .stMain input[type="number"],
    .stMain input[type="text"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #E0E7FF !important;
        border-radius: 12px !important;
        color: #1E1B4B !important;
        box-shadow: 0 2px 6px rgba(79, 70, 229, 0.05);
    }
    .stMain div[data-baseweb="select"] input {
        color: #1E1B4B !important;
    }
    .stMain [data-baseweb="tag"],
    .stMain [data-baseweb="tag"] span,
    .stMain [data-baseweb="tag"] svg {
        background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
        border-radius: 8px !important;
        border: none !important;
    }
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E0E7FF !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="menu"] li { color: #1E1B4B !important; }
    div[data-baseweb="menu"] li:hover { background-color: #EEF2FF !important; }

    /* Sidebar — deep midnight-indigo gradient with glow */
    section[data-testid="stSidebar"] {
        background: radial-gradient(circle at 10% 0%, rgba(124, 58, 237, 0.35), transparent 45%),
                    linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(165, 180, 252, 0.16) !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.10) !important;
        border: 1px solid rgba(165, 180, 252, 0.28) !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] *,
    section[data-testid="stSidebar"] div[data-baseweb="select"] span,
    section[data-testid="stSidebar"] div[data-baseweb="select"] div {
        color: #FFFFFF !important;
        fill: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background-color: rgba(255, 255, 255, 0.06) !important;
        border: 1.5px dashed rgba(165, 180, 252, 0.35) !important;
        border-radius: 12px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* Sidebar custom brand header */
    .brand-box {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }
    .brand-logo {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 60%, #06B6D4 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.05rem;
        color: #FFFFFF;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.45);
        flex-shrink: 0;
    }
    .brand-name {
        font-size: 1.15rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .brand-sub {
        font-size: 0.72rem;
        color: #A5B4FC;
        font-weight: 500;
    }

    /* Sidebar nav pills */
    section[data-testid="stSidebar"] .stRadio > label {
        font-size: 0.70rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.10em !important;
        color: #A5B4FC !important;
        margin-bottom: 6px !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px !important; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 9px 13px !important;
        margin: 0 !important;
        width: 100%;
        transition: all 0.18s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(99, 102, 241, 0.22);
        border-color: rgba(165, 180, 252, 0.25);
        transform: translateX(2px);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
        border-color: rgba(255, 255, 255, 0.22) !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.45);
        font-weight: 700;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"],
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child,
    section[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child,
    section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
    }

    /* Gradient Hero Banner with decorative geometric orbs */
    .hero-banner {
        position: relative;
        overflow: hidden;
        background: linear-gradient(125deg, #1E1B4B 0%, #3730A3 52%, #6D28D9 100%);
        border-radius: 20px;
        padding: 26px 30px;
        margin-bottom: 1.35rem;
        box-shadow: 0 12px 30px rgba(49, 46, 129, 0.22);
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        width: 240px;
        height: 240px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(6, 182, 212, 0.35), transparent 70%);
        top: -90px;
        right: -40px;
    }
    .hero-banner::after {
        content: "";
        position: absolute;
        width: 140px;
        height: 140px;
        border-radius: 32px;
        transform: rotate(28deg);
        border: 2px solid rgba(255, 255, 255, 0.14);
        bottom: -55px;
        right: 110px;
    }
    .hero-eyebrow {
        position: relative;
        z-index: 1;
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        color: #E0E7FF;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .stApp .hero-banner h1.hero-title,
    .stApp [data-testid="stMarkdownContainer"] .hero-banner h1.hero-title,
    .hero-title {
        position: relative;
        z-index: 1;
        font-size: 1.9rem;
        font-weight: 800;
        color: #FFFFFF !important;
        line-height: 1.2;
        letter-spacing: -0.025em;
        margin: 0 0 6px 0;
    }
    .stApp .hero-banner p.hero-subtitle,
    .stApp [data-testid="stMarkdownContainer"] .hero-banner p.hero-subtitle,
    .hero-subtitle {
        position: relative;
        z-index: 1;
        font-size: 0.95rem;
        color: #E0E7FF !important;
        margin: 0;
        max-width: 720px;
    }

    /* KPI cards with rounded icon badges & subtle hover lift */
    .metric-card {
        position: relative;
        overflow: hidden;
        background: #FFFFFF;
        border-radius: 16px;
        padding: 18px 20px;
        border: 1px solid #E0E7FF;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.06);
        margin-bottom: 14px;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(79, 70, 229, 0.12);
    }
    .metric-card::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
    }
    .metric-card.risk-high::before {
        background: linear-gradient(90deg, #F43F5E, #FB7185);
    }
    .metric-card.risk-medium::before {
        background: linear-gradient(90deg, #F59E0B, #FBBF24);
    }
    .metric-card.risk-low::before {
        background: linear-gradient(90deg, #10B981, #06B6D4);
    }
    .metric-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 10px;
    }
    .metric-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
    }
    .metric-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        background: #EEF2FF;
        color: #4F46E5;
    }
    .metric-card.risk-high .metric-icon { background: #FFE4E6; color: #E11D48; }
    .metric-card.risk-medium .metric-icon { background: #FEF3C7; color: #D97706; }
    .metric-card.risk-low .metric-icon { background: #D1FAE5; color: #059669; }
    .metric-value {
        font-size: 1.68rem;
        font-weight: 800;
        color: #1E1B4B;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }

    /* Pill risk badges */
    .risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }
    .badge-high { background: #FFE4E6; color: #BE123C; }
    .badge-high .badge-dot { background: #F43F5E; }
    .badge-medium { background: #FEF3C7; color: #B45309; }
    .badge-medium .badge-dot { background: #F59E0B; }
    .badge-low { background: #D1FAE5; color: #047857; }
    .badge-low .badge-dot { background: #10B981; }

    /* Action callout card */
    .action-box {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 16px 20px;
        border: 1px solid #E0E7FF;
        border-left: 5px solid #4F46E5;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.05);
        margin: 8px 0 18px 0;
    }
    .action-box.risk-high {
        background: linear-gradient(90deg, #FFF1F2 0%, #FFFFFF 65%);
        border-color: #FECDD3;
        border-left-color: #F43F5E;
    }
    .action-box.risk-medium {
        background: linear-gradient(90deg, #FFFBEB 0%, #FFFFFF 65%);
        border-color: #FDE68A;
        border-left-color: #F59E0B;
    }
    .action-box.risk-low {
        background: linear-gradient(90deg, #ECFDF5 0%, #FFFFFF 65%);
        border-color: #A7F3D0;
        border-left-color: #10B981;
    }
    .action-title {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #475569;
        margin-bottom: 4px;
    }
    .action-text {
        font-size: 1.04rem;
        font-weight: 700;
        color: #1E1B4B;
        margin-bottom: 2px;
    }
    .action-reason {
        font-size: 0.88rem;
        color: #475569;
    }

    /* Panel cards & Subscriber Profile tiles */
    .panel-card {
        background: #FFFFFF;
        border: 1px solid #E0E7FF;
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.05);
        margin-bottom: 14px;
    }
    .panel-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #1E1B4B;
        margin: 0 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #EEF2FF;
    }
    .profile-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
    }
    .profile-item {
        background: linear-gradient(135deg, #F8FAFC 0%, #EEF2FF 100%);
        border: 1px solid #E0E7FF;
        border-radius: 12px;
        padding: 11px 13px;
    }
    .profile-k {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6366F1;
        margin-bottom: 3px;
    }
    .profile-v {
        font-size: 0.93rem;
        font-weight: 700;
        color: #1E1B4B;
    }

    /* Bulletproof custom sidebar status pill (immune to Streamlit version/theme diffs) */
    .sb-status {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 10px 13px;
        border-radius: 10px;
        font-size: 0.84rem;
        font-weight: 600;
        margin: 6px 0 12px 0;
    }
    .sb-status.ok {
        background: rgba(16, 185, 129, 0.20);
        border: 1px solid rgba(52, 211, 153, 0.48);
        color: #ECFDF5 !important;
    }
    .sb-status.warn {
        background: rgba(245, 158, 11, 0.20);
        border: 1px solid rgba(251, 191, 36, 0.48);
        color: #FEF3C7 !important;
    }
    .sb-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .sb-status.ok .sb-dot { background: #34D399; box-shadow: 0 0 8px #34D399; }
    .sb-status.warn .sb-dot { background: #FBBF24; }

    /* Sidebar success/warning alert box contrast */
    section[data-testid="stSidebar"] [data-testid="stAlert"] {
        background-color: rgba(16, 185, 129, 0.18) !important;
        border: 1px solid rgba(52, 211, 153, 0.45) !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stAlert"] p,
    section[data-testid="stSidebar"] [data-testid="stAlert"] span,
    section[data-testid="stSidebar"] [data-testid="stAlert"] * {
        color: #ECFDF5 !important;
        font-weight: 600 !important;
    }

    /* Alerts & inline code badges */
    .stMain [data-testid="stAlert"] {
        background-color: #EEF2FF !important;
        border: 1px solid #C7D2FE !important;
        border-radius: 12px !important;
    }
    .stMain [data-testid="stAlert"] * { color: #312E81 !important; }
    .stMain code {
        background-color: #E0E7FF !important;
        color: #3730A3 !important;
        border-radius: 6px !important;
        padding: 2px 7px !important;
        font-size: 0.85em !important;
        font-weight: 600 !important;
    }

    /* Gradient Download button */
    .stApp .stDownloadButton button {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.58rem 1.3rem !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.30);
    }
    .stApp .stDownloadButton button * { color: #FFFFFF !important; }
    .stApp .stDownloadButton button:hover {
        background: linear-gradient(135deg, #4338CA 0%, #6D28D9 100%) !important;
        box-shadow: 0 6px 18px rgba(79, 70, 229, 0.42);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_CANDIDATES = [
    Path("models/best_model.joblib"),
    Path("models/best_model.pkl"),
    Path("best_model.joblib"),
    Path("best_model.pkl"),
    Path("models/baseline_logreg.pkl"),
    Path("models/baseline_tree.pkl"),
    Path("artifacts/best_model.pkl"),
]
PIPELINE_CANDIDATES = [
    Path("models/preprocessing_pipeline.joblib"),
    Path("models/preprocessing_pipeline.pkl"),
    Path("models/preprocessor.joblib"),
    Path("models/preprocessor.pkl"),
    Path("preprocessing_pipeline.joblib"),
    Path("preprocessing_pipeline.pkl"),
    Path("preprocessor.joblib"),
    Path("preprocessor.pkl"),
]


def load_model_artifact(file_obj_or_path):
    try:
        return joblib.load(file_obj_or_path)
    except Exception:
        if hasattr(file_obj_or_path, "seek"):
            file_obj_or_path.seek(0)
            return pickle.load(file_obj_or_path)
        with open(file_obj_or_path, "rb") as f:
            return pickle.load(f)


def load_pickle_from_paths(paths):
    for p in paths:
        if p.exists():
            try:
                return load_model_artifact(p), str(p)
            except Exception:
                # Version mismatch between Colab and local sklearn; fallback rebuilds preprocessor cleanly
                continue
    return None, None


def build_fallback_preprocessor(ref_df: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    drop_cols = [c for c in ["customerID", "Churn", "ChurnFlag", "avg_monthly_spend", "churn_probability", "risk_level", "recommended_action", "action_reason"] if c in ref_df.columns]
    X_ref = ref_df.drop(columns=drop_cols, errors="ignore").copy()
    num_cols = [c for c in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "num_services", "charge_increase", "has_internet"] if c in X_ref.columns]
    cat_cols = [c for c in X_ref.columns if c not in num_cols]
    ct = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    ct.fit(X_ref)
    cols = [n.split("__", 1)[1] for n in ct.get_feature_names_out()]
    return ct, cols


def clean_telco_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
        if "MonthlyCharges" in out.columns and "tenure" in out.columns:
            missing_mask = out["TotalCharges"].isna()
            out.loc[missing_mask, "TotalCharges"] = (
                out.loc[missing_mask, "MonthlyCharges"] * out.loc[missing_mask, "tenure"]
            )
    if "tenure" in out.columns:
        out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0)
    if "MonthlyCharges" in out.columns:
        out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)
    return out


SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "tenure" in out.columns:
        out["tenure_group"] = pd.cut(
            out["tenure"].clip(upper=72),
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"],
        ).astype(str)
    present_services = [c for c in SERVICE_COLS if c in out.columns]
    if present_services:
        out["num_services"] = (out[present_services] == "Yes").sum(axis=1)
    if "TotalCharges" in out.columns and "tenure" in out.columns and "MonthlyCharges" in out.columns:
        avg_spend = np.where(
            out["tenure"] > 0,
            out["TotalCharges"] / out["tenure"].clip(lower=1),
            out["MonthlyCharges"],
        )
        out["avg_monthly_spend"] = avg_spend
        out["charge_increase"] = out["MonthlyCharges"] - avg_spend
    if "InternetService" in out.columns:
        out["has_internet"] = (out["InternetService"] != "No").astype(int)
    return out


def prepare_model_input(df: pd.DataFrame, model, pipeline=None) -> pd.DataFrame:
    drop_cols = [c for c in ["customerID", "Churn", "ChurnFlag", "avg_monthly_spend", "churn_probability", "risk_level", "recommended_action", "action_reason"] if c in df.columns]
    X = df.drop(columns=drop_cols, errors="ignore").copy()

    # If the loaded model is already a full sklearn/imblearn Pipeline (e.g. baseline_logreg.pkl), pass raw engineered X
    if hasattr(model, "named_steps"):
        return X

    if pipeline is not None:
        try:
            Xt = pipeline.transform(X)
            cols = [n.split("__", 1)[1] for n in pipeline.get_feature_names_out()]
            return pd.DataFrame(Xt, columns=cols, index=X.index)
        except Exception:
            pass

    # Version-safe fallback if preprocessor.pkl failed to unpickle
    try:
        ct, cols = build_fallback_preprocessor(df)
        Xt = ct.transform(X)
        X_df = pd.DataFrame(Xt, columns=cols, index=X.index)
        if hasattr(model, "feature_names_in_"):
            expected = list(model.feature_names_in_)
            for col in expected:
                if col not in X_df.columns:
                    X_df[col] = 0
            return X_df[expected]
        return X_df
    except Exception:
        pass

    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        if all(col in X.columns for col in expected):
            return X[expected]
        X_encoded = pd.get_dummies(X, drop_first=False)
        for col in expected:
            if col not in X_encoded.columns:
                X_encoded[col] = 0
        return X_encoded[expected]

    return X


def heuristic_risk_score(df: pd.DataFrame) -> np.ndarray:
    """Transparent fallback risk score used only when no trained .pkl model is loaded."""
    scores = np.full(len(df), 0.15, dtype=float)
    if "Contract" in df.columns:
        scores += np.where(df["Contract"] == "Month-to-month", 0.35, 0.0)
        scores += np.where(df["Contract"] == "One year", 0.08, 0.0)
    if "tenure" in df.columns:
        scores += np.where(df["tenure"] <= 12, 0.22, np.where(df["tenure"] <= 24, 0.10, 0.0))
    if "MonthlyCharges" in df.columns:
        scores += np.where(df["MonthlyCharges"] >= 70, 0.12, 0.0)
    if "InternetService" in df.columns:
        scores += np.where(df["InternetService"] == "Fiber optic", 0.10, 0.0)
    if "PaymentMethod" in df.columns:
        scores += np.where(df["PaymentMethod"] == "Electronic check", 0.08, 0.0)
    if "TechSupport" in df.columns:
        scores += np.where(df["TechSupport"] == "No", 0.06, 0.0)
    return np.clip(scores, 0.02, 0.98)


def assign_risk_level(prob: float, high_thr: float, med_thr: float) -> str:
    if prob >= high_thr:
        return "High"
    if prob >= med_thr:
        return "Medium"
    return "Low"


def recommend_retention_action(row: pd.Series) -> tuple[str, str]:
    risk = row.get("risk_level", "Low")
    contract = str(row.get("Contract", ""))
    tenure = float(row.get("tenure", 0) or 0)
    monthly = float(row.get("MonthlyCharges", 0) or 0)
    payment = str(row.get("PaymentMethod", ""))
    tech_support = str(row.get("TechSupport", ""))
    internet = str(row.get("InternetService", ""))

    if risk == "High":
        if "Month-to-month" in contract:
            return (
                "Offer 15-20% discount to upgrade to a 1-year contract",
                "High priority: month-to-month flexibility drives early exits.",
            )
        if monthly >= 75 and "Fiber" in internet:
            return (
                "Offer loyalty bundle discount or right-sized Fiber plan",
                "High monthly bill on Fiber optic signals price sensitivity.",
            )
        if tenure <= 12:
            return (
                "Schedule proactive onboarding call + waived add-on fee",
                "First-year customers are still forming service habits.",
            )
        if tech_support == "No" and internet != "No":
            return (
                "Provide complimentary 3-month Tech Support trial",
                "Unresolved technical issues increase frustration and churn.",
            )
        return (
            "Assign retention specialist for personalized renewal offer",
            "High predicted churn risk; prioritize direct outreach.",
        )

    if risk == "Medium":
        if "Electronic check" in payment:
            return (
                "Incentivize switch to Auto-Pay with small bill credit",
                "Auto-pay reduces friction and missed-payment churn.",
            )
        if "Month-to-month" in contract:
            return (
                "Send targeted annual-plan savings comparison email",
                "Medium risk customers may lock in better value early.",
            )
        return (
            "Send satisfaction check-in and highlight unused benefits",
            "Light-touch engagement keeps risk from escalating.",
        )

    return (
        "Maintain standard loyalty program & referral perks",
        "Low risk: focus on advocacy and upsell readiness.",
    )


def render_metric_card(label: str, value: str, variant: str = "", icon: str = "📊"):
    cls = f"metric-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="metric-top">
                <div class="metric-label">{label}</div>
                <div class="metric-icon">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(level: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(level, "badge-low")
    return f'<span class="risk-badge {cls}"><span class="badge-dot"></span>{level} Risk</span>'


def render_page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">{eyebrow}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_gauge_svg(prob: float, level: str) -> str:
    color = {"High": "#F43F5E", "Medium": "#F59E0B", "Low": "#10B981"}.get(level, "#4F46E5")
    track = "#E0E7FF"
    pct = max(0.0, min(1.0, float(prob)))
    r = 38
    circ = 2 * np.pi * r
    dash = circ * pct
    return f"""
    <div style="display:flex;align-items:center;gap:14px;">
        <svg width="92" height="92" viewBox="0 0 92 92">
            <circle cx="46" cy="46" r="{r}" fill="none" stroke="{track}" stroke-width="10"/>
            <circle cx="46" cy="46" r="{r}" fill="none" stroke="{color}" stroke-width="10"
                stroke-linecap="round"
                stroke-dasharray="{dash:.1f} {circ:.1f}"
                transform="rotate(-90 46 46)"/>
            <text x="46" y="51" text-anchor="middle" font-size="16" font-weight="800" fill="#1E1B4B">{pct:.0%}</text>
        </svg>
        <div>
            <div style="font-size:0.74rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Churn Risk</div>
            <div style="margin-top:4px;">{render_risk_badge(level)}</div>
        </div>
    </div>
    """


# Sidebar
st.sidebar.markdown(
    """
    <div class="brand-box">
        <div class="brand-logo">CG</div>
        <div>
            <div class="brand-name">ChurnGuard</div>
            <div class="brand-sub">Retention Intelligence</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigate",
    ["Risk Prediction", "SHAP & Customer Lookup", "Business Insights", "Retention Actions", "Model Comparison"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Configuration")

def discover_models():
    found = {}
    search_dirs = [Path("models"), Path("Models"), Path("artifacts"), Path(".")]
    for d in search_dirs:
        if not d.exists():
            continue
        for ext in ("*.pkl", "*.joblib"):
            for fp in sorted(d.glob(ext)):
                low = fp.name.lower()
                if "preprocess" in low:
                    continue
                # Skip artifacts pickled with incompatible sklearn versions
                try:
                    _ = load_model_artifact(fp)
                except Exception:
                    continue
                found.setdefault(fp.name, fp)
    ordered = sorted(found.items(), key=lambda kv: (0 if "best" in kv[0].lower() else 1, kv[0]))
    return dict(ordered)


available_models = discover_models()
default_pipeline, pipeline_path = load_pickle_from_paths(PIPELINE_CANDIDATES)
if default_pipeline is None:
    for d in [Path("Models"), Path("models"), Path(".")]:
        p_try = d / "preprocessor.pkl"
        if p_try.exists():
            try:
                default_pipeline = load_model_artifact(p_try)
                pipeline_path = str(p_try)
                break
            except Exception:
                pass

uploaded_model = st.sidebar.file_uploader("Upload best_model (.pkl / .joblib)", type=["pkl", "joblib"])
if uploaded_model is not None:
    try:
        model = load_model_artifact(uploaded_model)
        model_source = f"Uploaded: {uploaded_model.name}"
    except Exception as e:
        st.sidebar.error(f"Failed to load uploaded model: {e}")
        model = None
        model_source = None
elif available_models:
    chosen_name = st.sidebar.selectbox("Select Model Artifact", list(available_models.keys()))
    try:
        model = load_model_artifact(available_models[chosen_name])
        model_source = str(available_models[chosen_name])
    except Exception as e:
        st.sidebar.error(f"Failed to load {chosen_name}: {e}")
        model = None
        model_source = None
else:
    model, model_source = None, None

pipeline = default_pipeline
if model is not None:
    st.sidebar.markdown(
        f'<div class="sb-status ok"><span class="sb-dot"></span><span>Model active: {os.path.basename(model_source)}</span></div>',
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        '<div class="sb-status warn"><span class="sb-dot"></span><span>No model loaded — heuristic preview</span></div>',
        unsafe_allow_html=True,
    )

use_heuristic = st.sidebar.checkbox(
    "Allow heuristic preview if no model",
    value=True,
    help="Preview risk tiers and retention UI using rule-based scoring until best_model.pkl is added.",
)

high_threshold = st.sidebar.slider("High Risk threshold", 0.45, 0.90, 0.65, 0.05)
med_threshold = st.sidebar.slider("Medium Risk threshold", 0.15, 0.60, 0.35, 0.05)
if med_threshold >= high_threshold:
    med_threshold = max(0.05, high_threshold - 0.10)

st.sidebar.markdown("---")
st.sidebar.markdown("### Customer Data")
uploaded_csv = st.sidebar.file_uploader("Upload Telco CSV", type=["csv"])

raw_df = None
if uploaded_csv is not None:
    raw_df = pd.read_csv(uploaded_csv)
elif Path("Data Processed/clean_data(1).csv").exists():
    raw_df = pd.read_csv("Data Processed/clean_data(1).csv")
elif Path("Data Processed/clean_data.csv").exists():
    raw_df = pd.read_csv("Data Processed/clean_data.csv")
elif Path("clean_data.csv").exists():
    raw_df = pd.read_csv("clean_data.csv")
elif Path("data/clean_data.csv").exists():
    raw_df = pd.read_csv("data/clean_data.csv")
elif Path("data/processed/clean_data.csv").exists():
    raw_df = pd.read_csv("data/processed/clean_data.csv")
elif Path("clean_data(1).csv").exists():
    raw_df = pd.read_csv("clean_data(1).csv")

if raw_df is None:
    st.title("🛡️ ChurnGuard Analytics")
    st.info(
        "Upload a customer dataset CSV (Telco Customer Churn format) in the sidebar to score churn risk, "
        "inspect business insights, and generate retention action plans."
    )
    st.markdown(
        """
        **Expected columns** (standard Telco schema):
        `customerID`, `tenure`, `Contract`, `MonthlyCharges`, `TotalCharges`,
        `PaymentMethod`, `InternetService`, `TechSupport`, and optionally `Churn` for EDA validation.
        """
    )
    st.stop()

df = clean_telco_dataframe(raw_df)
df = add_engineered_features(df)

# Score dataset
scored_using_ml = False
if model is not None:
    try:
        X_in = prepare_model_input(df, model, pipeline)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_in)[:, 1]
        else:
            probs = model.predict(X_in).astype(float)
        scored_using_ml = True
    except Exception as e:
        st.warning(f"Model prediction failed ({e}). Check feature compatibility with best_model.pkl.")
        if use_heuristic:
            probs = heuristic_risk_score(df)
        else:
            st.stop()
elif use_heuristic:
    probs = heuristic_risk_score(df)
else:
    st.error("No trained model loaded. Upload `best_model.pkl` or enable heuristic preview in the sidebar.")
    st.stop()

df["churn_probability"] = np.round(probs, 4)
df["risk_level"] = df["churn_probability"].apply(lambda p: assign_risk_level(p, high_threshold, med_threshold))
actions = df.apply(recommend_retention_action, axis=1)
df["recommended_action"] = actions.apply(lambda x: x[0])
df["action_reason"] = actions.apply(lambda x: x[1])

if not scored_using_ml:
    st.caption("Preview mode: scores are from transparent heuristic rules because `best_model.pkl` is not loaded yet.")

# Page 1: Risk Prediction
if page == "Risk Prediction":
    render_page_header("Live Scoring · Portfolio Overview", "Customer Churn Risk Prediction", "Upload customer records to score churn probability and segment into High, Medium, and Low risk tiers.")

    total_customers = len(df)
    high_count = int((df["risk_level"] == "High").sum())
    med_count = int((df["risk_level"] == "Medium").sum())
    low_count = int((df["risk_level"] == "Low").sum())
    monthly_at_risk = (
        df.loc[df["risk_level"] == "High", "MonthlyCharges"].sum()
        if "MonthlyCharges" in df.columns
        else 0.0
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Customers Scored", f"{total_customers:,}", "", "👥")
    with c2:
        render_metric_card("High Risk", f"{high_count:,} ({high_count / max(total_customers, 1):.1%})", "risk-high", "🔥")
    with c3:
        render_metric_card("Medium Risk", f"{med_count:,} ({med_count / max(total_customers, 1):.1%})", "risk-medium", "⚡")
    with c4:
        render_metric_card("High-Risk Monthly Rev", f"${monthly_at_risk:,.0f}", "risk-high", "💸")

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("<div class='panel-card'><div class='panel-title'>Risk Tier Share (Donut View)</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.2, 3.35))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        order = ["High Risk", "Medium Risk", "Low Risk"]
        counts = [high_count, med_count, low_count]
        colors = ["#F43F5E", "#F59E0B", "#10B981"]
        wedges, _ = ax.pie(
            counts,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.42, edgecolor="#FFFFFF", linewidth=3),
        )
        ax.text(0, 0.08, f"{total_customers:,}", ha="center", va="center", fontsize=17, fontweight="bold", color="#1E1B4B")
        ax.text(0, -0.17, "customers", ha="center", va="center", fontsize=9, color="#64748B")
        legend_labels = [f"{lbl}: {cnt:,} ({cnt / max(total_customers, 1):.1%})" for lbl, cnt in zip(order, counts)]
        ax.legend(wedges, legend_labels, loc="lower center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8.5, ncol=1)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown("<div class='panel-card'><div class='panel-title'>Churn Probability Zones</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.2, 3.35))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        ax.axvspan(0, med_threshold, color="#D1FAE5", alpha=0.42, zorder=0)
        ax.axvspan(med_threshold, high_threshold, color="#FEF3C7", alpha=0.42, zorder=0)
        ax.axvspan(high_threshold, 1.0, color="#FFE4E6", alpha=0.45, zorder=0)
        ax.hist(df["churn_probability"], bins=20, color="#4F46E5", alpha=0.88, edgecolor="#FFFFFF", linewidth=0.7, zorder=2)
        ax.axvline(high_threshold, color="#F43F5E", linestyle="--", linewidth=1.8, label=f"High ({high_threshold:.2f})", zorder=3)
        ax.axvline(med_threshold, color="#D97706", linestyle="--", linewidth=1.8, label=f"Medium ({med_threshold:.2f})", zorder=3)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Churn Probability", fontsize=9, color="#475569")
        ax.set_ylabel("Customers", fontsize=9, color="#475569")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#E2E8F0")
        ax.spines["bottom"].set_color("#E2E8F0")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Scored Customers")
    risk_filter = st.multiselect("Filter by Risk Level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    display_cols = [c for c in ["customerID", "Contract", "tenure", "MonthlyCharges", "PaymentMethod", "churn_probability", "risk_level", "recommended_action"] if c in df.columns]
    filtered = df[df["risk_level"].isin(risk_filter)].sort_values("churn_probability", ascending=False)
    st.dataframe(filtered[display_cols].head(250), use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Scored Customers CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="churnguard_scored_customers.csv",
        mime="text/csv",
    )

# Page 2: SHAP & Customer Lookup
elif page == "SHAP & Customer Lookup":
    render_page_header(
        "Explainable AI · Individual Risk",
        "Customer Risk Explanation (SHAP)",
        "Inspect why a specific subscriber is flagged and match drivers to a tailored retention offer.",
    )

    id_col = "customerID" if "customerID" in df.columns else None
    sel_col, spacer_col = st.columns([1.4, 2.6])
    with sel_col:
        if id_col:
            selected_id = st.selectbox(
                "Select Customer ID (sorted by highest churn risk)",
                df.sort_values("churn_probability", ascending=False)[id_col].astype(str).tolist(),
            )
            row = df[df[id_col].astype(str) == selected_id].iloc[0]
            row_idx = df.index[df[id_col].astype(str) == selected_id][0]
        else:
            row_idx = st.number_input("Select Row Index", min_value=0, max_value=len(df) - 1, value=0, step=1)
            row = df.iloc[int(row_idx)]

    risk_cls = f"risk-{row['risk_level'].lower()}"
    c1, c2, c3 = st.columns([1.45, 1.0, 1.0])
    with c1:
        st.markdown(
            f"<div class='metric-card {risk_cls}' style='padding:12px 18px;'>{render_risk_gauge_svg(row['churn_probability'], row['risk_level'])}</div>",
            unsafe_allow_html=True,
        )
    with c2:
        mc = f"${row['MonthlyCharges']:,.2f}" if "MonthlyCharges" in row else "N/A"
        render_metric_card("Monthly Charges", mc, "", "💳")
    with c3:
        ten_txt = f"{int(row['tenure'])} mo" if "tenure" in row else "N/A"
        render_metric_card("Tenure", ten_txt, "", "⏱️")

    st.markdown(
        f"""
        <div class="action-box {risk_cls}">
            <div class="action-title">Recommended Retention Action</div>
            <div class="action-text">{row['recommended_action']}</div>
            <div class="action-reason">{row['action_reason']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown("<div class='panel-card'><div class='panel-title'>Top SHAP Feature Drivers (Log-Odds Impact)</div>", unsafe_allow_html=True)
        if scored_using_ml:
            try:
                import shap

                X_all = prepare_model_input(df, model, pipeline)
                row_pos = df.index.get_loc(row_idx)
                X_one = X_all.iloc[[row_pos]] if hasattr(X_all, "iloc") else X_all[row_pos : row_pos + 1]
                explainer = shap.Explainer(model, X_all[: min(200, len(X_all))])
                sv = explainer(X_one)[0]

                vals = np.array(sv.values, dtype=float)
                names = list(sv.feature_names) if sv.feature_names is not None else [f"f{i}" for i in range(len(vals))]
                # Clean readable feature labels
                clean_names = [n.replace("_", " ").replace("Contract ", "Contract: ").replace("PaymentMethod ", "Payment: ").replace("InternetService ", "Internet: ") for n in names]
                top_k = 8
                order = np.argsort(np.abs(vals))[-top_k:]
                t_vals = vals[order]
                t_labels = [clean_names[i] for i in order]
                bar_colors = ["#F43F5E" if v > 0 else "#4F46E5" for v in t_vals]

                fig, ax = plt.subplots(figsize=(6.4, 3.85))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#FFFFFF")
                bars = ax.barh(t_labels, t_vals, color=bar_colors, height=0.62, edgecolor="none")
                ax.axvline(0, color="#94A3B8", linewidth=1.0)
                max_abs = max(np.max(np.abs(t_vals)), 0.1)
                ax.set_xlim(-max_abs * 1.32 if np.min(t_vals) < 0 else -max_abs * 0.08, max_abs * 1.28)
                ax.tick_params(axis="y", labelsize=9.2, colors="#0F2A44")
                ax.tick_params(axis="x", labelsize=8.5, colors="#64748B")
                ax.set_xlabel("Coral pushes toward Churn · Indigo pushes toward Stay", fontsize=8.5, color="#64748B", labelpad=8)
                ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
                ax.set_axisbelow(True)
                for spine in ("top", "right", "left"):
                    ax.spines[spine].set_visible(False)
                ax.spines["bottom"].set_color("#E2E8F0")

                for bar, v in zip(bars, t_vals):
                    pad = max_abs * 0.03
                    xpos = v + pad if v >= 0 else v - pad
                    ha = "left" if v >= 0 else "right"
                    col = "#BE123C" if v >= 0 else "#4338CA"
                    ax.text(xpos, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=8.6, fontweight="bold", color=col)

                fig.tight_layout(pad=1.1)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            except Exception as e:
                st.info(f"SHAP explanation could not be computed for the loaded model ({e}).")
        else:
            st.info("Upload `best_model.pkl` in the sidebar to compute live SHAP feature attributions.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown("<div class='panel-card'><div class='panel-title'>Subscriber Profile</div>", unsafe_allow_html=True)
        field_specs = [
            ("Contract", "Contract"),
            ("Tenure Group", "tenure_group"),
            ("Payment Method", "PaymentMethod"),
            ("Internet Service", "InternetService"),
            ("Tech Support", "TechSupport"),
            ("Online Security", "OnlineSecurity"),
            ("Total Charges", "TotalCharges"),
            ("Avg Monthly Spend", "avg_monthly_spend"),
        ]
        tiles = []
        for label, col in field_specs:
            if col in df.columns:
                val = row[col]
                if col in ("TotalCharges", "avg_monthly_spend"):
                    try:
                        val_str = f"${float(val):,.2f}"
                    except Exception:
                        val_str = str(val)
                else:
                    val_str = str(val)
                tiles.append(
                    f'<div class="profile-item"><div class="profile-k">{label}</div><div class="profile-v">{val_str}</div></div>'
                )
        st.markdown(f'<div class="profile-grid">{"".join(tiles)}</div></div>', unsafe_allow_html=True)

# Page 3: Business Insights
elif page == "Business Insights":
    render_page_header("Exploratory Analytics · Live Data", "Business Insights & Churn Drivers", "Live exploratory breakdown computed directly from the uploaded customer dataset.")

    has_churn = "Churn" in df.columns
    if has_churn:
        churn_bin = df["Churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
        churn_rate = churn_bin.mean()
        st.markdown(f"**Overall Churn Rate in Uploaded Data:** `{churn_rate:.1%}` ({int(churn_bin.sum()):,} of {len(df):,} customers)")
        target_series = churn_bin
        metric_name = "Churn Rate (%)"
    else:
        st.info("No `Churn` ground-truth column found; charts below show predicted **average churn probability** instead.")
        target_series = df["churn_probability"]
        metric_name = "Avg Predicted Risk (%)"

    df_plot = df.copy()
    df_plot["_target"] = target_series * 100.0

    col1, col2 = st.columns(2)
    with col1:
        if "Contract" in df_plot.columns:
            st.subheader(f"{metric_name} by Contract Type")
            grp = df_plot.groupby("Contract")["_target"].mean().sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            bars = ax.bar(grp.index, grp.values, color=["#F43F5E", "#F59E0B", "#10B981"][: len(grp)])
            ax.set_ylabel(metric_name)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for b, v in zip(bars, grp.values):
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with col2:
        if "tenure_group" in df_plot.columns:
            st.subheader(f"{metric_name} by Tenure Group")
            order = ["0-12", "13-24", "25-48", "49-72"]
            present = [o for o in order if o in df_plot["tenure_group"].unique()]
            grp = df_plot.groupby("tenure_group")["_target"].mean().reindex(present)
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            bars = ax.bar(grp.index, grp.values, color="#4F46E5")
            ax.set_ylabel(metric_name)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for b, v in zip(bars, grp.values):
                ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    col3, col4 = st.columns(2)
    with col3:
        if "PaymentMethod" in df_plot.columns:
            st.subheader(f"{metric_name} by Payment Method")
            grp = df_plot.groupby("PaymentMethod")["_target"].mean().sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            bars = ax.barh(grp.index, grp.values, color="#7C3AED")
            ax.set_xlabel(metric_name)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for b, v in zip(bars, grp.values):
                ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with col4:
        if "MonthlyCharges" in df_plot.columns:
            st.subheader("Monthly Charges vs Risk")
            fig, ax = plt.subplots(figsize=(5.2, 3.4))
            ax.hist(
                df_plot.loc[df_plot["risk_level"] == "High", "MonthlyCharges"],
                bins=20, alpha=0.7, color="#F43F5E", label="High Risk",
            )
            ax.hist(
                df_plot.loc[df_plot["risk_level"] == "Low", "MonthlyCharges"],
                bins=20, alpha=0.6, color="#06B6D4", label="Low Risk",
            )
            ax.set_xlabel("Monthly Charges ($)")
            ax.set_ylabel("Customers")
            ax.legend(frameon=False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# Page 4: Retention Actions
elif page == "Retention Actions":
    render_page_header("Decision Layer · Exportable Queue", "Retention Actions Playbook", "Prioritized outreach queue mapping risk drivers to concrete retention offers.")

    high_df = df[df["risk_level"] == "High"].copy()
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Priority Outreach Count", f"{len(high_df):,}", "risk-high")
    with c2:
        rev_high = high_df["MonthlyCharges"].sum() if "MonthlyCharges" in high_df.columns else 0.0
        render_metric_card("Monthly Revenue at Risk", f"${rev_high:,.0f}", "risk-high")
    with c3:
        annual_exposure = rev_high * 12
        render_metric_card("Annualized Exposure", f"${annual_exposure:,.0f}", "risk-medium")

    st.subheader("Playbook Summary by Recommended Action")
    action_summary = (
        df.groupby(["risk_level", "recommended_action"])
        .agg(
            Customers=("churn_probability", "count"),
            Avg_Risk=("churn_probability", "mean"),
            Monthly_Revenue=("MonthlyCharges", "sum") if "MonthlyCharges" in df.columns else ("churn_probability", "count"),
        )
        .reset_index()
        .sort_values(["Avg_Risk", "Customers"], ascending=False)
    )
    action_summary["Avg_Risk"] = action_summary["Avg_Risk"].map(lambda x: f"{x:.1%}")
    if "MonthlyCharges" in df.columns:
        action_summary["Monthly_Revenue"] = action_summary["Monthly_Revenue"].map(lambda x: f"${x:,.0f}")
    st.dataframe(action_summary, use_container_width=True, hide_index=True)

    st.subheader("Export Retention Queue")
    selected_tier = st.radio("Select Tier to Export", ["High Risk Only", "High & Medium Risk", "All Customers"], horizontal=True)
    if selected_tier == "High Risk Only":
        export_df = df[df["risk_level"] == "High"]
    elif selected_tier == "High & Medium Risk":
        export_df = df[df["risk_level"].isin(["High", "Medium"])]
    else:
        export_df = df

    export_df = export_df.sort_values("churn_probability", ascending=False)
    queue_cols = [c for c in ["customerID", "Contract", "tenure", "MonthlyCharges", "churn_probability", "risk_level", "recommended_action", "action_reason"] if c in export_df.columns]
    st.dataframe(export_df[queue_cols].head(200), use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Action Queue CSV",
        data=export_df[queue_cols].to_csv(index=False).encode("utf-8"),
        file_name="churnguard_retention_queue.csv",
        mime="text/csv",
    )

# Page 5: Model Comparison & SHAP Gallery
elif page == "Model Comparison":
    render_page_header("Validation · Benchmark Results", "Model Comparison & Diagnostics", "Tracks Recall, Precision, F1-score, and ROC-AUC across baseline and tuned models.")

    comp_df = None
    comp_source = None
    for cp in [Path("reports/model_comparison.csv"), Path("model_comparison.csv"), Path("reports/baseline_results.csv"), Path("baseline_results.csv")]:
        if cp.exists():
            comp_df = pd.read_csv(cp)
            comp_source = str(cp)
            break

    if comp_df is None:
        st.info("No `model_comparison.csv` or `baseline_results.csv` found yet. Place them in `reports/` or the project root.")
    else:
        st.caption(f"Loaded from `{comp_source}`")
        if "split" in comp_df.columns:
            split_choice = st.radio("Evaluation Split", sorted(comp_df["split"].unique()), horizontal=True)
            show_df = comp_df[comp_df["split"] == split_choice].copy()
        else:
            show_df = comp_df.copy()

        show_df = show_df.sort_values([c for c in ["recall", "f1", "roc_auc"] if c in show_df.columns], ascending=False)
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        metric_cols = [c for c in ["recall", "precision", "f1", "roc_auc"] if c in show_df.columns]
        if metric_cols and "model" in show_df.columns:
            fig, ax = plt.subplots(figsize=(8.5, 4.0))
            chart_df = show_df.copy()
            if "imbalance" in chart_df.columns:
                chart_df["label"] = chart_df["model"].astype(str) + " (" + chart_df["imbalance"].astype(str) + ")"
            else:
                chart_df["label"] = chart_df["model"].astype(str)
            chart_df.set_index("label")[metric_cols].plot.bar(
                ax=ax,
                color=["#4F46E5", "#06B6D4", "#F59E0B", "#10B981"][: len(metric_cols)],
                width=0.75,
            )
            ax.set_xlabel("")
            ax.set_ylabel("Score")
            ax.set_ylim(0, 1.05)
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.xticks(rotation=20, ha="right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # Display exported SHAP images if present
    shap_imgs = [
        ("SHAP Global Summary", [Path("reports/shap_summary.png"), Path("shap_summary.png")]),
        ("Top Churn Drivers (Mean |SHAP|)", [Path("reports/shap_bar.png"), Path("shap_bar.png")]),
        ("Highest-Risk Customer Waterfall", [Path("reports/shap_waterfall_high_risk.png"), Path("shap_waterfall_high_risk.png")]),
    ]
    found_any = False
    for title, candidates in shap_imgs:
        for ip in candidates:
            if ip.exists():
                if not found_any:
                    st.subheader("Exported SHAP Explainability Plots")
                    found_any = True
                st.markdown(f"**{title}**")
                st.image(str(ip), use_container_width=True)
                break
