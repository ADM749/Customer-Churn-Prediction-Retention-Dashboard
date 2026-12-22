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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }

    /* Main canvas & top header (eliminates black Streamlit header bar in dark mode) */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #F4F7FA !important;
        color: #1E293B !important;
    }
    header[data-testid="stHeader"] {
        background-color: #F4F7FA !important;
        border-bottom: 1px solid #E2E8F0;
    }
    header[data-testid="stHeader"] * {
        color: #475569 !important;
    }
    .block-container {
        padding-top: 1.8rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1280px;
    }

    /* Main typography */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #0F2A44 !important;
        letter-spacing: -0.02em;
    }
    .stApp [data-testid="stMarkdownContainer"] p,
    .stApp [data-testid="stMarkdownContainer"] li,
    .stApp [data-testid="stMarkdownContainer"] strong,
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stCaptionContainer"] {
        color: #334155 !important;
    }

    /* Force clean light styling on selectboxes / inputs / multiselects even under dark OS theme */
    .stMain div[data-baseweb="select"] > div,
    .stMain input[type="number"],
    .stMain input[type="text"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        color: #0F2A44 !important;
        box-shadow: 0 1px 2px rgba(15, 42, 68, 0.04);
    }
    .stMain div[data-baseweb="select"] span,
    .stMain div[data-baseweb="select"] div,
    .stMain div[data-baseweb="select"] input {
        color: #0F2A44 !important;
    }
    .stMain div[data-baseweb="select"] svg {
        fill: #475569 !important;
    }
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
    }
    div[data-baseweb="menu"] li {
        color: #0F2A44 !important;
    }
    div[data-baseweb="menu"] li:hover {
        background-color: #F1F5F9 !important;
    }
    .stMain [data-baseweb="tag"] {
        background-color: #0F2A44 !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
    }
    .stMain [data-baseweb="tag"] span {
        color: #FFFFFF !important;
    }

    /* Sidebar design */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1F33 0%, #0F2A44 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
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
        border-color: rgba(255, 255, 255, 0.12) !important;
    }
    /* Sidebar selectbox & uploader soften dark look */
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background-color: rgba(255, 255, 255, 0.06) !important;
        border: 1px dashed rgba(255, 255, 255, 0.25) !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background-color: rgba(15, 118, 110, 0.85) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 7px !important;
    }
    /* Sidebar nav pills */
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 6px !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 8px 12px !important;
        margin: 0 !important;
        width: 100%;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255, 255, 255, 0.10);
    }
    section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
        background: #0F766E !important;
        border-color: rgba(255, 255, 255, 0.18) !important;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] .stRadio label > div:first-child {
        display: none !important;
    }

    /* Page hero strip */
    .page-header {
        margin-bottom: 1.2rem;
    }
    .page-eyebrow {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #0F766E;
        background: #CCFBF1;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .page-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F2A44;
        line-height: 1.2;
        letter-spacing: -0.025em;
        margin: 0 0 4px 0;
    }
    .page-subtitle {
        font-size: 0.94rem;
        color: #64748B;
        margin: 0;
    }

    /* KPI metric cards */
    .metric-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 16px 20px;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #0F766E;
        box-shadow: 0 2px 10px rgba(15, 42, 68, 0.04);
        margin-bottom: 12px;
        height: 100%;
    }
    .metric-card.risk-high {
        border-top-color: #E11D48;
    }
    .metric-card.risk-medium {
        border-top-color: #D97706;
    }
    .metric-card.risk-low {
        border-top-color: #0F766E;
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F2A44;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }

    /* Risk badges */
    .risk-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.01em;
    }
    .badge-high {
        background-color: #FFE4E6;
        color: #BE123C;
    }
    .badge-medium {
        background-color: #FEF3C7;
        color: #B45309;
    }
    .badge-low {
        background-color: #CCFBF1;
        color: #0F766E;
    }

    /* Action callout card */
    .action-box {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 16px 20px;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F766E;
        box-shadow: 0 2px 8px rgba(15, 42, 68, 0.04);
        margin: 8px 0 18px 0;
    }
    .action-box.risk-high {
        background: #FFF1F2;
        border-color: #FECDD3;
        border-left-color: #E11D48;
    }
    .action-box.risk-medium {
        background: #FFFBEB;
        border-color: #FDE68A;
        border-left-color: #D97706;
    }
    .action-box.risk-low {
        background: #F0FDFA;
        border-color: #99F6E4;
        border-left-color: #0F766E;
    }
    .action-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #475569;
        margin-bottom: 3px;
    }
    .action-text {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F2A44;
        margin-bottom: 2px;
    }
    .action-reason {
        font-size: 0.88rem;
        color: #475569;
    }

    /* Panel card for charts & customer profile */
    .panel-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(15, 42, 68, 0.04);
        margin-bottom: 14px;
    }
    .panel-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0F2A44;
        margin: 0 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #F1F5F9;
    }
    .profile-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
    }
    .profile-item {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 12px;
    }
    .profile-k {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 2px;
    }
    .profile-v {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0F2A44;
    }

    /* Download button */
    .stDownloadButton button, .stDownloadButton button p, .stDownloadButton button span {
        background-color: #0F2A44 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.1rem !important;
    }
    .stDownloadButton button:hover {
        background-color: #0F766E !important;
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


def render_metric_card(label: str, value: str, variant: str = ""):
    cls = f"metric-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(level: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(level, "badge-low")
    return f'<span class="risk-badge {cls}">{level} Risk</span>'


def render_page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-eyebrow">{eyebrow}</div>
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Sidebar
st.sidebar.markdown("## 🛡️ ChurnGuard")
st.sidebar.caption("Customer Churn Prediction & Retention Dashboard")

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
    st.sidebar.success(f"Model active: {os.path.basename(model_source)}")
else:
    st.sidebar.warning("No best_model.pkl found. Using heuristic preview if enabled.")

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
        render_metric_card("Customers Scored", f"{total_customers:,}")
    with c2:
        render_metric_card("High Risk", f"{high_count:,} ({high_count / max(total_customers, 1):.1%})", "risk-high")
    with c3:
        render_metric_card("Medium Risk", f"{med_count:,} ({med_count / max(total_customers, 1):.1%})", "risk-medium")
    with c4:
        render_metric_card("High-Risk Monthly Rev", f"${monthly_at_risk:,.0f}", "risk-high")

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("Risk Tier Distribution")
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        order = ["High", "Medium", "Low"]
        counts = [int((df["risk_level"] == k).sum()) for k in order]
        colors = ["#DC2626", "#D97706", "#0D9488"]
        bars = ax.bar(order, counts, color=colors, width=0.55)
        ax.set_ylabel("Customers")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, val in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, val + max(counts) * 0.02, f"{val:,}", ha="center", fontsize=10, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Churn Probability Distribution")
        fig, ax = plt.subplots(figsize=(5.2, 3.3))
        ax.hist(df["churn_probability"], bins=20, color="#0F2A44", alpha=0.85, edgecolor="white")
        ax.axvline(high_threshold, color="#DC2626", linestyle="--", linewidth=1.5, label=f"High ({high_threshold:.2f})")
        ax.axvline(med_threshold, color="#D97706", linestyle="--", linewidth=1.5, label=f"Medium ({med_threshold:.2f})")
        ax.set_xlabel("Churn Probability")
        ax.set_ylabel("Customers")
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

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
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Churn Probability", f"{row['churn_probability']:.1%}", risk_cls)
    with c2:
        st.markdown(
            f"<div class='metric-card {risk_cls}'><div class='metric-label'>Risk Level</div><div style='margin-top:6px'>{render_risk_badge(row['risk_level'])}</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        mc = f"${row['MonthlyCharges']:,.2f}" if "MonthlyCharges" in row else "N/A"
        render_metric_card("Monthly Charges", mc)
    with c4:
        ten_txt = f"{int(row['tenure'])} mo" if "tenure" in row else "N/A"
        render_metric_card("Tenure", ten_txt)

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
                bar_colors = ["#E11D48" if v > 0 else "#0F766E" for v in t_vals]

                fig, ax = plt.subplots(figsize=(6.4, 3.85))
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#FFFFFF")
                bars = ax.barh(t_labels, t_vals, color=bar_colors, height=0.62, edgecolor="none")
                ax.axvline(0, color="#94A3B8", linewidth=1.0)
                max_abs = max(np.max(np.abs(t_vals)), 0.1)
                ax.set_xlim(-max_abs * 1.32 if np.min(t_vals) < 0 else -max_abs * 0.08, max_abs * 1.28)
                ax.tick_params(axis="y", labelsize=9.2, colors="#0F2A44")
                ax.tick_params(axis="x", labelsize=8.5, colors="#64748B")
                ax.set_xlabel("Red pushes toward Churn · Teal pushes toward Stay", fontsize=8.5, color="#64748B", labelpad=8)
                ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
                ax.set_axisbelow(True)
                for spine in ("top", "right", "left"):
                    ax.spines[spine].set_visible(False)
                ax.spines["bottom"].set_color("#E2E8F0")

                for bar, v in zip(bars, t_vals):
                    pad = max_abs * 0.03
                    xpos = v + pad if v >= 0 else v - pad
                    ha = "left" if v >= 0 else "right"
                    col = "#BE123C" if v >= 0 else "#0F766E"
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
            bars = ax.bar(grp.index, grp.values, color=["#DC2626", "#D97706", "#0D9488"][: len(grp)])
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
            bars = ax.bar(grp.index, grp.values, color="#0F2A44")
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
            bars = ax.barh(grp.index, grp.values, color="#0D9488")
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
                bins=20, alpha=0.7, color="#DC2626", label="High Risk",
            )
            ax.hist(
                df_plot.loc[df_plot["risk_level"] == "Low", "MonthlyCharges"],
                bins=20, alpha=0.6, color="#0D9488", label="Low Risk",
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
                color=["#0F766E", "#64748B", "#F59E0B", "#0F2A44"][: len(metric_cols)],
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
