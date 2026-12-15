from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "taxi_price_pipeline.joblib"
METADATA_PATH = ROOT / "artifacts" / "model_metadata.json"

st.set_page_config(
    page_title="TaxiFare | Trip Price Estimator",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(245, 158, 11, .13), transparent 28%),
            radial-gradient(circle at 90% 8%, rgba(16, 185, 129, .10), transparent 25%),
            #0b1020;
        color: #f8fafc;
    }
    .block-container {max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem;}
    .hero {
        padding: 2rem 2.1rem;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 24px;
        background: linear-gradient(120deg, rgba(30,41,59,.96), rgba(17,24,39,.92));
        box-shadow: 0 18px 55px rgba(0,0,0,.24);
        margin-bottom: 1.4rem;
    }
    .eyebrow {
        color: #fbbf24; font-size: .78rem; font-weight: 800;
        letter-spacing: .16em; text-transform: uppercase;
    }
    .hero h1 {font-size: clamp(2rem, 4vw, 3.15rem); line-height: 1.1; margin: .45rem 0 .55rem;}
    .hero p {color: #cbd5e1; font-size: 1.05rem; margin: 0; max-width: 720px;}
    .tag {
        display:inline-block; margin-top:1rem; padding:.4rem .75rem;
        border-radius:999px; background:rgba(251,191,36,.12);
        border:1px solid rgba(251,191,36,.28); color:#fcd34d;
        font-size:.8rem; font-weight:700;
    }
    div[data-testid="stForm"], div[data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 18px; background: rgba(15,23,42,.78);
    }
    div[data-testid="stForm"] {padding: 1.25rem 1.4rem;}
    div[data-testid="stVerticalBlock"] > div {gap: .75rem;}
    label, .stMarkdown, p, h2, h3 {color: #e5e7eb;}
    div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] div[role="combobox"] {
        border-radius: 10px;
    }
    .stButton button, div[data-testid="stFormSubmitButton"] button {
        border: 0; border-radius: 11px; padding: .65rem 1.2rem;
        font-weight: 800; background: linear-gradient(90deg,#f59e0b,#f97316);
        color: #111827; min-height: 3rem;
    }
    .stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
        border:0; color:#111827; filter:brightness(1.08);
    }
    .price-card {
        margin-top: 1.2rem; padding: 1.5rem 1.7rem;
        border-radius: 18px; border:1px solid rgba(16,185,129,.35);
        background: linear-gradient(120deg,rgba(6,78,59,.55),rgba(15,23,42,.92));
    }
    .price-label {color:#a7f3d0; font-size:.85rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase;}
    .price-value {color:#ecfdf5; font-size:2.7rem; font-weight:900; margin:.15rem 0;}
    .metric-card {
        padding:1rem 1.1rem; border-radius:14px; min-height:105px;
        background:rgba(30,41,59,.75); border:1px solid rgba(255,255,255,.10);
    }
    .metric-name {color:#94a3b8; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.07em;}
    .metric-value {color:#f8fafc; font-size:1.55rem; font-weight:850; margin-top:.3rem;}
    .section-note {color:#94a3b8; font-size:.9rem;}
    footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine Learning · Regression</div>
  <h1>🚕 TaxiFare</h1>
  <p>Estimate a trip fare from distance, duration, ride timing and fare rates — powered by a Polynomial Regression model.</p>
  <span class="tag">POLYNOMIAL REGRESSION · DEGREE 2</span>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Model artifacts not found. Run `python train_model.py` first.")
    st.stop()

model = load_model()
metadata = load_metadata()

left, right = st.columns([1.55, 1], gap="large")

with left:
    st.subheader("Trip information")
    st.caption("Enter the ride details below to estimate its price.")

    with st.form("trip_inputs"):
        st.markdown("**🚘 Ride details**")
        c1, c2 = st.columns(2)
        with c1:
            distance = st.number_input("Trip distance (km)", min_value=0.1, max_value=300.0, value=19.35, step=0.5)
            duration = st.number_input("Trip duration (minutes)", min_value=1.0, max_value=600.0, value=53.82, step=1.0)
            passengers = st.selectbox("Passenger count", [1, 2, 3, 4, 5, 6], index=2)
            time_of_day = st.selectbox("Time of day", ["Morning", "Afternoon", "Evening", "Night"])
        with c2:
            day_of_week = st.selectbox("Day of week", ["Weekday", "Weekend"])
            traffic = st.selectbox("Traffic conditions", ["Low", "Medium", "High"])
            weather = st.selectbox("Weather", ["Clear", "Rain", "Snow"])
            base_fare = st.number_input("Base fare", min_value=0.0, max_value=1000.0, value=3.56, step=0.1)

        st.markdown("**💳 Fare rates**")
        c3, c4 = st.columns(2)
        with c3:
            per_km_rate = st.number_input("Per-km rate", min_value=0.0, max_value=100.0, value=0.80, step=0.01, format="%.2f")
        with c4:
            per_minute_rate = st.number_input("Per-minute rate", min_value=0.0, max_value=100.0, value=0.32, step=0.01, format="%.2f")

        submitted = st.form_submit_button("⚡ Predict trip price", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "Trip_Distance_km": distance,
            "Time_of_Day": time_of_day,
            "Day_of_Week": day_of_week,
            "Passenger_Count": passengers,
            "Traffic_Conditions": traffic,
            "Weather": weather,
            "Base_Fare": base_fare,
            "Per_Km_Rate": per_km_rate,
            "Per_Minute_Rate": per_minute_rate,
            "Trip_Duration_Minutes": duration,
        }])
        prediction = float(model.predict(input_df)[0])
        st.markdown(f"""
        <div class="price-card">
          <div class="price-label">Estimated trip price</div>
          <div class="price-value">{prediction:,.2f}</div>
          <div style="color:#a7f3d0;">Model estimate · not a guaranteed fare</div>
        </div>
        """, unsafe_allow_html=True)

with right:
    st.subheader("Model snapshot")
    st.caption("Held-out test-set performance")
    test_metrics = metadata["test"]
    cards = [
        ("R² SCORE", test_metrics["r2"]),
        ("ADJUSTED R²", test_metrics["adjusted_r2"]),
        ("MAE", test_metrics["mae"]),
        ("MSE", test_metrics["mse"]),
    ]
    for name, value in cards:
        shown = "N/A" if value is None else f"{value:.4f}"
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-name">{name}</div>
          <div class="metric-value">{shown}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="metric-card">
      <div class="metric-name">MODEL DETAILS</div>
      <div style="color:#f8fafc;font-size:1.05rem;font-weight:750;margin-top:.45rem;">Polynomial Regression</div>
      <div class="section-note">Degree 2 · Linear Regression estimator</div>
      <div class="section-note">Preprocessing bundled with the model pipeline</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<div class='section-note'>Built as an educational machine-learning project. "
    "Predictions depend on the patterns and limitations of the training dataset.</div>",
    unsafe_allow_html=True,
)
