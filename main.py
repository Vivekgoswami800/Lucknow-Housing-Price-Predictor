import streamlit as st
import pandas as pd
import joblib
import os

# ================= BASE DIR =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="🏠 Lucknow Housing Predictor",
    page_icon="🏡",
    layout="wide"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
body {
    background-color: #f4f6fa;
}
h1, h2, h3 {
    color: #003366;
}
.stButton>button {
    background-color: #003cff;
    color: white;
    font-size:18px;
    height:55px;
    width:100%;
    border-radius:12px;
}
.stSelectbox select, .stNumberInput input {
    height:45px;
    font-size:15px;
}
.card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.08);
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown("<h1 style='text-align:center;'>🏠 Lucknow Housing Price Predictor 🇮🇳</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;font-size:16px;'>AI-based prediction of house prices in Lucknow (₹ Lakhs)</p>", unsafe_allow_html=True)
st.write("")

# ================= LOAD MODEL =================
MODEL_PATH = os.path.join(BASE_DIR, "housing_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found! Please run train_model.py once.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ================= LOAD DATA =================
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "lucknow_housing.csv")

if not os.path.exists(DATA_PATH):
    st.error("❌ Dataset not found! Check data/processed folder.")
    st.stop()

df = pd.read_csv(DATA_PATH)

# ================= INPUT SECTION =================
st.markdown("<div class='card'>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🏡 House Details", "📊 Insights"])

with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        bhk = st.selectbox("🛏 BHK", sorted(df["bhk"].unique()))
        bathrooms = st.selectbox("🛁 Bathrooms", sorted(df["bathrooms"].unique()))

    with col2:
        area_sq_ft = st.number_input("📐 Built-up Area (sq ft)", min_value=200, step=50)
        carpet_area = st.number_input("🧱 Carpet Area (sq ft)", min_value=150, step=50)

    with col3:
        house_type = st.selectbox("🏘 Property Type", df["type"].unique())
        location = st.selectbox("📍 Location", df["location"].unique())
        status = st.selectbox("📄 Status", df["status"].unique())

with tab2:
    st.info("💡 Bigger carpet area + premium location = higher price")
    st.info("📊 Future scope: location heatmap & price trends")

st.markdown("</div>", unsafe_allow_html=True)

# ================= PREDICTION =================
input_df = pd.DataFrame({
    "bhk": [bhk],
    "type": [house_type],
    "area_sq_ft": [area_sq_ft],
    "location": [location],
    "carpet_area": [carpet_area],
    "status": [status],
    "bathrooms": [bathrooms]
})

input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=model.feature_names_in_, fill_value=0)

st.write("")
if st.button("🔮 Predict House Price"):
    price = model.predict(input_df)[0]

    st.markdown(f"""
    <div class='card' style='text-align:center; background:#e8f0ff;'>
        <h2>💰 Estimated Price</h2>
        <h1 style='color:#003cff;'>₹ {price:.2f} Lakhs</h1>
    </div>
    """, unsafe_allow_html=True)

    st.bar_chart({
        "Low Estimate": [price * 0.9],
        "Predicted": [price],
        "High Estimate": [price * 1.1]
    })

# ================= FOOTER =================
st.write("")
st.markdown("""
<p style='text-align:center;color:gray;font-size:14px;'>
Made with ❤️ by Vivek Kumar <br>
<a href="https://www.linkedin.com/in/vivek-kumar800/" target="_blank">LinkedIn Profile</a>
</p>
""", unsafe_allow_html=True)
