import streamlit as st
import numpy as np
import pandas as pd
import pickle  # Fixed: Imported pickle module explicitly

st.set_page_config(layout="wide", page_title="IPL Dynamic Predictor")

@st.cache_resource
def load_models():
    with open('lr.pkl', 'rb') as f:
        lr_loaded = pickle.load(f)
    with open('rf.pkl', 'rb') as f:
        rf_loaded = pickle.load(f)
    with open('xgb.pkl', 'rb') as f:
        xgb_loaded = pickle.load(f)
    return lr_loaded, rf_loaded, xgb_loaded

try:
    lr, rf, xgb = load_models()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False

TEAM_THEMES = {
    'Kolkata Knight Riders': {'primary': '#3a225d', 'secondary': '#f3bc2e', 'text': '#ffffff'},
    'Chennai Super Kings': {'primary': '#fdb913', 'secondary': '#004ba0', 'text': '#000000'},
    'Mumbai Indians': {'primary': '#004b87', 'secondary': '#d1ab3e', 'text': '#ffffff'},
    'Royal Challengers Bangalore': {'primary': '#2b2a29', 'secondary': '#cc0000', 'text': '#ffffff'},
    'Rajasthan Royals': {'primary': '#ea1b85', 'secondary': '#254aa5', 'text': '#ffffff'},
    'Sunrisers Hyderabad': {'primary': '#ff3c00', 'secondary': '#1c1c1c', 'text': '#ffffff'},
    'Delhi Daredevils': {'primary': '#1d4180', 'secondary': '#dd1f26', 'text': '#ffffff'},
    'Kings XI Punjab': {'primary': '#dd1f26', 'secondary': '#dcdcdc', 'text': '#ffffff'}
}

def inject_theme(batting_team_name):
    theme = TEAM_THEMES.get(batting_team_name, {'primary': '#0e1117', 'secondary': '#262730', 'text': '#ffffff'})
    custom_css = f"""
    <style>
        .stApp {{
            background: linear-gradient(135deg, {theme['primary']}ee, #0f1115 95%);
            color: {theme['text']};
        }}
        h1, h2, h3, .stMarkdown p {{
            color: {theme['text']} !important;
            font-weight: 500;
        }}
        div[data-testid="stMetricValue"] {{
            color: {theme['secondary']} !important;
            font-weight: bold;
        }}
        button[data-testid="baseButton-secondary"] {{
            background-color: {theme['secondary']} !important;
            color: white !important;
            border: none !important;
        }}
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)

st.title("Dynamic Multi Model IPL Score Predictor")
st.write("The application theme updates dynamically based on the batting team's jersey colors!")

st.sidebar.header("Input Match Details")
batting = st.sidebar.selectbox("Select Batting Team", list(TEAM_THEMES.keys()))
inject_theme(batting)  # Updates theme immediately on click

# Prevents picking the same team against itself
bowling = st.sidebar.selectbox("Select Bowling Team", [t for t in TEAM_THEMES.keys() if t != batting])
venue = st.sidebar.text_input("Enter Match Venue", value="M Chinnaswamy Stadium")

st.subheader("📊 Live Match Stats (Use Sliders to Simulate)")
col1, col2, col3, col4 = st.columns(4)

with col1:
    overs = st.slider("Current Over", min_value=5.0, max_value=19.5, step=0.1, value=10.0)
with col2:
    runs = st.number_input("Current Score (Runs)", min_value=0, max_value=300, value=85)
with col3:
    wickets = st.number_input("Wickets Fallen", min_value=0, max_value=10, value=3)
with col4:
    runs_last_5 = st.number_input("Runs Scored in Last 5 Overs", min_value=0, max_value=120, value=42)
    wickets_last_5 = st.number_input("Wickets Lost in Last 5 Overs", min_value=0, max_value=10, value=1)

st.subheader("🤖 Select Machine Learning Models for Comparison")
selected_models = st.multiselect(
    "Choose which models you want to execute side-by-side:",
    ["Linear Regression", "Random Forest Regressor", "XGBoost Regressor"],
    default=["Linear Regression", "XGBoost Regressor"]
)

if st.button("Predict Final Score"):
    if not models_loaded:
        st.error("Models not found. Please run the training script first.")
    elif not selected_models:
        st.warning("Please select at least one machine learning model.")
    else:
        # Prepares numpy matrix data matching training columns perfectly
        input_data = np.array([[runs, wickets, overs, runs_last_5, wickets_last_5]])
        predictions = {}
        
        if "Linear Regression" in selected_models:
            predictions['Linear Regression'] = int(lr.predict(input_data)[0])
        if "Random Forest Regressor" in selected_models:
            predictions['Random Forest Regressor'] = int(rf.predict(input_data)[0])
        if "XGBoost Regressor" in selected_models:
            predictions['XGBoost Regressor'] = int(xgb.predict(input_data)[0])

        st.write("### Model Targets")
        m_cols = st.columns(len(predictions))
        for idx, (m_name, score) in enumerate(predictions.items()):
            with m_cols[idx]:
                st.metric(label=f"{m_name}", value=f"{score} Runs")
                
        st.write("---")
        st.write("### Visual Projection Variance")
        chart_df = pd.DataFrame({'Predicted Total Score': list(predictions.values())}, index=list(predictions.keys()))
        st.bar_chart(chart_df)