import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# --- UI Configuration ---
st.set_page_config(
    page_title="Business Profit Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        width: 100%;
        margin-top: 20px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    .title-text {
        color: #2c3e50;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    # Load Scaler
    scaler = None
    if os.path.exists('scaler.pkl'):
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
            
    # Load RF Model
    rf_model = None
    if os.path.exists('rf_model.pkl'):
        with open('rf_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
            
    # Load DL Model
    dl_model = None
    if TF_AVAILABLE and os.path.exists('dl_model.h5'):
        dl_model = load_model('dl_model.h5')
        
    return scaler, rf_model, dl_model

scaler, rf_model, dl_model = load_artifacts()

# --- Main App ---
st.markdown("<h1 class='title-text'>🏢 Business Profit Prediction App 📈</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7f8c8d;'>Predict the potential profit of a business based on its expenditures.</p>", unsafe_allow_html=True)

st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("💡 Enter Expenditure Details")
    
    # Input fields
    marketing_spend = st.number_input("Marketing Spend (₹)", min_value=0.0, value=100000.0, step=1000.0, help="Amount spent on marketing and advertising.")
    rd_spend = st.number_input("R&D Spend (₹)", min_value=0.0, value=50000.0, step=1000.0, help="Amount spent on Research and Development.")
    admin_spend = st.number_input("Administration Cost (₹)", min_value=0.0, value=30000.0, step=1000.0, help="Amount spent on administrative expenses.")
    
    # Model Selection
    model_options = ["Random Forest"]
    if dl_model is not None:
        model_options.append("Deep Learning")
        
    selected_model = st.selectbox("🤖 Select Prediction Model", model_options)
    
    predict_btn = st.button("Predict Profit 🚀")

with col2:
    st.subheader("📊 Prediction Results")
    
    if predict_btn:
        if scaler is None:
            st.error("Error: Scaler not found. Please train the models first.")
        else:
            with st.spinner("Calculating prediction..."):
                # Prepare input data
                input_data = np.array([[marketing_spend, rd_spend, admin_spend]])
                input_scaled = scaler.transform(input_data)
                
                # Make prediction
                prediction = 0
                if selected_model == "Random Forest":
                    if rf_model is not None:
                        prediction = rf_model.predict(input_scaled)[0]
                    else:
                        st.error("Random Forest model not found.")
                elif selected_model == "Deep Learning":
                    if dl_model is not None:
                        prediction = dl_model.predict(input_scaled)[0][0]
                    else:
                        st.error("Deep Learning model not found.")
                
                # Display result
                if prediction > 0:
                    st.markdown(f"""
                        <div class='prediction-box'>
                            <h3 style='color: #7f8c8d;'>Predicted Business Profit</h3>
                            <h1 style='color: #27ae60;'>₹ {prediction:,.2f}</h1>
                            <p style='color: #95a5a6;'>Using {selected_model} Model</p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.success("Prediction generated successfully! 🎉")
                
                # --- Advanced Features: Model Comparison & Visualization ---
                st.divider()
                st.subheader("📈 Advanced Insights")
                
                tab1, tab2 = st.tabs(["Model Comparison", "Model Insights"])
                
                with tab1:
                    st.write("Compare predictions between available models:")
                    comparison_data = {}
                    if rf_model is not None:
                        comparison_data["Random Forest"] = rf_model.predict(input_scaled)[0]
                    if dl_model is not None:
                        comparison_data["Deep Learning"] = dl_model.predict(input_scaled)[0][0]
                        
                    if comparison_data:
                        comp_df = pd.DataFrame(list(comparison_data.items()), columns=['Model', 'Predicted Profit (₹)'])
                        st.bar_chart(comp_df.set_index('Model'))
                
                with tab2:
                    if selected_model == "Random Forest" and rf_model is not None:
                        st.write("Feature Importance (Random Forest):")
                        importance = rf_model.feature_importances_
                        features = ['Marketing Spend', 'R&D Spend', 'Administration']
                        fig, ax = plt.subplots()
                        ax.barh(features, importance, color='#3498db')
                        ax.set_xlabel('Importance Score')
                        st.pyplot(fig)
                    elif selected_model == "Deep Learning" and os.path.exists('dl_history.pkl'):
                        st.write("Deep Learning Training History (Loss):")
                        with open('dl_history.pkl', 'rb') as f:
                            history = pickle.load(f)
                        fig, ax = plt.subplots()
                        ax.plot(history['loss'], label='Training Loss')
                        ax.plot(history['val_loss'], label='Validation Loss')
                        ax.set_xlabel('Epochs')
                        ax.set_ylabel('Mean Squared Error')
                        ax.legend()
                        st.pyplot(fig)
                    else:
                        st.info("Insights available based on selected model and saved artifacts.")
