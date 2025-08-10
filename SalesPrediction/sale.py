import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from prophet import Prophet
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from forecast import show_forecast_tab
from model_comparision import show_model_comparison_tab
from analytics import show_analytics_tab
from export import show_export_tab
from settings import show_settings_tab
from bi import show_bi_tab

# Set Streamlit page config
st.set_page_config(page_title="Advanced Sales Forecasting Pro", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ff6b6b;
        color: #262730;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card h4 {
        color: #262730;
        margin: 0 0 10px 0;
        font-weight: 600;
    }
    .metric-card p {
        color: #262730;
        margin: 5px 0;
        font-size: 14px;
    }
    .success-metric {
        border-left-color: #51cf66;
        background-color: #f3fff3;
    }
    .warning-metric {
        border-left-color: #ffd43b;
        background-color: #fffef0;
    }
    .info-metric {
        border-left-color: #339af0;
        background-color: #f0f7ff;
    }
</style>
""", unsafe_allow_html=True)

st.title("Advanced Sales Forecasting Pro")
st.markdown("*Powered by Multiple AI Models & Advanced Analytics*")

# Sidebar controls
st.sidebar.header("⚙️ Configuration")
forecast_months = st.sidebar.slider("📅 Forecast Period (months)", 1, 24, 6)
confidence_interval = st.sidebar.slider("📊 Confidence Interval (%)", 80, 99, 95)
outlier_threshold = st.sidebar.slider("🎯 Outlier Detection Sensitivity", 1, 10, 3)

# Model selection
st.sidebar.subheader("🤖 Model Selection")
selected_models = st.sidebar.multiselect(
    "Choose Forecasting Models",
    ["Linear Regression", "Random Forest", "Gradient Boosting", "Ridge Regression"],
    default=["Linear Regression", "Random Forest"]
)

# Upload CSV file
uploaded_file = st.file_uploader("📤 Upload your sales CSV file", type=["csv", "txt"])

# Main file (app.py)
from data_loader import load_and_preview_data
from data_processor import process_dates_and_sales, handle_outliers, _detect_outliers

# ... (previous imports and config)

if uploaded_file:
    # Load data using the new module
    df, error = load_and_preview_data(uploaded_file)
    if error:
        st.error(f"❌ {error}")
        st.stop()
        
    # Data Quality Assessment
    st.sidebar.subheader("📈 Data Quality")
    st.sidebar.metric("Total Records", len(df))
    st.sidebar.metric("Missing Values", df.isnull().sum().sum())
    
    # Data Preview Section
    with st.expander("🔍 Data Preview & Quality Check", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Raw Data Sample")
            st.dataframe(df.head(10))
            
        with col2:
            st.subheader("Data Info")
            st.write(f"**Shape:** {df.shape}")
            st.write(f"**Columns:** {', '.join(df.columns)}")
            
            # Data types
            st.write("**Data Types:**")
            for col in df.columns:
                st.write(f"- {col}: {df[col].dtype}")

    # Date and sales column selection
    date_columns = [col for col in df.columns if 'date' in col or 'month' in col or 'time' in col]
    if not date_columns:
        st.error("❌ No date column found. Please ensure your CSV has a date/month column.")
        st.stop()

    date_col = st.selectbox("Select Date Column", date_columns)
    sales_col = st.selectbox("Select Sales Column", [col for col in df.columns if col != date_col])

    # Process data using the new module
    monthly_sales, error = process_dates_and_sales(df, date_col, sales_col)
    if error:
        st.error(f"❌ {error}")
        st.stop()

    # Outlier handling
    outliers = _detect_outliers(monthly_sales['sales'], threshold=outlier_threshold)
    monthly_sales['is_outlier'] = outliers

    handle_outliers_option = st.sidebar.checkbox("🔧 Handle Outliers", value=False)
    if handle_outliers_option:
        outlier_method = st.sidebar.radio("Outlier Treatment", ["Remove", "Cap", "Interpolate"])
        monthly_sales_clean = handle_outliers(monthly_sales, outlier_method.lower(), outlier_threshold)
    else:
        monthly_sales_clean = monthly_sales.copy()

    # ... (rest of your code)

    # Multi-Product Analysis
    product_cols = [col for col in df.columns if 'product' in col or 'category' in col or 'line' in col]
    if product_cols:
        st.sidebar.subheader("🛍️ Product Analysis")
        product_col = st.sidebar.selectbox("Select Product Column", product_cols)
        products = df[product_col].unique()
        selected_products = st.sidebar.multiselect("Select Products", products, default=products[:3])

    # Main Dashboard Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Forecasts", "📊 Model Comparison", "🔍 Deep Analytics", 
        "📤 Export & Reports", "⚙️ Advanced Settings", "🎯 Business Intelligence"
    ])

    with tab1:
        forecasts, models_performance = show_forecast_tab(
            monthly_sales_clean, 
            monthly_sales, 
            outliers, 
            selected_models, 
            forecast_months, 
            confidence_interval
        )

    with tab2:
        forecasts = show_model_comparison_tab(
            models_performance,
            forecasts,
            forecast_months
        )
    with tab3:
        show_analytics_tab(monthly_sales_clean, outliers)
    
    with tab4:
        show_export_tab(forecasts, models_performance, forecast_months)

    with tab5:
        hyperparams, features, transforms = show_settings_tab()
        
        # Store settings in session state for model retraining
        st.session_state['hyperparameters'] = hyperparams
        st.session_state['feature_engineering'] = features
        st.session_state['transformations'] = transforms
    
    with tab6:
        show_bi_tab(monthly_sales_clean, forecasts)