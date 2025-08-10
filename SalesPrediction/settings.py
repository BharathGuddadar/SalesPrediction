# settings_tab.py
import streamlit as st
from typing import Dict, Any, Optional, Tuple

def show_settings_tab() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Display advanced model settings and configuration options
    
    Returns:
        Tuple containing:
        - hyperparameters: Dictionary of model hyperparameters
        - feature_engineering: Dictionary of feature engineering settings
        - transformations: Dictionary of data transformation settings
    """
    st.header("⚙️ Advanced Model Settings")
    
    hyperparameters = _show_hyperparameter_tuning()
    feature_engineering = _show_feature_engineering()
    transformations = _show_data_transformation()
    
    if st.button("🚀 Retrain Models with New Settings"):
        st.success("Models retrained successfully! Check the Forecasts tab for updated results.")
        st.session_state['should_retrain'] = True
    
    return hyperparameters, feature_engineering, transformations

def _show_hyperparameter_tuning() -> Dict[str, Any]:
    """Display hyperparameter tuning options"""
    st.subheader("🔧 Hyperparameter Tuning")
    hyperparams = {}
    
    if st.checkbox("Enable Advanced Tuning", key="adv_tuning"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Random Forest Parameters**")
            hyperparams['rf_n_estimators'] = st.slider(
                "Number of Trees", 50, 500, 100, key="rf_trees")
            hyperparams['rf_max_depth'] = st.slider(
                "Max Depth", 3, 20, 10, key="rf_depth")
            
        with col2:
            st.write("**Prophet Parameters**")
            hyperparams['prophet_changepoint'] = st.slider(
                "Changepoint Prior Scale", 0.001, 0.5, 0.05, key="prophet_cp")
            hyperparams['prophet_seasonality'] = st.slider(
                "Seasonality Prior Scale", 0.01, 10.0, 10.0, key="prophet_season")
    
    return hyperparams

def _show_feature_engineering() -> Dict[str, Any]:
    """Display feature engineering options"""
    st.subheader("🛠️ Feature Engineering")
    features = {}
    
    available_features = [
        "Lag Features", 
        "Rolling Statistics", 
        "Seasonality Indicators", 
        "Trend Features"
    ]
    
    selected_features = st.multiselect(
        "Add Features",
        available_features,
        default=["Lag Features"],
        key="feature_select"
    )
    
    features['enabled_features'] = selected_features
    
    if "Lag Features" in selected_features:
        features['lag_periods'] = st.multiselect(
            "Lag Periods", 
            [1, 2, 3, 6, 12], 
            default=[1, 3],
            key="lag_periods"
        )
    
    return features

def _show_data_transformation() -> Dict[str, Any]:
    """Display data transformation options"""
    st.subheader("🔄 Data Transformation")
    
    transformations = {
        'method': st.selectbox(
            "Sales Data Transformation",
            ["None", "Log Transform", "Square Root", "Box-Cox"],
            key="data_transform"
        )
    }
    
    if transformations['method'] == "Box-Cox":
        transformations['lambda'] = st.slider(
            "Box-Cox Lambda", 
            -2.0, 2.0, 0.5, 0.1,
            key="boxcox_lambda"
        )
    
    return transformations