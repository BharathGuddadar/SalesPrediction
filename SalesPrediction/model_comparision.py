# model_comparison_tab.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

def show_model_comparison_tab(models_performance, forecasts, forecast_months):
    st.header("📊 Model Performance Comparison")
    
    if models_performance:
        col1, col2 = st.columns(2)
        
        with col1:
            # Performance metrics chart
            perf_df = pd.DataFrame(list(models_performance.items()), 
                                 columns=['Model', 'MAE (CV)'])
            fig = px.bar(perf_df, x='Model', y='MAE (CV)', 
                       title='Model Performance (Lower is Better)')
            fig.update_traces(marker_color='lightblue')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Performance Metrics")
            for model, mae in models_performance.items():
                st.metric(f"{model} MAE", f"₹{mae:,.0f}")
    
    # Model ensemble
    if len(forecasts) > 1:
        st.subheader("🎯 Ensemble Forecast")
        ensemble_weights = {}
        
        for model in forecasts.keys():
            ensemble_weights[model] = st.slider(
                f"{model} Weight", 
                0.0, 1.0, 
                1.0/len(forecasts))  # Fixed missing parenthesis here
        
        # Normalize weights
        total_weight = sum(ensemble_weights.values())
        if total_weight > 0:
            ensemble_weights = {k: v/total_weight for k, v in ensemble_weights.items()}
            
            ensemble_forecast = np.zeros(forecast_months)
            for model, weight in ensemble_weights.items():
                ensemble_forecast += weight * forecasts[model]
            
            forecasts["Ensemble"] = ensemble_forecast
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Ensemble Weights:**")
                for model, weight in ensemble_weights.items():
                    st.write(f"- {model}: {weight:.2f}")
            
            with col2:
                st.write("**Ensemble Forecast:**")
                for i, pred in enumerate(ensemble_forecast):
                    st.write(f"Month {i+1}: ₹{pred:,.0f}")
    
    return forecasts