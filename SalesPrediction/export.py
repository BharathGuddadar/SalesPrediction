# export_tab.py
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from typing import Dict, Any, Tuple
from datetime import datetime
import numpy as np

def show_export_tab(forecasts: Dict[str, Any], 
                    models_performance: Dict[str, float], 
                    forecast_months: int) -> None:
    """
    Display export options and scenario planning functionality
    
    Args:
        forecasts: Dictionary of model forecasts {model_name: predictions_array}
        models_performance: Dictionary of model performance metrics {model_name: MAE}
        forecast_months: Number of months to forecast
    """
    st.header("📤 Export & Advanced Reports")
    
    # Prepare and display export data
    export_data = _prepare_export_data(forecasts, forecast_months)
    _show_export_options(export_data)
    
    # Show scenario planning
    _show_scenario_planning(forecasts, models_performance, forecast_months)

def _prepare_export_data(forecasts: Dict[str, Any], forecast_months: int) -> pd.DataFrame:
    """Prepare forecast data for export"""
    export_data = pd.DataFrame({
        'Month': [f"Month {i+1}" for i in range(forecast_months)]
    })
    
    for model_name, pred in forecasts.items():
        export_data[f'{model_name}_Forecast'] = pred
    
    st.subheader("📋 Export Preview")
    st.dataframe(export_data)
    return export_data

def _show_export_options(export_data: pd.DataFrame) -> None:
    """Display export format options"""
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV Export
        csv = export_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Forecasts (CSV)",
            data=csv,
            file_name=f'sales_forecast_{datetime.now().strftime("%Y%m%d")}.csv',
            mime='text/csv'
        )
    
    with col2:
        # JSON Export
        json_data = export_data.to_json(orient='records', indent=2)
        st.download_button(
            label="📥 Download Forecasts (JSON)",
            data=json_data,
            file_name=f'sales_forecast_{datetime.now().strftime("%Y%m%d")}.json',
            mime='application/json'
        )

def _show_scenario_planning(forecasts: Dict[str, Any], 
                          models_performance: Dict[str, float],
                          forecast_months: int) -> None:
    """Display scenario planning interface"""
    st.subheader("🎯 Scenario Planning")
    
    if not forecasts:
        st.warning("No forecasts available for scenario planning")
        return
    
    # Get scenario parameters
    optimistic_boost, pessimistic_drop, likely_change = _get_scenario_parameters()
    
    # Calculate and display scenarios
    best_model = (min(models_performance.items(), key=lambda x: x[1])[0] 
                 if models_performance else list(forecasts.keys())[0])
    
    scenarios = _calculate_scenarios(
        forecasts[best_model],
        forecast_months,
        optimistic_boost,
        pessimistic_drop,
        likely_change
    )
    
    _display_scenario_chart(scenarios)

def _get_scenario_parameters() -> Tuple[int, int, int]:
    """Get user input for scenario parameters"""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**Optimistic Scenario**")
        optimistic_boost = st.slider(
            "Optimistic Growth (%)", 0, 100, 20, key="opt")
    
    with col2:
        st.write("**Pessimistic Scenario**")
        pessimistic_drop = st.slider(
            "Pessimistic Decline (%)", 0, 50, 15, key="pess")
    
    with col3:
        st.write("**Most Likely Scenario**")
        likely_change = st.slider(
            "Expected Change (%)", -25, 50, 5, key="likely")
    
    return optimistic_boost, pessimistic_drop, likely_change

def _calculate_scenarios(base_forecast: np.ndarray,
                       forecast_months: int,
                       optimistic_boost: int,
                       pessimistic_drop: int,
                       likely_change: int) -> pd.DataFrame:
    """Calculate different forecast scenarios"""
    return pd.DataFrame({
        'Month': [f"Month {i+1}" for i in range(forecast_months)],
        'Optimistic': base_forecast * (1 + optimistic_boost/100),
        'Most_Likely': base_forecast * (1 + likely_change/100),
        'Pessimistic': base_forecast * (1 - pessimistic_drop/100)
    })

def _display_scenario_chart(scenarios: pd.DataFrame) -> None:
    """Visualize scenario planning results"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=scenarios['Month'], 
        y=scenarios['Optimistic'], 
        name='Optimistic', 
        line=dict(color='green', width=2),
        fill=None, 
        mode='lines'
    ))
    fig.add_trace(go.Scatter(
        x=scenarios['Month'], 
        y=scenarios['Most_Likely'], 
        name='Most Likely', 
        line=dict(color='blue', width=2),
        fill='tonexty', 
        mode='lines'
    ))
    fig.add_trace(go.Scatter(
        x=scenarios['Month'], 
        y=scenarios['Pessimistic'], 
        name='Pessimistic', 
        line=dict(color='red', width=2),
        fill='tonexty', 
        mode='lines'
    ))
    
    fig.update_layout(
        title="Sales Forecast Scenarios",
        xaxis_title="Forecast Period",
        yaxis_title="Sales",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)