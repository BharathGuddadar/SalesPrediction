# bi_tab.py
import streamlit as st
import pandas as pd
from typing import Dict, List, Optional

def show_bi_tab(monthly_sales_clean: pd.DataFrame, forecasts: Dict[str, List[float]]) -> None:
    """
    Display Business Intelligence dashboard with KPIs, recommendations, and planning tools
    
    Args:
        monthly_sales_clean: Cleaned monthly sales data with columns ['month', 'sales']
        forecasts: Dictionary of model forecasts {model_name: predictions_array}
    """
    st.header("🎯 Business Intelligence Dashboard")
    
    _show_kpi_dashboard(monthly_sales_clean, forecasts)
    _show_business_recommendations(monthly_sales_clean)
    _show_investment_planning()

def _show_kpi_dashboard(df: pd.DataFrame, forecasts: Dict[str, List[float]]) -> None:
    """Display Key Performance Indicators"""
    st.subheader("📊 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Calculate KPIs
    current_month_sales = df['sales'].iloc[-1]
    previous_month_sales = df['sales'].iloc[-2] if len(df) > 1 else current_month_sales
    
    yoy_growth = ((df['sales'].iloc[-1] / df['sales'].iloc[-12] - 1) * 100 
                if len(df) >= 12 else 0)
    
    with col1:
        mom_change = ((current_month_sales/previous_month_sales-1)*100)
        st.metric("Current Month Sales", 
                f"₹{current_month_sales:,.0f}", 
                f"{mom_change:+.1f}%")
    
    with col2:
        forecast_next_month = list(forecasts.values())[0][0] if forecasts else 0
        forecast_change = ((forecast_next_month/current_month_sales-1)*100)
        st.metric("Next Month Forecast", 
                f"₹{forecast_next_month:,.0f}", 
                f"{forecast_change:+.1f}%")
    
    with col3:
        st.metric("YoY Growth", f"{yoy_growth:+.1f}%")
    
    with col4:
        avg_monthly_sales = df['sales'].mean()
        st.metric("Average Monthly Sales", f"₹{avg_monthly_sales:,.0f}")

def _show_business_recommendations(df: pd.DataFrame) -> None:
    """Generate and display AI-powered business recommendations"""
    st.subheader("💡 AI-Powered Business Recommendations")
    
    recommendations = _generate_recommendations(df)
    
    for rec in recommendations:
        st.markdown(f"• {rec}")

def _generate_recommendations(df: pd.DataFrame) -> List[str]:
    """Generate business recommendations based on sales patterns"""
    recommendations = []
    
    # Trend-based recommendations
    recent_growth = (df['sales'].iloc[-3:].mean() / 
                    df['sales'].iloc[-6:-3].mean() - 1) * 100
    
    if recent_growth > 10:
        recommendations.append("📈 **Growing Market**: Consider increasing inventory and marketing spend")
    elif recent_growth < -10:
        recommendations.append("📉 **Declining Trend**: Review pricing strategy and market conditions")
    else:
        recommendations.append("📊 **Stable Market**: Focus on operational efficiency and customer retention")
    
    # Seasonality recommendations
    current_month = df['month'].dt.month.iloc[-1]
    if current_month in [11, 12]:
        recommendations.append("🎄 **Holiday Season**: Prepare for seasonal surge in demand")
    elif current_month in [1, 2]:
        recommendations.append("❄️ **Post-Holiday**: Expect reduced demand, focus on cost optimization")
    
    # Volatility recommendations
    cv = (df['sales'].std() / df['sales'].mean()) * 100
    if cv > 30:
        recommendations.append("⚠️ **High Volatility**: Implement flexible supply chain and safety stock")
    
    return recommendations

def _show_investment_planning() -> None:
    """Display investment planning tools"""
    st.subheader("💰 Investment & Resource Planning")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Inventory Investment Calculator**")
        
        lead_time_days = st.slider("Lead Time (days)", 1, 60, 30, key="lead_time")
        safety_stock_weeks = st.slider("Safety Stock (weeks)", 1, 8, 2, key="safety_stock")
        
        st.write(f"Recommended inventory buffer: {lead_time_days + (safety_stock_weeks * 7)} days")
    
    with col2:
        st.write("**Marketing ROI Simulator**")
        
        budget = st.slider("Marketing Budget (₹)", 10000, 1000000, 100000, step=10000, key="marketing_budget")
        expected_roi = st.slider("Expected ROI (%)", 5, 50, 15, key="marketing_roi")
        
        st.metric("Expected Revenue Impact", 
                 f"₹{budget * (expected_roi/100):,.0f}")