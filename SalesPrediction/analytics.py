# analytics_tab.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Tuple

def show_analytics_tab(monthly_sales_clean: pd.DataFrame, outliers: np.ndarray) -> None:
    """
    Display deep analytics and insights including seasonality, trends, and statistics
    
    Args:
        monthly_sales_clean: Cleaned monthly sales data with columns ['month', 'sales', 'month_num']
        outliers: Boolean array indicating outlier months
    """
    st.header("🔍 Deep Analytics & Insights")
    
    # Create month_name and year columns if they don't exist
    if 'month_name' not in monthly_sales_clean.columns:
        monthly_sales_clean['month_name'] = monthly_sales_clean['month'].dt.month_name()
    if 'year' not in monthly_sales_clean.columns:
        monthly_sales_clean['year'] = monthly_sales_clean['month'].dt.year
    
    col1, col2 = st.columns(2)
    
    with col1:
        _show_seasonality_analysis(monthly_sales_clean)
    
    with col2:
        _show_trend_analysis(monthly_sales_clean)
    
    _show_statistical_insights(monthly_sales_clean, outliers)

def _show_seasonality_analysis(df: pd.DataFrame) -> None:
    """Display seasonality patterns visualization"""
    st.subheader("📅 Seasonality Patterns")
    
    seasonal_pattern = df.groupby('month_name')['sales'].mean().reindex([
        'January', 'February', 'March', 'April', 'May', 'June',
        'July', 'August', 'September', 'October', 'November', 'December'
    ])
    
    fig = px.bar(
        x=seasonal_pattern.index, 
        y=seasonal_pattern.values,
        title="Average Sales by Month",
        labels={'x': 'Month', 'y': 'Average Sales'}
    )
    st.plotly_chart(fig, use_container_width=True)

def _show_trend_analysis(df: pd.DataFrame) -> None:
    """Display trend analysis with moving averages"""
    st.subheader("📈 Trend Analysis")
    
    # Calculate moving averages and growth rates
    df['growth_rate'] = df['sales'].pct_change() * 100
    df['ma_3'] = df['sales'].rolling(3).mean()
    df['ma_6'] = df['sales'].rolling(6).mean()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df['month'], 
        y=df['sales'],
        name='Sales', 
        line=dict(color='blue')
    ))
    fig.add_trace(go.Scatter(
        x=df['month'], 
        y=df['ma_3'],
        name='3-Month MA', 
        line=dict(color='red', dash='dash')
    ))
    fig.add_trace(go.Scatter(
        x=df['month'], 
        y=df['ma_6'],
        name='6-Month MA', 
        line=dict(color='green', dash='dash')
    ))
    fig.update_layout(
        title="Sales Trend with Moving Averages",
        xaxis_title="Date",
        yaxis_title="Sales"
    )
    st.plotly_chart(fig, use_container_width=True)

def _show_statistical_insights(df: pd.DataFrame, outliers: np.ndarray) -> None:
    """Display key statistical metrics"""
    st.subheader("📊 Statistical Insights")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Average Monthly Sales", f"₹{df['sales'].mean():,.0f}")
        st.metric("Sales Volatility (CV)", 
                 f"{(df['sales'].std()/df['sales'].mean()*100):.1f}%")
    
    with col2:
        st.metric("Peak Sales Month", f"₹{df['sales'].max():,.0f}")
        st.metric("Lowest Sales Month", f"₹{df['sales'].min():,.0f}")
    
    with col3:
        trend_slope = np.polyfit(df['month_num'], df['sales'], 1)[0]
        st.metric("Monthly Growth Trend", f"₹{trend_slope:,.0f}")
        total_growth = ((df['sales'].iloc[-1]/df['sales'].iloc[0]-1)*100)
        st.metric("Total Growth", f"{total_growth:.1f}%")
    
    with col4:
        recent_trend = df['sales'].iloc[-3:].mean() - df['sales'].iloc[-6:-3].mean()
        st.metric("Recent Momentum", f"₹{recent_trend:,.0f}")
        outlier_count = outliers.sum()
        st.metric("Outliers Detected", outlier_count)