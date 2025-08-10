# forecast_tab.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from prophet import Prophet

def show_forecast_tab(monthly_sales_clean, monthly_sales, outliers, selected_models, forecast_months, confidence_interval):
    st.header("📈 Sales Forecasting Results")
    
    # Prepare data for modeling
    X = monthly_sales_clean[['month_num']]
    y = monthly_sales_clean['sales']
    
    if len(monthly_sales_clean) < 3:
        st.error("❌ Insufficient data for forecasting. Need at least 3 data points.")
        st.stop()

    # Create future periods
    future_months = np.arange(len(monthly_sales_clean), len(monthly_sales_clean) + forecast_months)
    future_dates = pd.date_range(
        start=monthly_sales_clean['month'].iloc[-1], 
        periods=forecast_months + 1, 
        freq='M'
    )[1:]

    forecasts = {}
    models_performance = {}

    # Model Training and Forecasting
    if "Linear Regression" in selected_models:
        model = LinearRegression()
        model.fit(X, y)
        pred = model.predict(future_months.reshape(-1, 1))
        forecasts["Linear Regression"] = pred
        
        # Calculate performance metrics
        if len(X) > 5:
            cv_scores = cross_val_score(model, X, y, cv=min(5, len(X)-1), scoring='neg_mean_absolute_error')
            models_performance["Linear Regression"] = -cv_scores.mean()

    if "Ridge Regression" in selected_models:
        model = Ridge(alpha=1.0)
        model.fit(X, y)
        pred = model.predict(future_months.reshape(-1, 1))
        forecasts["Ridge Regression"] = pred
        
        if len(X) > 5:
            cv_scores = cross_val_score(model, X, y, cv=min(5, len(X)-1), scoring='neg_mean_absolute_error')
            models_performance["Ridge Regression"] = -cv_scores.mean()

    if "Random Forest" in selected_models:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        pred = model.predict(future_months.reshape(-1, 1))
        forecasts["Random Forest"] = pred
        
        if len(X) > 5:
            cv_scores = cross_val_score(model, X, y, cv=min(5, len(X)-1), scoring='neg_mean_absolute_error')
            models_performance["Random Forest"] = -cv_scores.mean()

    if "Gradient Boosting" in selected_models:
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        pred = model.predict(future_months.reshape(-1, 1))
        forecasts["Gradient Boosting"] = pred
        
        if len(X) > 5:
            cv_scores = cross_val_score(model, X, y, cv=min(5, len(X)-1), scoring='neg_mean_absolute_error')
            models_performance["Gradient Boosting"] = -cv_scores.mean()

    if "Prophet" in selected_models:
        prophet_df = monthly_sales_clean[['month', 'sales']].rename(columns={'month':'ds', 'sales':'y'})
        m = Prophet(
            interval_width=confidence_interval/100,
            seasonality_mode='multiplicative',
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=True
        )
        m.fit(prophet_df)
        
        future = m.make_future_dataframe(periods=forecast_months, freq='M')
        forecast_prophet = m.predict(future)
        forecasts["Prophet"] = forecast_prophet['yhat'].iloc[-forecast_months:].values

    # Display Forecasts
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Interactive forecast visualization
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=monthly_sales_clean['month'],
            y=monthly_sales_clean['sales'],
            mode='lines+markers',
            name='Historical Sales',
            line=dict(color='blue', width=3)
        ))
        
        # Outliers
        if outliers.any():
            outlier_data = monthly_sales[outliers]
            fig.add_trace(go.Scatter(
                x=outlier_data['month'],
                y=outlier_data['sales'],
                mode='markers',
                name='Outliers',
                marker=dict(color='red', size=10, symbol='x')
            ))
        
        # Forecasts
        colors = ['green', 'orange', 'purple', 'brown', 'pink']
        for i, (model_name, pred) in enumerate(forecasts.items()):
            fig.add_trace(go.Scatter(
                x=future_dates,
                y=pred,
                mode='lines+markers',
                name=f'{model_name} Forecast',
                line=dict(color=colors[i % len(colors)], width=2, dash='dash')
            ))
        
        fig.update_layout(
            title='Sales Forecast Comparison',
            xaxis_title='Date',
            yaxis_title='Sales',
            height=600,
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📊 Forecast Summary")
        
        for model_name, pred in forecasts.items():
            avg_forecast = np.mean(pred)
            growth_rate = ((pred[-1] - monthly_sales_clean['sales'].iloc[-1]) / 
                          monthly_sales_clean['sales'].iloc[-1]) * 100
            
            st.markdown(f"""
            <div class="metric-card success-metric">
                <h4>{model_name}</h4>
                <p><strong>Avg Monthly:</strong> ₹{avg_forecast:,.0f}</p>
                <p><strong>Growth:</strong> {growth_rate:+.1f}%</p>
                <p><strong>Next Month:</strong> ₹{pred[0]:,.0f}</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

    return forecasts, models_performance