# data_processor.py
import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional,Tuple

def process_dates_and_sales(df: pd.DataFrame, date_col: str, sales_col: str) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Process date and sales columns with flexible parsing
    
    Args:
        df: Input DataFrame
        date_col: Name of date column
        sales_col: Name of sales column
        
    Returns:
        Tuple containing:
        - processed_df: DataFrame with processed dates and sales
        - error: Error message or None if successful
    """
    try:
        # Process dates
        df[date_col] = _parse_dates_flexible(df[date_col])
        if df[date_col].isna().any():
            df = df.dropna(subset=[date_col])
            
        # Process sales
        df = df.dropna(subset=[sales_col])
        df = df[df[sales_col] > 0]  # Remove negative sales
        
        # Convert to monthly data
        df[date_col] = df[date_col].dt.to_period('M').dt.to_timestamp()
        monthly_sales = df.groupby(date_col)[sales_col].sum().reset_index()
        monthly_sales = monthly_sales.sort_values(date_col).reset_index(drop=True)
        monthly_sales.columns = ['month', 'sales']
        monthly_sales['month_num'] = np.arange(len(monthly_sales))
        
        return monthly_sales, None
        
    except Exception as e:
        return None, f"Error processing data: {str(e)}"

def _parse_dates_flexible(date_series) -> pd.Series:
    """Enhanced date parsing with multiple format support"""
    formats = [
        '%m/%d/%Y', '%Y-%m-%d', '%d/%m/%Y', '%Y/%m/%d',
        '%m-%d-%Y', '%d-%m-%Y', '%Y%m%d', '%m/%d/%y',
        '%d/%m/%y', '%y/%m/%d', '%y-%m-%d', '%d-%m-%y'
    ]
    
    for fmt in formats:
        try:
            return pd.to_datetime(date_series.astype(str).str.split().str[0], format=fmt, errors='coerce')
        except:
            continue
    
    # Fallback to pandas inference
    return pd.to_datetime(date_series, errors='coerce', infer_datetime_format=True)

def handle_outliers(monthly_sales: pd.DataFrame, method: str, threshold: float) -> pd.DataFrame:
    """
    Handle outliers in sales data
    
    Args:
        monthly_sales: DataFrame with monthly sales
        method: One of ["remove", "cap", "interpolate"]
        threshold: Outlier detection sensitivity
        
    Returns:
        Cleaned DataFrame
    """
    outliers = _detect_outliers(monthly_sales['sales'], threshold=threshold)
    
    if method == "remove":
        return monthly_sales[~outliers].copy()
    elif method == "cap":
        cleaned = monthly_sales.copy()
        Q1, Q3 = monthly_sales['sales'].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
        cleaned['sales'] = cleaned['sales'].clip(lower, upper)
        return cleaned
    else:  # interpolate
        cleaned = monthly_sales.copy()
        cleaned.loc[outliers, 'sales'] = np.nan
        cleaned['sales'] = cleaned['sales'].interpolate()
        return cleaned

def _detect_outliers(data, method='iqr', threshold=1.5):
    """Detect outliers using specified method"""
    if method == 'iqr':
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - threshold * IQR
        upper = Q3 + threshold * IQR
        return (data < lower) | (data > upper)
    elif method == 'zscore':
        z_scores = np.abs(stats.zscore(data))
        return z_scores > threshold