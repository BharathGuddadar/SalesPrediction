# data_loader.py
import pandas as pd
import streamlit as st
from typing import Optional, Tuple

def load_and_preview_data(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load data from uploaded file and show preview
    
    Args:
        uploaded_file: Uploaded file object from Streamlit
        
    Returns:
        Tuple containing:
        - df: Loaded DataFrame or None if error
        - error: Error message or None if successful
    """
    try:
        df = _load_data_with_fallback(uploaded_file)
        if df is None:
            return None, "Failed to load data with any encoding/separator"
            
        # Clean column names
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
        return df, None
        
    except Exception as e:
        return None, f"Error loading file: {str(e)}"

def _load_data_with_fallback(file) -> Optional[pd.DataFrame]:
    """Try multiple encodings and separators to load data"""
    encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
    separators = [',', '\t', ';']
    
    for encoding in encodings:
        for sep in separators:
            try:
                file.seek(0)
                df = pd.read_csv(file, encoding=encoding, sep=sep)
                if len(df.columns) > 1 and len(df) > 1:
                    return df
            except:
                continue
    
    # Fallback
    try:
        file.seek(0)
        return pd.read_csv(file)
    except:
        return None