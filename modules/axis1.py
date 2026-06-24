# ============================================================
# AXIS 1 - TIME SERIES PREPROCESSING (STREAMLIT SAFE)
# ============================================================

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from scipy.stats import boxcox
from statsmodels.tsa.stattools import adfuller


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_date_columns(df: pd.DataFrame) -> List[str]:
    """Detect date/time columns by name pattern or dtype."""
    date_patterns = [
        r'date|time|year|month|day|quarter|period',
        r'timestamp|datetime|when',
    ]
    candidates = []
    
    for col in df.columns:
        col_lower = col.lower().strip()
        if any(re.search(pat, col_lower) for pat in date_patterns):
            candidates.append(col)
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            candidates.append(col)
    
    return list(dict.fromkeys(candidates))


def detect_value_columns(df: pd.DataFrame, exclude_cols: set) -> List[str]:
    """Detect numeric value columns."""
    numeric = df.select_dtypes(include=["number"]).columns.tolist()
    return [col for col in numeric if col not in exclude_cols]


def infer_frequency(series) -> str:
    """Infer frequency from datetime index."""
    if len(series) < 2:
        return "D"
    
    inferred = pd.infer_freq(series.index)
    if inferred:
        return inferred
    
    delta = (series.index[-1] - series.index[0]) / (len(series) - 1)
    if delta.days > 300:
        return "Y"
    elif delta.days > 20:
        return "M"
    return "D"


def detect_seasonality(series, max_lag=60) -> int:
    """Detect seasonal period using ACF."""
    try:
        from statsmodels.graphics.tsaplots import acf
        acf_vals = acf(
            series.dropna(),
            nlags=min(max_lag, len(series)//3),
            fft=True
        )
        for lag in range(6, len(acf_vals)):
            if acf_vals[lag] > 0.5 and lag > len(series)//30:
                return lag
    except:
        pass
    return 12


# ============================================================
# MAIN SERVICE CLASS
# ============================================================

class Axis1Service:
    """Main service for data loading and preprocessing."""

    def load_data(self, filepath, time_col, value_col, file_type="csv"):
        """Load data from file and prepare time index."""
        if file_type == "csv":
            df = pd.read_csv(filepath)
        elif file_type == "excel":
            df = pd.read_excel(filepath)
        elif file_type == "json":
            df = pd.read_json(filepath)
        else:
            raise ValueError("Unsupported file type")

        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col)
        df.set_index(time_col, inplace=True)

        return df[value_col]

    def handle_missing(self, series, method="interpolation") -> Tuple[pd.Series, float]:
        """Handle missing values with specified method."""
        missing_before = series.isna().sum()

        if method == "interpolation":
            series = series.interpolate()
        elif method == "forward_fill":
            series = series.ffill()
        elif method == "mean":
            series = series.fillna(series.mean())

        missing_percentage = (missing_before / len(series)) * 100
        return series, missing_percentage

    def compute_summary(self, series) -> Dict:
        """Compute basic statistics."""
        return {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "count": int(len(series)),
        }

    def plot_series(self, series, title="Time Series") -> plt.Figure:
        """Plot time series."""
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(series, color="#3498db", linewidth=1.2, alpha=0.9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        fig.patch.set_facecolor("#f8f9fa")
        return fig

    def plot_comparison(self, original, cleaned, title="Before vs After") -> plt.Figure:
        """Compare original and cleaned series side by side."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        ax1.plot(original, color="#e74c3c", linewidth=1, alpha=0.8, label="Original")
        ax1.set_title(f"{title} - Original", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Value")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        ax2.plot(cleaned, color="#27ae60", linewidth=1, alpha=0.8, label="Cleaned")
        ax2.set_title(f"{title} - After Missing Value Handling", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Value")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        fig.patch.set_facecolor("#f8f9fa")
        fig.tight_layout()
        return fig


# ============================================================
# STATIONARITY FUNCTIONS
# ============================================================

def rolling_statistics(series, window=12) -> plt.Figure:
    """Plot series with rolling mean and std."""
    rolling_mean = series.rolling(window).mean()
    rolling_std = series.rolling(window).std()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(series, label="Original", color="#3498db", alpha=0.7, linewidth=1)
    ax.plot(rolling_mean, label=f"Rolling Mean (window={window})", 
            color="#e74c3c", linewidth=2)
    ax.plot(rolling_std, label=f"Rolling Std (window={window})", 
            color="#f39c12", linewidth=2)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_title("Rolling Statistics Analysis", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    fig.patch.set_facecolor("#f8f9fa")
    return fig


def adf_test(series) -> Dict:
    """Perform Augmented Dickey-Fuller test."""
    result = adfuller(series.dropna())
    p_value = result[1]
    stationary = p_value < 0.05

    return {
        "ADF Statistic": float(result[0]),
        "p-value": float(p_value),
        "Critical Values": {
            "1%": float(result[4]['1%']),
            "5%": float(result[4]['5%']),
            "10%": float(result[4]['10%']),
        },
        "stationary": bool(stationary),
        "interpretation": "✅ Series is STATIONARY" if stationary else "⚠️ Series is NON-STATIONARY"
    }


# ============================================================
# TRANSFORMATIONS
# ============================================================

def apply_boxcox(series) -> Tuple[pd.Series, float]:
    """Apply Box-Cox transformation."""
    if (series <= 0).any():
        raise ValueError("Box-Cox requires strictly positive data.")
    
    transformed_data, lambda_value = boxcox(series)
    return pd.Series(transformed_data, index=series.index), lambda_value


def difference_series(series, d=1, D=0, s=12) -> pd.Series:
    """Apply regular and seasonal differencing."""
    diff = series.copy()

    for _ in range(d):
        diff = diff.diff()

    for _ in range(D):
        diff = diff.diff(s)

    return diff.dropna()


def invert_differencing(diff_series, original_series, d=1, D=0, s=12) -> np.ndarray:
    """Undo differencing to return to original scale."""
    result = np.asarray(diff_series, dtype=float)
    original = np.asarray(original_series, dtype=float)
    
    # Undo regular differencing
    for _ in range(d):
        last_value = original[-1]
        result = np.cumsum(result) + last_value
        original = result.copy()
    
    # Undo seasonal differencing
    for _ in range(D):
        last_seasonal = original[-s:] if len(original) >= s else original
        result = np.concatenate([original[:s], 
                                np.array([result[i] + original[i-s] 
                                         for i in range(s, len(result) + s)])])
    
    return result


# ============================================================
# METADATA EXPORT
# ============================================================

def save_metadata(
    filepath: str,
    date_col: str,
    value_col: str,
    missing_method: str,
    d: int,
    D: int,
    s: int,
    boxcox_applied: bool,
    boxcox_lambda: Optional[float] = None,
    group_col: Optional[str] = None,
    selected_group: Optional[str] = None,
):
    """Save transformation metadata for later axes."""
    metadata = {
        "date_col": date_col,
        "value_col": value_col,
        "missing_method": missing_method,
        "d": d,
        "D": D,
        "s": s,
        "boxcox_applied": boxcox_applied,
        "boxcox_lambda": boxcox_lambda if boxcox_lambda is not None else 1.0,
        "group_col": group_col,
        "selected_group": selected_group,
    }
    df_meta = pd.DataFrame([metadata])
    df_meta.to_csv(filepath, index=False)
    return filepath


def load_metadata(filepath: str) -> Dict:
    """Load transformation metadata from CSV."""
    df = pd.read_csv(filepath)
    return df.iloc[0].to_dict()


# ============================================================
# UTILITY: EXPORT PROCESSED SERIES
# ============================================================

def export_series_csv(series: pd.Series, filepath: str):
    """Export processed series to CSV."""
    series.to_csv(filepath)
    return filepath