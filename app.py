
import streamlit as st
import pandas as pd
import tempfile
import numpy as np
import matplotlib.pyplot as plt
from modules.axis5 import generate_forecast, plot_fan_chart, ForecastError
from modules.axis4_validation import validate_model, plot_diagnostics
from modules.axis3 import (
    compute_acf_pacf,
    plot_acf_pacf,
    suggest_orders_from_acf_pacf,
    suggest_from_spectral_peak,
    grid_search_sarima,
    get_best_model,
    extract_ar_ma_coefficients,
    theoretical_spectrum,
    extract_parameter_summary
)
from modules.spectral_analysis import (
    prepare_numeric_series,
    raw_periodogram,
    welch_spectrum,
    lag_window_spectrum,
    detect_dominant_peaks,
    interpret_peaks,
    plot_raw_periodogram,
    plot_welch_comparison,
    plot_lag_window_spectrum,
    plot_detected_peaks
)
from modules.axis1 import (
    Axis1Service,
    detect_date_columns,
    detect_value_columns,
    detect_seasonality,
    rolling_statistics,
    adf_test,
    apply_boxcox,
    difference_series,
    save_metadata,
    export_series_csv,
)


# ============================================================
# SMALL SAFE HELPERS
# ============================================================

st.session_state.setdefault("axis1_completed", False)
st.session_state.setdefault("validation_passed", False)
st.session_state.setdefault("detected_s", 12)
st.session_state.setdefault("seasonal_period_s", 12)


def clean_numeric_series(series):
    series = pd.Series(series).copy()
    series = pd.to_numeric(series, errors="coerce")
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    return series


def safe_int(value, default=12, minimum=1, maximum=365):
    try:
        value = int(round(float(value)))
    except Exception:
        value = int(default)
    return max(minimum, min(maximum, value))


def infer_seasonality_from_index(index):
    """Infer a useful seasonal period from a DatetimeIndex frequency."""
    try:
        inferred = pd.infer_freq(index)
    except Exception:
        inferred = None

    if inferred is None:
        return None

    freq = str(inferred).upper()
    if freq.startswith("M") or freq.startswith("MS"):
        return 12
    if freq.startswith("Q") or freq.startswith("QS"):
        return 4
    if freq.startswith("W"):
        return 52
    if freq.startswith("D"):
        return 7
    if freq.startswith("A") or freq.startswith("Y"):
        return 1
    return None


def detect_s_automatically(series):
    """Detect seasonal period s and keep a safe fallback."""
    clean_series = clean_numeric_series(series)
    fallback = infer_seasonality_from_index(clean_series.index) or 12

    if len(clean_series) < 8:
        return 1

    detected = None
    try:
        detected = detect_seasonality(clean_series)
    except TypeError:
        try:
            detected = detect_seasonality(clean_series, max_lag=min(60, max(2, len(clean_series) // 2)))
        except Exception:
            detected = None
    except Exception:
        detected = None

    if isinstance(detected, (list, tuple, np.ndarray)) and len(detected) > 0:
        detected = detected[0]

    detected = safe_int(detected if detected is not None else fallback, default=fallback)

    # Avoid impossible seasonal periods for short series.
    if len(clean_series) > 10 and detected >= len(clean_series) // 2:
        detected = safe_int(fallback, default=12, maximum=max(1, len(clean_series) // 4))

    return detected


def set_global_s(value):
    """Store the same seasonal period s for all tabs that need it."""
    value = safe_int(value, default=st.session_state.get("detected_s", 12))
    st.session_state["seasonal_period_s"] = value
    return value


def run_adf_safe(series):
    series = clean_numeric_series(series)
    result = adf_test(series)

    # Keep compatibility with both possible key styles.
    if "p-value" not in result and "pvalue" in result:
        result["p-value"] = result["pvalue"]

    if "ADF Statistic" not in result and "statistic" in result:
        result["ADF Statistic"] = result["statistic"]

    if "Critical Values" not in result and "critical_values" in result:
        result["Critical Values"] = result["critical_values"]

    if "stationary" not in result:
        result["stationary"] = result.get("p-value", 1.0) < 0.05

    if "interpretation" not in result:
        if result["stationary"]:
            result["interpretation"] = "Data is stationary at the 5% significance level."
        else:
            result["interpretation"] = "Data is non-stationary at the 5% significance level."

    return result


def suggest_d_D_automatically(series, s):
    """
    Suggest regular differencing d and seasonal differencing D.
    The function tries small, standard combinations and keeps the first one
    that passes the ADF stationarity test.
    """
    series = clean_numeric_series(series)
    s = int(max(1, s))

    candidates = [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (2, 0),
        (0, 2),
        (2, 1),
        (1, 2),
    ]

    # If there is no meaningful seasonality, do not try seasonal differencing.
    if s <= 1 or len(series) <= 2 * s:
        candidates = [(0, 0), (1, 0), (2, 0)]

    best_d, best_D = 0, 0
    best_pvalue = 1.0

    for d, D in candidates:
        try:
            if d == 0 and D == 0:
                candidate_series = series.copy()
            else:
                candidate_series = difference_series(series.copy(), d=int(d), D=int(D), s=int(s))
                candidate_series = clean_numeric_series(candidate_series)

            if len(candidate_series) < 10:
                continue

            result = run_adf_safe(candidate_series)
            pvalue = float(result.get("p-value", 1.0))

            if pvalue < best_pvalue:
                best_pvalue = pvalue
                best_d, best_D = d, D

            if result.get("stationary", False):
                return int(d), int(D), pvalue

        except Exception:
            continue

    return int(best_d), int(best_D), float(best_pvalue)


def reset_downstream_results():
    """Clear results that depend on a previous selected series."""
    for key in [
        "cleaned_series",
        "boxcox_series",
        "stationary_series",
        "spectral_results",
        "axis3_acf_vals",
        "axis3_pacf_vals",
        "axis3_bound",
        "axis3_suggestion",
        "axis3_results_df",
        "fitted_model",
        "model_name",
        "model_fitted",
        "validation_results",
        "validation_passed",
        "forecast_results",
    ]:
        st.session_state.pop(key, None)


st.title("Time Series Analysis Dashboard")
st.caption("A GUI Application for Time Domain and Frequency Domain Analysis")

st.success("Dashboard started successfully")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ Data Load & Explore",
    "2️⃣ Transform to Stationarity",
    "3️⃣ Spectral Exploration",
    "4️⃣ Model Identification",
    "5️⃣ Model Validation",
    "6️⃣ Forecasting"
])


# ============================================================
# TAB 1 - DATA LOAD & EXPLORE (AXIS 1 - PART 1)
# ============================================================
with tab1:
    st.header("Axis 1 - Data Prospector (Loading & Exploration)")

    st.markdown("""
    **Steps:**
    1. Upload your dataset (CSV, Excel, JSON)
    2. Specify date, group, and value columns
    3. View raw data and basic statistics
    4. Run stationarity test (ADF)
    """)

    uploaded_file = st.file_uploader(
        "Upload dataset",
        type=["csv", "xlsx", "xls", "json"]
    )

    if uploaded_file is not None:
        file_name = uploaded_file.name.lower()

        try:
            if file_name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            elif file_name.endswith((".xlsx", ".xls")):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_json(uploaded_file)

            st.session_state.df_original = df.copy()

            st.success(f"File loaded: {len(df)} rows x {len(df.columns)} columns")

            st.subheader("Data Preview")
            st.dataframe(df.head(10), use_container_width=True)

            st.subheader("Column Information")
            col_info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": [str(df[col].dtype) for col in df.columns],
                "Non-Null": [df[col].count() for col in df.columns],
                "Null Count": [df[col].isna().sum() for col in df.columns],
            })
            st.dataframe(col_info, use_container_width=True)

            # Column selection
            st.subheader("Column Selection")

            columns = df.columns.tolist()

            auto_date_cols = detect_date_columns(df)
            default_date = auto_date_cols[0] if auto_date_cols else columns[0]

            date_col = st.selectbox(
                "Date column name:",
                columns,
                index=columns.index(default_date) if default_date in columns else 0
            )

            # Multiple time series handling in Tab 1 with a clear yes/no radio button.
            group_mode = st.radio(
                "Does dataset contain multiple time series?",
                ["no", "yes"],
                horizontal=True,
                key="group_mode_select"
            )

            df_work = df.copy()
            selected_group = None
            group_col = None

            if group_mode == "yes":
                candidate_group_cols = [col for col in columns if col != date_col]

                if candidate_group_cols:
                    group_col = st.selectbox(
                        "Grouping column name:",
                        candidate_group_cols,
                        key="group_col_select"
                    )

                    groups = sorted(df_work[group_col].dropna().unique())
                    st.write(f"Available groups: {len(groups)} unique values")
                    st.write(f"Sample: {groups[:10]}{'...' if len(groups) > 10 else ''}")

                    selected_group = st.selectbox(
                        "Choose group:",
                        groups,
                        key="selected_group_select"
                    )

                    df_work = df_work[df_work[group_col] == selected_group].copy()
                    st.info(f"Selected group: {selected_group} ({len(df_work)} rows)")
                else:
                    st.warning("No grouping column available.")

            # Auto-detect value columns after possible group selection.
            exclude_cols = {date_col}
            if group_col is not None:
                exclude_cols.add(group_col)

            auto_value_cols = detect_value_columns(df_work, exclude_cols)
            value_candidates = [col for col in columns if col not in exclude_cols]

            if auto_value_cols:
                default_value = auto_value_cols[0]
            elif value_candidates:
                default_value = value_candidates[0]
            else:
                default_value = columns[0]

            value_col = st.selectbox(
                "Value column name:",
                value_candidates if value_candidates else columns,
                index=(value_candidates if value_candidates else columns).index(default_value)
                if default_value in (value_candidates if value_candidates else columns) else 0
            )

            st.session_state.date_col = date_col
            st.session_state.value_col = value_col
            st.session_state.group_col = group_col
            st.session_state.selected_group = selected_group
            st.session_state.df_selected_raw = df_work.copy()

            if st.button("Load & Analyze Data", key="btn_load_data", use_container_width=True):
                try:
                    with st.spinner("Processing..."):
                        reset_downstream_results()

                        df_indexed = df_work.copy()
                        df_indexed[date_col] = pd.to_datetime(df_indexed[date_col])
                        df_indexed = df_indexed.sort_values(date_col)
                        df_indexed.set_index(date_col, inplace=True)

                        series = pd.to_numeric(df_indexed[value_col].copy(), errors="coerce")
                        series = series.replace([np.inf, -np.inf], np.nan)

                        detected_s = detect_s_automatically(series.dropna())
                        st.session_state["detected_s"] = int(detected_s)
                        set_global_s(detected_s)
                        st.session_state["s_select"] = int(detected_s)
                        st.session_state["seasonal_period_tab4"] = int(detected_s)

                        st.session_state.original_series = series.copy()

                        st.info(f"Automatic seasonal period detected: s = {int(detected_s)}. This value is used as the starting value in Tabs 2, 4, and forecasting metadata.")

                        st.subheader("Raw Series Statistics")
                        axis1 = Axis1Service()
                        stats = axis1.compute_summary(series.dropna())

                        col1, col2, col3, col4, col5 = st.columns(5)
                        with col1:
                            st.metric("Count", stats["count"])
                        with col2:
                            st.metric("Mean", f"{stats['mean']:.2f}")
                        with col3:
                            st.metric("Std Dev", f"{stats['std']:.2f}")
                        with col4:
                            st.metric("Min", f"{stats['min']:.2f}")
                        with col5:
                            st.metric("Max", f"{stats['max']:.2f}")

                        st.subheader("Raw Time Series")
                        fig_raw = axis1.plot_series(series.dropna(), "Raw Time Series")
                        st.pyplot(fig_raw)

                        st.subheader("Stationarity Test (Augmented Dickey-Fuller)")
                        adf_result = run_adf_safe(series)

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("ADF Statistic", f"{adf_result['ADF Statistic']:.4f}")
                        with col2:
                            st.metric("p-value", f"{adf_result['p-value']:.4f}")
                        with col3:
                            verdict_text = "STATIONARY" if adf_result['stationary'] else "NON-STATIONARY"
                            st.metric("Result", verdict_text)

                        st.write("**Critical Values:**")
                        crit_df = pd.DataFrame({
                            "Level": ["1%", "5%", "10%"],
                            "Value": [
                                adf_result['Critical Values']['1%'],
                                adf_result['Critical Values']['5%'],
                                adf_result['Critical Values']['10%'],
                            ]
                        })
                        st.dataframe(crit_df, use_container_width=True)

                        st.info(adf_result['interpretation'])

                        if adf_result['stationary']:
                            # If original series is already stationary, Tabs 3, 4, 5, and 6 can use it directly.
                            st.session_state.stationary_series = series.dropna().copy()
                            st.session_state.cleaned_series = series.dropna().copy()
                            st.session_state.metadata = {
                                "date_col": st.session_state.date_col,
                                "value_col": st.session_state.value_col,
                                "missing_method": "none",
                                "d": 0,
                                "D": 0,
                                "s": int(st.session_state.get("seasonal_period_s", st.session_state.get("s_select", 1))),
                                "boxcox_applied": False,
                                "boxcox_lambda": 1.0,
                                "group_col": group_col,
                                "selected_group": selected_group,
                                "convert_returns": False,
                                "window_size": None,
                            }

                            st.success("""
                            Great. Your original series is already stationary.

                            You can proceed directly to Tab 3 (Spectral Exploration) and Tab 4 (Model Identification).
                            Tab 2 remains optional.
                            """)
                        else:
                            st.warning("""
                            Series is non-stationary.

                            Go to Tab 2 (Transform to Stationarity) to apply differencing and/or transformations.
                            """)

                        st.session_state.axis1_completed = True

                except Exception as e:
                    st.error(f"Error: {str(e)}")

        except Exception as e:
            st.error(f"Could not read file: {str(e)}")

    else:
        st.info("Upload a CSV, Excel, or JSON file to begin")


# ============================================================
# TAB 2 - TRANSFORM TO STATIONARITY (AXIS 1 - PART 2)
# ============================================================
with tab2:
    st.header("Axis 1 - Transform to Stationarity (Continued)")

    if not st.session_state.axis1_completed:
        st.warning("Please complete Tab 1 (Data Load & Explore) first!")
    else:
        st.markdown("""
        **Available Transformations:**
        - Missing value imputation (interpolation, forward fill, mean)
        - Box-Cox power transformation
        - Regular differencing (d)
        - Seasonal differencing (D)
        - Rolling window statistics

        Apply transformations to achieve stationarity for modeling.
        """)

        st.subheader("Transformation Parameters")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            missing_method = st.selectbox(
                "Missing value method:",
                ["interpolation", "forward_fill", "mean"],
                key="missing_method_select"
            )

        with col2:
            window_size = st.slider(
                "Rolling window size:",
                min_value=2,
                max_value=60,
                value=30,
                key="window_size_select"
            )

        with col3:
            use_boxcox = st.selectbox(
                "Apply Box-Cox?",
                ["no", "yes"],
                key="boxcox_select"
            )

        with col4:
            convert_returns = st.selectbox(
                "Convert to returns (log returns)?",
                ["no", "yes"],
                key="returns_select"
            )

        # Automatic s is used as the starting value, but the user can still override it.
        col1, col2, col3 = st.columns(3)

        with col3:
            s = st.number_input(
                "Seasonal period (s):",
                min_value=1,
                max_value=365,
                value=int(st.session_state.get("s_select", st.session_state.get("seasonal_period_s", st.session_state.get("detected_s", 12)))),
                key="s_select"
            )
            set_global_s(s)

        # Automatic d and D suggestion based on ADF.
        base_for_suggestion = st.session_state.original_series.copy()

        try:
            temp_series = pd.to_numeric(base_for_suggestion, errors="coerce").replace([np.inf, -np.inf], np.nan)

            if convert_returns == "yes":
                temp_series = np.log(temp_series / temp_series.shift(1))
                temp_series = temp_series.replace([np.inf, -np.inf], np.nan).dropna()

            axis1_for_suggestion = Axis1Service()
            temp_series, _ = axis1_for_suggestion.handle_missing(temp_series, missing_method)
            temp_series = clean_numeric_series(temp_series)

            if use_boxcox == "yes" and (temp_series > 0).all():
                temp_boxcox, _ = apply_boxcox(temp_series)
                temp_series = pd.Series(temp_boxcox, index=temp_series.index)

            suggested_d, suggested_D, suggested_p = suggest_d_D_automatically(temp_series, int(s))

            st.info(
                f"Automatic suggestion: d = {suggested_d}, D = {suggested_D} "
                f"(ADF p-value after suggested differencing: {suggested_p:.4f})"
            )

        except Exception:
            suggested_d, suggested_D = 0, 0
            st.info("Automatic suggestion could not be computed. Default values d = 0 and D = 0 are used.")

        with col1:
            d = st.number_input(
                "Regular differencing (d):",
                min_value=0,
                max_value=5,
                value=int(suggested_d),
                key="d_select"
            )

        with col2:
            D = st.number_input(
                "Seasonal differencing (D):",
                min_value=0,
                max_value=3,
                value=int(suggested_D),
                key="D_select"
            )

        if st.button("Apply Transformations", key="btn_transform", use_container_width=True):
            try:
                with st.spinner("Applying transformations..."):

                    series = st.session_state.original_series.copy()
                    series = pd.to_numeric(series, errors="coerce")
                    series = series.replace([np.inf, -np.inf], np.nan)

                    if convert_returns == "yes":
                        series = np.log(series / series.shift(1))
                        series = series.replace([np.inf, -np.inf], np.nan).dropna()

                    original_for_display = series.copy()
                    axis1 = Axis1Service()
                    series, missing_pct = axis1.handle_missing(series, missing_method)
                    series = clean_numeric_series(series)

                    st.session_state.cleaned_series = series.copy()

                    st.subheader("Missing Value Handling")
                    st.write(f"**Method:** {missing_method}")
                    st.write(f"**Missing values found and handled:** {missing_pct:.2f}%")

                    st.subheader("Before vs After Missing Value Handling")
                    fig_missing = axis1.plot_comparison(
                        original_for_display,
                        series,
                        "Missing Value Imputation"
                    )
                    st.pyplot(fig_missing)

                    boxcox_lambda = None
                    if use_boxcox == "yes":
                        if (series > 0).all():
                            st.subheader("Box-Cox Transformation")
                            series_boxcox, boxcox_lambda = apply_boxcox(series)
                            series = pd.Series(series_boxcox, index=series.index).dropna()
                            st.success(f"Box-Cox applied (lambda = {boxcox_lambda:.4f})")
                            st.session_state.boxcox_series = series.copy()
                        else:
                            st.warning("Box-Cox requires positive values. Skipping.")
                            st.session_state.boxcox_series = series.copy()
                            boxcox_lambda = 1.0
                    else:
                        st.session_state.boxcox_series = series.copy()
                        boxcox_lambda = 1.0

                    if d > 0 or D > 0:
                        st.subheader("Differencing Applied")
                        series_before_diff = series.copy()
                        series = difference_series(series, d=int(d), D=int(D), s=int(s))
                        series = clean_numeric_series(series)
                        st.write(f"Regular differencing: d = {int(d)}")
                        st.write(f"Seasonal differencing: D = {int(D)}, s = {int(s)}")

                    st.session_state.stationary_series = series.copy()

                    st.subheader("Rolling Statistics (Before Differencing)")
                    fig_rolling_before = rolling_statistics(st.session_state.cleaned_series, window_size)
                    st.pyplot(fig_rolling_before)

                    st.subheader("Stationary Time Series Plot")
                    fig_stationary, ax = plt.subplots(figsize=(12, 4))
                    ax.plot(series.index, series.values)
                    ax.set_title("Stationary Time Series")
                    ax.set_xlabel("Time")
                    ax.set_ylabel("Value")
                    ax.grid(True)
                    st.pyplot(fig_stationary)

                    st.subheader("Rolling Statistics (After Transformation)")
                    fig_rolling_after = rolling_statistics(series, window_size)
                    st.pyplot(fig_rolling_after)

                    st.subheader("Final Stationarity Test (After Transformation)")
                    final_adf = run_adf_safe(series)

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("ADF Statistic", f"{final_adf['ADF Statistic']:.4f}")
                    with col2:
                        st.metric("p-value", f"{final_adf['p-value']:.4f}")
                    with col3:
                        verdict = "STATIONARY" if final_adf['stationary'] else "NON-STATIONARY"
                        st.metric("Result", verdict)

                    st.info(final_adf['interpretation'])

                    if final_adf['stationary']:
                        st.success("""
                        Transformation complete.

                        Your series is now stationary and ready for:
                        - Tab 3: Spectral Exploration & Cycle Detection
                        - Tab 4: Model Identification & Selection
                        """)
                    else:
                        st.warning("""
                        Series still shows signs of non-stationarity.

                        Consider:
                        - Increasing differencing (d or D)
                        - Adjusting the seasonal period (s)
                        - Re-examining your data
                        """)

                    metadata = {
                        "date_col": st.session_state.date_col,
                        "value_col": st.session_state.value_col,
                        "missing_method": missing_method,
                        "d": int(d),
                        "D": int(D),
                        "s": int(s),
                        "boxcox_applied": use_boxcox == "yes",
                        "boxcox_lambda": float(boxcox_lambda) if boxcox_lambda is not None else 1.0,
                        "group_col": st.session_state.get("group_col"),
                        "selected_group": st.session_state.get("selected_group"),
                        "convert_returns": convert_returns == "yes",
                        "window_size": int(window_size),
                    }
                    st.session_state.metadata = metadata

                    st.success("Transformation metadata saved")

                    st.subheader("Transformed Series Preview")
                    preview_df = pd.DataFrame({
                        "Date": series.index,
                        "Value": series.values
                    })
                    st.dataframe(preview_df.tail(10), use_container_width=True)

            except Exception as e:
                st.error(f"Error during transformation: {str(e)}")


with tab3:
    st.header("3 Spectral Exploration & Cycle Detection")
    st.info(
        "Axis 2: Raw periodogram, tapering, Welch smoothing, lag-window spectral estimator, "
        "confidence bands, and dominant cycle detection."
    )

    if "stationary_series" not in st.session_state:
        st.warning("Please complete Tab 2 first, unless the original series was already stationary in Tab 1.")
    else:
        data = st.session_state["stationary_series"]

        st.subheader("Stationary Series Used for Spectral Analysis")
        st.dataframe(data.head())

        try:
            if isinstance(data, pd.DataFrame):
                numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

                if len(numeric_cols) == 0:
                    st.error("No numeric column found in the stationary data.")
                    st.stop()

                selected_col = st.selectbox(
                    "Select the stationary numeric column for spectral analysis",
                    numeric_cols
                )

                series = pd.to_numeric(data[selected_col], errors="coerce").dropna()
            else:
                series = prepare_numeric_series(data)

            values = series.values.astype(float)

            st.warning(
                "Important statistical warning: the raw periodogram is useful for exploration, "
                "but it is not a consistent estimator of the spectral density. "
                "For reliable interpretation, use the smoothed lag-window estimator below."
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                x_axis_mode = st.radio(
                    "Display x-axis as",
                    ["Frequency", "Period"],
                    horizontal=True
                )

            with col2:
                taper_type = st.selectbox(
                    "Tapering option",
                    ["None", "Hann", "Hamming", "Cosine Bell"]
                )

            with col3:
                analysis_method = st.selectbox(
                    "Main smoothing method",
                    ["Lag-window estimator", "Welch"]
                )

            st.divider()

            st.subheader("Lag-window estimator settings")

            col4, col5, col6 = st.columns(3)

            with col4:
                lag_window_name = st.selectbox(
                    "Lag window",
                    ["Daniell", "Bartlett", "Parzen"]
                )

            with col5:
                max_M = max(2, min(60, len(values) // 2))
                default_M = max(2, min(12, max_M))

                M = st.slider(
                    "Bandwidth / truncation point M",
                    min_value=2,
                    max_value=max_M,
                    value=default_M
                )

            with col6:
                min_prominence_ratio = st.slider(
                    "Peak sensitivity",
                    min_value=0.01,
                    max_value=0.50,
                    value=0.10,
                    step=0.01
                )

            st.subheader("Welch settings")

            max_nperseg = max(4, min(128, len(values)))
            default_nperseg = max(4, min(32, max_nperseg))

            nperseg = st.slider(
                "Welch segment length",
                min_value=4,
                max_value=max_nperseg,
                value=default_nperseg
            )

            run_axis2 = st.button("Run Spectral Analysis")

            if run_axis2:
                with st.spinner("Running spectral analysis..."):
                    raw_f, raw_p = raw_periodogram(
                        values,
                        taper_type=taper_type
                    )

                    welch_f, welch_p = welch_spectrum(
                        values,
                        nperseg=nperseg
                    )

                    lag_f, lag_spectrum, lower_ci, upper_ci, equivalent_df = lag_window_spectrum(
                        values,
                        M=M,
                        window_name=lag_window_name,
                        n_freq=256
                    )

                    if analysis_method == "Lag-window estimator":
                        peaks_table = detect_dominant_peaks(
                            lag_f,
                            lag_spectrum,
                            min_prominence_ratio=min_prominence_ratio,
                            max_peaks=8
                        )
                        peak_plot_f = lag_f
                        peak_plot_spectrum = lag_spectrum
                    else:
                        peaks_table = detect_dominant_peaks(
                            welch_f,
                            welch_p,
                            min_prominence_ratio=min_prominence_ratio,
                            max_peaks=8
                        )
                        peak_plot_f = welch_f
                        peak_plot_spectrum = welch_p

                    interpretation = interpret_peaks(peaks_table)

                    st.session_state["spectral_results"] = {
                        "raw_frequencies": raw_f,
                        "raw_power": raw_p,
                        "welch_frequencies": welch_f,
                        "welch_power": welch_p,
                        "lag_frequencies": lag_f,
                        "lag_spectrum": lag_spectrum,
                        "lower_ci": lower_ci,
                        "upper_ci": upper_ci,
                        "equivalent_df": equivalent_df,
                        "peaks_table": peaks_table,
                        "interpretation": interpretation,
                        "method": analysis_method,
                        "lag_window": lag_window_name,
                        "bandwidth_M": M
                    }

                st.success("Spectral analysis completed successfully")

                st.subheader("1. Raw Periodogram")
                fig1 = plot_raw_periodogram(
                    raw_f,
                    raw_p,
                    x_axis_mode=x_axis_mode
                )
                st.pyplot(fig1)

                st.subheader("2. Raw Periodogram vs Welch Smoothed Spectrum")
                fig2 = plot_welch_comparison(
                    raw_f,
                    raw_p,
                    welch_f,
                    welch_p,
                    x_axis_mode=x_axis_mode
                )
                st.pyplot(fig2)

                st.subheader("3. Lag-window Smoothed Spectrum with 95% Confidence Band")
                st.caption(
                    f"Window: {lag_window_name} | Bandwidth M = {M} | "
                    f"Approximate equivalent degrees of freedom nu = {equivalent_df}"
                )

                fig3 = plot_lag_window_spectrum(
                    lag_f,
                    lag_spectrum,
                    lower_ci,
                    upper_ci,
                    x_axis_mode=x_axis_mode
                )
                st.pyplot(fig3)

                st.subheader("4. Detected Dominant Spectral Peaks")
                fig4 = plot_detected_peaks(
                    peak_plot_f,
                    peak_plot_spectrum,
                    peaks_table,
                    x_axis_mode=x_axis_mode
                )
                st.pyplot(fig4)

                st.subheader("5. Dominant Cycles Table")

                if len(peaks_table) > 0:
                    st.dataframe(peaks_table)

                    csv_data = peaks_table.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="Download dominant cycles as CSV",
                        data=csv_data,
                        file_name="dominant_cycles_axis2.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No dominant peaks detected. Try lowering peak sensitivity or changing M.")

                st.subheader("6. Automatic Spectral Interpretation")
                st.success(interpretation)

                st.subheader("7. Frequency-domain suggestion for Axis 3")

                if len(peaks_table) > 0:
                    top_period = peaks_table.iloc[0]["Period"]
                    top_frequency = peaks_table.iloc[0]["Frequency"]

                    st.info(
                        f"The dominant spectral peak corresponds to a period of approximately "
                        f"{top_period:.2f} observations "
                        f"(frequency = {top_frequency:.4f}). "
                        f"This information can guide Axis 3: consider an AR(2) component "
                        f"for quasi-periodic behavior or a seasonal ARIMA component if the period "
                        f"matches a known seasonal cycle."
                    )
                else:
                    st.info(
                        "No strong periodic structure was detected. Axis 3 may begin with simpler "
                        "ARMA/ARIMA candidates guided mainly by ACF and PACF."
                    )

        except Exception as e:
            st.error(f"Error while running enhanced spectral analysis: {e}")

with tab4:
    st.header("4 Model Identification & Selection")
    st.info("Axis 3: ACF/PACF, model suggestion, SARIMA grid search, and model fitting.")

    if "stationary_series" not in st.session_state:
        st.warning("Please complete Tab 2 first, unless the original series was already stationary in Tab 1.")
    else:
        data = st.session_state["stationary_series"]

        if isinstance(data, pd.DataFrame):
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            selected_col = st.selectbox("Select numeric column for modeling", numeric_cols)
            series = pd.to_numeric(data[selected_col], errors="coerce").dropna()
        else:
            series = pd.Series(data).dropna()

        st.subheader("Stationary Series for Model Identification")
        st.dataframe(series.head())

        max_lags = st.slider(
            "Maximum lags for ACF/PACF",
            min_value=5,
            max_value=min(60, len(series)//2 - 1),
            value=min(40, len(series)//2 - 1)
        )

        if st.button("Show ACF/PACF"):
            try:
                acf_vals, pacf_vals, bound, nlags = compute_acf_pacf(series, max_lags=max_lags)

                st.session_state["axis3_acf_vals"] = acf_vals
                st.session_state["axis3_pacf_vals"] = pacf_vals
                st.session_state["axis3_bound"] = bound

                fig = plot_acf_pacf(acf_vals, pacf_vals, bound, len(series))
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error while plotting ACF/PACF: {e}")

        st.divider()

        st.subheader("Model Suggestion")

        # Only seasonal period input remains – p_max and q_max are now fixed internally.
        default_s = int(st.session_state.get("seasonal_period_s", st.session_state.get("detected_s", 12)))
        if "metadata" in st.session_state:
            default_s = int(st.session_state.metadata.get("s", default_s))
        elif "s_select" in st.session_state:
            default_s = int(st.session_state.s_select)

        seasonal_period = st.number_input(
            "Seasonal period s",
            min_value=1,
            max_value=365,
            value=default_s,
            key="seasonal_period_tab4"
        )
        seasonal_period = set_global_s(seasonal_period)
        if "metadata" in st.session_state:
            st.session_state.metadata["s"] = int(seasonal_period)

        if st.button("Suggest Model from ACF/PACF"):
            # Reuse stored values if available, else compute
            if "axis3_acf_vals" in st.session_state:
                acf_vals = st.session_state["axis3_acf_vals"]
                pacf_vals = st.session_state["axis3_pacf_vals"]
                bound = st.session_state["axis3_bound"]
            else:
                acf_vals, pacf_vals, bound, nlags = compute_acf_pacf(series, max_lags=max_lags)

            try:
                # Fixed small values (2) – identical to the previous default inputs.
                suggestion, message = suggest_orders_from_acf_pacf(
                    acf_vals,
                    pacf_vals,
                    bound,
                    p_max_user=10,
                    q_max_user=10
                )

                st.success(f"Suggested order: ARMA{suggestion}")
                st.info(message)

                st.session_state["axis3_suggestion"] = suggestion

            except Exception as e:
                st.error(f"Error while suggesting model: {e}")

        if "spectral_results" in st.session_state:
            st.subheader("Frequency-domain Suggestion from Axis 2")

            try:
                peaks_table = st.session_state["spectral_results"].get("peaks_table", None)

                if peaks_table is not None and len(peaks_table) > 0:
                    dominant_freq = float(peaks_table.iloc[0]["Frequency"])

                    spectral_msg = suggest_from_spectral_peak(
                        dominant_freq,
                        seasonal_period
                    )

                    st.info(spectral_msg)
                else:
                    st.warning("No dominant spectral peak found from Axis 2.")

            except Exception as e:
                st.error(f"Error while reading Axis 2 results: {e}")

        st.divider()

        st.subheader("SARIMA Grid Search")

        col4, col5, col6, col7 = st.columns(4)

        with col4:
            p_max = st.number_input("Grid p max", min_value=0, max_value=50, value=2)

        with col5:
            q_max = st.number_input("Grid q max", min_value=0, max_value=50, value=2)

        with col6:
            P_max = st.number_input("Grid P max", min_value=0, max_value=10, value=1)

        with col7:
            Q_max = st.number_input("Grid Q max", min_value=0, max_value=10, value=1)

        if st.button("Run Grid Search"):
            try:
                progress_bar = st.progress(0, text="Grid search progress: 0%")
                progress_status = st.empty()

                def grid_progress_callback(current, total):
                    if total <= 0:
                        pct = 100
                    else:
                        pct = int(round((current / total) * 100))
                    pct = max(0, min(100, pct))
                    progress_bar.progress(pct, text=f"Grid search progress: {pct}%")
                    progress_status.caption(f"Fitted {current} / {total} candidate models")

                with st.spinner("Running SARIMA grid search..."):
                    try:
                        results_df = grid_search_sarima(
                            series,
                            s=seasonal_period,
                            p_max=p_max,
                            q_max=q_max,
                            P_max=P_max,
                            Q_max=Q_max,
                            progress_callback=grid_progress_callback
                        )
                    except TypeError:
                        # Compatibility fallback if axis3.py does not support progress_callback yet.
                        results_df = grid_search_sarima(
                            series,
                            s=seasonal_period,
                            p_max=p_max,
                            q_max=q_max,
                            P_max=P_max,
                            Q_max=Q_max
                        )
                        progress_bar.progress(100, text="Grid search progress: 100%")

                progress_bar.progress(100, text="Grid search progress: 100%")

                st.session_state["axis3_results_df"] = results_df

                if results_df is None or len(results_df) == 0:
                    st.error("No model could be fitted. Try smaller orders or check the stationary series.")
                else:
                    display_df = results_df.drop(columns=["fit"], errors="ignore")
                    st.success("Grid search completed successfully")
                    st.dataframe(display_df)

            except Exception as e:
                st.error(f"Error during grid search: {e}")

        if "axis3_results_df" in st.session_state:
            st.divider()
            st.subheader("Select Final Model")

            results_df = st.session_state["axis3_results_df"]
            model_options = results_df["Model"].tolist()

            selected_model_name = st.selectbox("Choose model", model_options)

            if st.button("Fit Selected Model"):
                try:
                    selected_row = results_df[results_df["Model"] == selected_model_name].iloc[0]

                    fitted_model = selected_row["fit"]

                    st.session_state["fitted_model"] = fitted_model
                    st.session_state["model_name"] = selected_model_name
                    st.session_state["model_fitted"] = True

                    st.success(f"Model fitted successfully: {selected_model_name}")

                    st.subheader("Parameter Summary")
                    params_df = extract_parameter_summary(fitted_model)
                    st.dataframe(params_df)

                    st.subheader("Model Information")

                    st.write(f"**AICc:** {selected_row['AICc']:.4f}")
                    st.write(f"**BIC:** {selected_row['BIC']:.4f}")
                    st.write(f"**Log-Likelihood:** {selected_row['LogLik']:.4f}")

                    ar_coeffs, ar_lags, ma_coeffs, ma_lags, sigma2 = extract_ar_ma_coefficients(fitted_model)

                    freqs, spec = theoretical_spectrum(
                        ar_coeffs,
                        ar_lags,
                        ma_coeffs,
                        ma_lags,
                        sigma2
                    )

                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(freqs, spec, linewidth=2)
                    ax.set_title(f"Theoretical Spectrum - {selected_model_name}")
                    ax.set_xlabel("Frequency")
                    ax.set_ylabel("Spectral Density")
                    ax.grid(True)
                    st.pyplot(fig)

                except Exception as e:
                    st.error(f"Error while fitting selected model: {e}")
                    
with tab5:
    st.header("5 Model Validation & Residual Diagnostics")
    st.info("Axis 4: Ljung-Box, Jarque-Bera, cumulative periodogram, and residual spectral diagnostics.")

    if "fitted_model" not in st.session_state:
        st.warning("Please fit a model in Tab 4 first.")
    else:
        fitted_model = st.session_state["fitted_model"]

        max_lag = st.slider(
            "Maximum lag for Ljung-Box test",
            min_value=5,
            max_value=50,
            value=30
        )

        spectral_bandwidth = st.slider(
            "Spectral bandwidth M",
            min_value=2,
            max_value=50,
            value=10
        )

        spectral_window = st.selectbox(
            "Lag window for residual spectral density",
            ["bartlett", "parzen", "daniell"]
        )

        if st.button("Run Model Validation"):
            try:
                residuals = fitted_model.resid

                model_dict = {
                    "residuals": residuals,
                    "p": 0,
                    "q": 0
                }

                results = validate_model(
                    model_dict,
                    max_lag=max_lag,
                    spectral_bandwidth=spectral_bandwidth,
                    spectral_window=spectral_window
                )

                st.session_state["validation_results"] = results
                st.session_state["validation_passed"] = results["verdict"]["passed"]

                if results["verdict"]["passed"]:
                    st.success("Model validation passed")
                else:
                    st.error("Model validation failed")

                st.subheader("Validation Summary")
                st.code(results["verdict"]["summary"])

                st.subheader("Diagnostic Plot Grid")
                fig = plot_diagnostics(results)
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error while running model validation: {e}")

with tab6:
    st.header("6 Forecasting & Uncertainty Quantification")
    st.info("Axis 5: Forecast horizon, fan chart, prediction intervals, and forecast table.")

    if "fitted_model" not in st.session_state:
        st.warning("Please fit a model in Tab 4 first.")
    elif not st.session_state.get("validation_passed", False):
        st.warning("Forecasting is disabled until the model passes validation in Tab 5.")
    else:
        fitted_model = st.session_state["fitted_model"]

        h = st.number_input(
            "Forecast horizon",
            min_value=1,
            max_value=100,
            value=12,
            step=1
        )

        if st.button("Generate Forecast"):
            try:
                ar_coeffs, ar_lags, ma_coeffs, ma_lags, sigma2 = extract_ar_ma_coefficients(fitted_model)

                model_dict = {
                    "fit": fitted_model,
                    "ar_coeffs": ar_coeffs,
                    "ar_lags": ar_lags,
                    "ma_coeffs": ma_coeffs,
                    "ma_lags": ma_lags,
                    "sigma2": sigma2
                }

                transformations_metadata = st.session_state.get("metadata", {
                    "d": 0,
                    "D": 0,
                    "s": int(st.session_state.get("seasonal_period_s", st.session_state.get("detected_s", 1))),
                    "boxcox_lambda": 1.0
                })

                if "cleaned_series" in st.session_state:
                    original_series = st.session_state["cleaned_series"].dropna()
                else:
                    original_series = st.session_state["stationary_series"].dropna()

                time_index = original_series.index

                forecast_results = generate_forecast(
                    model=model_dict,
                    validation_passed=True,
                    transformations_metadata=transformations_metadata,
                    time_index=time_index,
                    original_series=original_series,
                    boxcox_series=st.session_state.get("boxcox_series", None),
                    h=int(h)
                )

                st.session_state["forecast_results"] = forecast_results

                st.success("Forecast generated successfully")

                st.subheader("Forecast Fan Chart")
                fig = plot_fan_chart(
                    forecast_results=forecast_results,
                    history=original_series.values,
                    history_index=original_series.index,
                    n_history=40
                )
                st.pyplot(fig)

                st.subheader("Forecast Table")
                forecast_table = forecast_results["forecast_table"]
                st.dataframe(forecast_table)

                csv_data = forecast_table.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Forecast Table as CSV",
                    data=csv_data,
                    file_name="forecast_table_axis5.csv",
                    mime="text/csv"
                )

                st.subheader("Spectral Insight")
                st.code(forecast_results["spectral_insight"])

            except ForecastError as e:
                st.error(str(e))

            except Exception as e:
                st.error(f"Error while generating forecast: {e}")
