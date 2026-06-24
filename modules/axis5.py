import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#1.
#Custom error used for any forecasting problem that needs to be shown to the user
class ForecastError(Exception):
    pass


#2.
#Checks that all required inputs are present and valid before forecasting starts, so the app never crashes
def _check_inputs(model, validation_passed, transformations_metadata, time_index, h):

    if model is None:
        raise ForecastError(
            "No fitted model available. Please complete Tab 4 "
            "(Model Identification & Selection) first."
        )

    if not validation_passed:
        raise ForecastError(
            "MODEL IS INADEQUATE, forecasting is disabled. "
            "Return to Tab 5 (Model Validation) and fix the model "
            "before generating forecasts."
        )

    required_keys = ["ar_coeffs", "ar_lags", "ma_coeffs", "ma_lags", "sigma2"]
    missing = [k for k in required_keys if k not in model]
    if missing:
        raise ForecastError(
            f"Fitted model is missing required field(s): {missing}. "
            "Re-run model fitting in Tab 4."
        )

    if transformations_metadata is None:
        raise ForecastError(
            "Missing transformation metadata from Axis 1 "
            "(d, D, s, boxcox_lambda). Re-run Tab 2 (Transform to Stationarity)."
        )

    required_meta = ["d", "D", "s"]
    missing_meta = [k for k in required_meta if k not in transformations_metadata]
    if missing_meta:
        raise ForecastError(
            f"Transformation metadata is missing field(s): {missing_meta}."
        )

    if time_index is None or len(time_index) == 0:
        raise ForecastError("Missing or empty time index from the original series.")

    if not isinstance(h, (int, np.integer)) or h <= 0:
        raise ForecastError(
            f"Forecast horizon must be a positive integer (got: {h})."
        )

    if h > 500:
        raise ForecastError(
            "Forecast horizon is unreasonably large (max 500 steps). "
            "Please choose a smaller horizon."
        )


#3.
#Computes the psi-weights of the MA(infinity) representation of an ARMA process
#These weights are needed to work out how much forecast uncertainty grows at each step ahead
def compute_psi_weights(ar_coeffs, ar_lags, ma_coeffs, ma_lags, n_weights):
    #psi[0] is always 1, and each later psi value is the matching MA term plus a sum
    #of AR terms multiplied by earlier psi values
    #Seasonal lags are placed at their real lag position, so this also works for SARIMA models

    max_ar_lag = max(ar_lags) if ar_lags else 0
    max_ma_lag = max(ma_lags) if ma_lags else 0

    phi = np.zeros(max_ar_lag + 1)
    theta = np.zeros(max_ma_lag + 1)

    for coef, lag in zip(ar_coeffs, ar_lags):
        phi[lag] = coef

    for coef, lag in zip(ma_coeffs, ma_lags):
        theta[lag] = coef

    psi = np.zeros(n_weights)
    psi[0] = 1.0

    for j in range(1, n_weights):
        theta_j = theta[j] if j <= max_ma_lag else 0.0

        ar_sum = 0.0
        max_k = min(max_ar_lag, j)
        for k in range(1, max_k + 1):
            ar_sum += phi[k] * psi[j - k]

        psi[j] = theta_j + ar_sum

    return psi


#4.
#Computes the prediction error variance at horizon h, using the psi-weights from step 3
def prediction_error_variance(psi_weights, sigma2, h):
    return float(sigma2 * np.sum(psi_weights[:h] ** 2))


#5.
#Undoes the differencing steps so forecasts go back to the Box-Cox scale
#This mirrors Axis 1's difference_series() function but runs in reverse order:
#first undo the seasonal differencing, then undo the regular differencing
def invert_differencing(forecast_diff, boxcox_history, d, D, s):

    boxcox_history = np.asarray(boxcox_history, dtype=float)
    fc = np.asarray(forecast_diff, dtype=float)

    #Step 1: rebuild every in between regular differencing level, used as an anchor below
    intermediate_levels = [boxcox_history.copy()]
    for _ in range(d):
        intermediate_levels.append(np.diff(intermediate_levels[-1]))
    reg_diffed_history = intermediate_levels[d]

    #Step 2: undo seasonal differencing D times
    seasonal_levels = [reg_diffed_history.copy()]
    for _ in range(D):
        prev = seasonal_levels[-1]
        seasonal_levels.append(prev[s:] - prev[:-s])

    fc_level = fc.copy()
    for k in range(D - 1, -1, -1):
        anchor = seasonal_levels[k]
        rebuilt = np.zeros(len(fc_level))
        extended_anchor = np.concatenate([anchor, np.zeros(len(fc_level))])
        for i in range(len(fc_level)):
            rebuilt[i] = fc_level[i] + extended_anchor[len(anchor) - s + i]
            extended_anchor[len(anchor) + i] = rebuilt[i]
        fc_level = rebuilt

    #Step 3: undo regular differencing d times
    fc_level2 = fc_level.copy()
    for k in range(d - 1, -1, -1):
        last_value = intermediate_levels[k][-1]
        fc_level2 = np.cumsum(fc_level2) + last_value

    return fc_level2


#6.
#Undoes the Box-Cox transformation so values return to the original scale
def invert_boxcox(values, lam):
    #X = (lambda * Y + 1)^(1/lambda) when lambda is not 0, otherwise X = exp(Y)
    #Any value that would give a negative base is clipped to a tiny positive number to avoid errors

    values = np.asarray(values, dtype=float)
    if abs(lam) < 1e-8:
        return np.exp(values)

    base = lam * values + 1.0
    base = np.where(base > 1e-8, base, 1e-8)
    return np.power(base, 1.0 / lam)


#7.
#Main function of Axis 5
#Takes the fitted model from Axis 3, checks everything is ready, builds the point forecast
#and prediction intervals, undoes the Axis 1 transformations, and returns the full forecast table
#plus a plain language explanation of the forecast shape
def generate_forecast(model, validation_passed, transformations_metadata,
                      time_index, original_series=None, boxcox_series=None, h=12):

    #model: dictionary with the fitted SARIMAX object and its AR/MA coefficients, from Axis 3
    #validation_passed: True/False flag from Axis 4, forecasting is blocked if False
    #transformations_metadata: dictionary with d, D, s, boxcox_lambda, from Axis 1
    #time_index: dates of the original series, used to build the future dates
    #original_series: series before any transformation, used to plot history
    #boxcox_series: the Box-Cox series before differencing, needed to undo differencing
    #h: number of steps ahead to forecast

    #Guard rails so the app never crashes
    _check_inputs(model, validation_passed, transformations_metadata, time_index, h)

    try:
        d = int(transformations_metadata.get("d", 0))
        D = int(transformations_metadata.get("D", 0))
        s = int(transformations_metadata.get("s", 1))
        lam = transformations_metadata.get("boxcox_lambda", 1.0)
        lam = float(lam) if lam is not None else 1.0
    except (TypeError, ValueError) as e:
        raise ForecastError(f"Invalid transformation metadata: {e}")

    ar_coeffs = list(model.get("ar_coeffs", []))
    ar_lags = list(model.get("ar_lags", []))
    ma_coeffs = list(model.get("ma_coeffs", []))
    ma_lags = list(model.get("ma_lags", []))
    sigma2 = float(model.get("sigma2", np.nan))

    if not np.isfinite(sigma2) or sigma2 < 0:
        raise ForecastError("Model sigma2 is missing or invalid; cannot compute intervals.")

    #Point forecasts on the stationary scale come straight from the fitted model
    fitted = model.get("fit", None)
    if fitted is not None and hasattr(fitted, "get_forecast"):
        try:
            fc_obj = fitted.get_forecast(steps=h)
            point_forecast_stationary = np.asarray(fc_obj.predicted_mean, dtype=float)
        except Exception as e:
            raise ForecastError(f"The fitted model failed to produce a forecast: {e}")
    else:
        raise ForecastError(
            "Fitted model object ('fit') is missing or does not support forecasting."
        )

    #Psi-weights, computed manually with the function from step 3
    psi_weights = compute_psi_weights(ar_coeffs, ar_lags, ma_coeffs, ma_lags, n_weights=h)

    #Prediction error variance grows with the horizon, computed step by step
    sigma2_h = np.array([prediction_error_variance(psi_weights, sigma2, k)
                        for k in range(1, h + 1)])
    sigma_h = np.sqrt(sigma2_h)

    #Prediction intervals on the stationary scale, using normal distribution z-scores
    z_levels = {"50": 0.674, "80": 1.282, "95": 1.96}
    intervals_stationary = {}
    for label, z in z_levels.items():
        intervals_stationary[label] = {
            "lower": point_forecast_stationary - z * sigma_h,
            "upper": point_forecast_stationary + z * sigma_h,
        }

    #Back transformation: undo differencing first, then undo Box-Cox
    needs_diff_inversion = (d > 0 or D > 0)
    needs_boxcox_inversion = abs(lam - 1.0) > 1e-8

    if needs_diff_inversion and boxcox_series is None:
        raise ForecastError(
            "Differencing was applied (d>0 or D>0) but the pre-differencing "
            "Box-Cox-scale series was not provided; cannot back-transform."
        )

    def back_transform(values_stationary):
        out = values_stationary
        if needs_diff_inversion:
            out = invert_differencing(out, np.asarray(boxcox_series, dtype=float), d, D, s)
        if needs_boxcox_inversion:
            out = invert_boxcox(out, lam)
        return out

    if needs_diff_inversion or needs_boxcox_inversion:
        scale = "original"
        point_forecast = back_transform(point_forecast_stationary)
        intervals = {}
        for label in z_levels:
            intervals[label] = {
                "lower": back_transform(intervals_stationary[label]["lower"]),
                "upper": back_transform(intervals_stationary[label]["upper"]),
            }
        #Lower and upper can flip after a nonlinear back-transform at long horizons,
        #so sort them just in case
        for label in intervals:
            lo, hi = intervals[label]["lower"], intervals[label]["upper"]
            lo2 = np.minimum(lo, hi)
            hi2 = np.maximum(lo, hi)
            intervals[label]["lower"], intervals[label]["upper"] = lo2, hi2
    else:
        scale = "transformed"
        point_forecast = point_forecast_stationary
        intervals = intervals_stationary

    #Build the future dates for the forecast table
    future_index = _build_future_index(time_index, h)

    #Put everything into one forecast table
    forecast_table = pd.DataFrame({
        "Step": np.arange(1, h + 1),
        "Date": future_index,
        "Forecast": point_forecast,
        "Lower 50%": intervals["50"]["lower"],
        "Upper 50%": intervals["50"]["upper"],
        "Lower 80%": intervals["80"]["lower"],
        "Upper 80%": intervals["80"]["upper"],
        "Lower 95%": intervals["95"]["lower"],
        "Upper 95%": intervals["95"]["upper"],
    })

    #Build the plain language explanation of why the forecast looks this way
    spectral_insight = build_spectral_insight(
        model=model, d=d, D=D, s=s, ar_coeffs=ar_coeffs, ar_lags=ar_lags
    )

    return {
        "forecast_table": forecast_table,
        "point_forecast": point_forecast,
        "intervals": intervals,
        "psi_weights": psi_weights,
        "sigma2_h": sigma2_h,
        "scale": scale,
        "spectral_insight": spectral_insight,
        "metadata_used": {"d": d, "D": D, "s": s, "boxcox_lambda": lam},
        "future_index": future_index,
    }


#8.
#Builds the future dates for the forecast by extending the time index by h steps,
#using whatever frequency can be detected from the existing dates
def _build_future_index(time_index, h):
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Index(time_index)))
    if len(idx) >= 2:
        freq = pd.infer_freq(idx)
    else:
        freq = None

    if freq is not None:
        future = pd.date_range(start=idx[-1], periods=h + 1, freq=freq)[1:]
    else:
        #If no frequency can be detected, fall back to the average spacing of the existing dates
        if len(idx) >= 2:
            step = (idx[-1] - idx[0]) / (len(idx) - 1)
        else:
            step = pd.Timedelta(days=1)
        future = pd.DatetimeIndex([idx[-1] + step * (i + 1) for i in range(h)])

    return future


#9.
#Builds a plain language explanation of why the forecast looks the way it does,
#based on the model structure and any cycles already found by Axis 2
def build_spectral_insight(model, d, D, s, ar_coeffs, ar_lags, spectral_peaks=None):

    lines = ["WHY DO THESE FORECASTS LOOK THE WAY THEY DO?", ""]

    if d == 0 and D == 0:
        lines.append(
            "This is a stationary ARMA model: its spectral density is "
            "continuous and bounded over the whole frequency range, so the "
            "process has a well-defined long-run mean."
        )
        lines.append(
            "Forecasts therefore revert geometrically toward the process "
            "mean as the horizon grows. The speed of reversion depends on "
            "the largest AR root: roots close to 1 mean slow, persistent "
            "reversion, while roots near 0 mean fast convergence to the mean."
        )
    else:
        lines.append(
            f"This model includes differencing (d={d}, D={D}), so its spectral "
            "density grows without bound as frequency approaches zero. The "
            "process is not mean-reverting in levels."
        )
        if d >= 1:
            lines.append(
                f"With d={d}, the point forecast function follows a polynomial "
                f"trend of degree {max(d - 1, 0)} as the horizon grows "
                "(d=1 gives a flat forecast equal to the last observed level, "
                "similar to a random walk forecast)."
            )
        lines.append(
            "Because of this unit root, the prediction error variance grows "
            "without bound as the horizon increases, which is why the fan "
            "chart widens noticeably at longer horizons rather than flattening."
        )

    if D > 0:
        lines.append(
            f"Seasonal differencing (D={D}, period s={s}) has removed the "
            f"deterministic seasonal spectral peak at period {s}; any "
            "remaining seasonal AR/MA terms in the fitted model will bring "
            f"back a repeating oscillation with period {s} into the forecast."
        )

    #Check if the AR(2) part has complex roots, since that causes cyclical forecasts
    if len(ar_coeffs) >= 2 and 1 in ar_lags and 2 in ar_lags:
        phi1 = ar_coeffs[ar_lags.index(1)]
        phi2 = ar_coeffs[ar_lags.index(2)]
        discriminant = phi1 ** 2 + 4 * phi2
        if discriminant < 0:
            r = np.sqrt(-phi2)
            cos_lambda0 = phi1 / (2 * r) if r > 1e-8 else 0.0
            cos_lambda0 = np.clip(cos_lambda0, -1.0, 1.0)
            lambda0 = np.arccos(cos_lambda0)
            period0 = 2 * np.pi / lambda0 if lambda0 > 1e-8 else np.inf
            lines.append(
                f"The AR(2) component has complex conjugate roots (modulus "
                f"r={r:.3f}), which produces a spectral peak near period "
                f"={period0:.2f}. This is the mechanism behind persistent "
                "quasi-periodic oscillations in the forecast function, so the "
                "forecasts will show a damped cyclical pattern at that period "
                "rather than a steady move toward the mean."
            )

    if spectral_peaks:
        lines.append("")
        lines.append("Detected frequency-domain features (from Axis 2):")
        for peak in spectral_peaks:
            period = peak.get("period")
            freq = peak.get("frequency")
            lines.append(f"  Period = {period}, frequency = {freq} cycles/unit.")
        lines.append(
            "These detected cycles are the practical counterpart of the "
            "oscillatory behavior described above: a validated model should "
            "reproduce these peaks in its theoretical spectrum (Axis 3) and "
            "echo them as cyclical structure in the forecast function."
        )

    return "\n".join(lines)


#10.
#Plots the fan chart: recent history, the point forecast, and nested 50/80/95 percent prediction intervals
def plot_fan_chart(forecast_results, history, history_index, n_history=40, save_path=None):

    history = np.asarray(history, dtype=float)
    hist_idx = pd.DatetimeIndex(pd.to_datetime(pd.Index(history_index)))

    n_show = min(n_history, len(history))
    hist_tail = history[-n_show:]
    hist_tail_idx = hist_idx[-n_show:]

    future_idx = forecast_results["future_index"]
    point = forecast_results["point_forecast"]
    intervals = forecast_results["intervals"]
    scale = forecast_results["scale"]

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor("#1a1d23")
    ax.set_facecolor("#22262f")
    for sp_ in ax.spines.values():
        sp_.set_edgecolor("#2c3140")
    ax.tick_params(colors="#ecf0f1", labelsize=9)
    ax.xaxis.label.set_color("#aaa")
    ax.yaxis.label.set_color("#aaa")
    ax.title.set_color("#ecf0f1")
    ax.grid(True, color="#2c3140", linewidth=0.5, alpha=0.6)

    #Historical data
    ax.plot(hist_tail_idx, hist_tail, color="#3498db", linewidth=1.4,
            label="Historical data")

    #Small bridge line connecting the last observation to the first forecast point
    bridge_x = [hist_tail_idx[-1], future_idx[0]]
    bridge_y = [hist_tail[-1], point[0]]
    ax.plot(bridge_x, bridge_y, color="#f39c12", linewidth=1.4, linestyle=":")

    #Nested fan bands, the widest one (95%) is drawn first so narrower bands sit on top
    fan_colors = {"95": "#9b59b6", "80": "#e67e22", "50": "#e74c3c"}
    fan_alphas = {"95": 0.18, "80": 0.28, "50": 0.40}
    for label in ["95", "80", "50"]:
        ax.fill_between(
            future_idx,
            intervals[label]["lower"],
            intervals[label]["upper"],
            color=fan_colors[label],
            alpha=fan_alphas[label],
            label=f"{label}% PI",
            zorder=2,
        )

    #Point forecast line
    ax.plot(future_idx, point, color="#f39c12", linewidth=2.0,
            label="Point forecast", zorder=3)
    ax.axvline(hist_tail_idx[-1], color="#888", linewidth=0.9, linestyle="--",
               alpha=0.7)

    ax.set_title(
        f"Axis 5 Forecast Fan Chart (scale: {scale})",
        fontsize=13, fontweight="bold", pad=10
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8, loc="upper left", facecolor="#22262f",
              edgecolor="#2c3140", labelcolor="#ecf0f1")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#1a1d23")

    return fig


#11.
#Exports the forecast table to a CSV file
def export_forecast_table_csv(forecast_table, save_path="forecast_table.csv"):
    try:
        forecast_table.to_csv(save_path, index=False)
    except OSError as e:
        raise ForecastError(f"Could not write forecast table to '{save_path}': {e}")
    return save_path


#12.
#Exports the fan chart figure to a PNG or PDF file
def export_fan_chart(fig, save_path="fan_chart.png"):
    try:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#1a1d23")
    except OSError as e:
        raise ForecastError(f"Could not write fan chart to '{save_path}': {e}")
    return save_path


#13.
#Quick test that runs the whole Axis 5 pipeline on a simulated seasonal series,
#using the same style of transformations and fitted model that Axis 1 and Axis 3 would produce
if __name__ == "__main__":
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    np.random.seed(0)

    #Simulate a seasonal, Box-Cox transformed, once differenced series
    n = 144
    s = 12
    t = np.arange(n)
    trend = 0.015 * t
    season = 0.4 * np.sin(2 * np.pi * t / s)
    noise = np.random.normal(0, 0.05, n)
    log_level = 4.5 + trend + season + noise
    original_series = np.exp(log_level)
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")

    #Axis 1 style transformations
    from scipy.stats import boxcox
    bc_values, lam = boxcox(original_series)
    boxcox_series = bc_values

    d, D = 1, 1
    diff1 = np.diff(boxcox_series)
    stationary = diff1[s:] - diff1[:-s]

    metadata = {"d": d, "D": D, "s": s, "boxcox_lambda": lam}

    #Axis 3 style fit, simulating an Axis 3 fitted model
    fit = SARIMAX(stationary, order=(1, 0, 0),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)

    ar_coeffs, ar_lags, ma_coeffs, ma_lags, sigma2 = [], [], [], [], np.nan
    for name, coef in zip(fit.param_names, fit.params):
        if name.startswith("ar.L"):
            ar_lags.append(int(name.split("ar.L")[1])); ar_coeffs.append(coef)
        elif name.startswith("ma.L"):
            ma_lags.append(int(name.split("ma.L")[1])); ma_coeffs.append(coef)
        elif name == "sigma2":
            sigma2 = coef

    model = {
        "fit": fit,
        "ar_coeffs": ar_coeffs, "ar_lags": ar_lags,
        "ma_coeffs": ma_coeffs, "ma_lags": ma_lags,
        "sigma2": sigma2,
        "p": 1, "q": 0, "P": 0, "Q": 0, "s": s,
    }

    #Axis 5: what the forecasting tab does once validation has passed
    results = generate_forecast(
        model=model,
        validation_passed=True,
        transformations_metadata=metadata,
        time_index=dates,
        original_series=original_series,
        boxcox_series=boxcox_series,
        h=12,
    )

    print(f"Scale of returned forecasts: {results['scale']}")
    print("\nForecast table:")
    print(results["forecast_table"].to_string(index=False))

    print("\n" + results["spectral_insight"])

    fig = plot_fan_chart(results, history=original_series, history_index=dates,
                         n_history=36, save_path="axis5_fan_chart.png")
    print("\nFan chart saved to axis5_fan_chart.png")

    export_forecast_table_csv(results["forecast_table"], save_path="axis5_forecast_table.csv")
    print("Forecast table exported to axis5_forecast_table.csv")

    #What happens if validation had failed
    try:
        generate_forecast(model, False, metadata, dates, original_series,
                          boxcox_series, h=12)
    except ForecastError as e:
        print(f"\nForecasting correctly refused when validation_passed=False:\n  {e}")
