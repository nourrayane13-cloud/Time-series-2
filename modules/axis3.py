import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX


#1.
#Loads the stationary series output from Axis 1
def load_stationary_series(csv_path, time_col_index=0, value_col_index=1):
    df = pd.read_csv(csv_path)
    series = df.iloc[:, value_col_index]
    return series


#2.
#Loads transformation metadata (d, D, s, boxcox_lambda) saved by Axis 1
def load_metadata(csv_path="metadata.csv"):
    meta = pd.read_csv(csv_path)
    return {
        'd': meta['d'].iloc[0],
        'D': meta['D'].iloc[0],
        's': meta['s'].iloc[0],
        'boxcox_lambda': meta['boxcox_lambda'].iloc[0] if 'boxcox_lambda' in meta.columns else 1.0
        #lambda = 1 is when no transformation is applied
    }


# ------------------------------------------------------------------
# Small internal helpers
# ------------------------------------------------------------------

def _clean_numeric_series(series):
    """Convert input to a numeric pandas Series and remove NaN/inf values."""
    series = pd.Series(series).copy()
    series = pd.to_numeric(series, errors="coerce")
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    return series


def _detect_cutoff_lag(values, bound, max_candidate, user_max):
    """
    Detect an approximate Box-Jenkins cutoff lag.

    We choose the first small lag k such that lag k is significant and all
    later lags, inside the inspected window, are insignificant. This is
    intentionally stricter than counting all significant lags, because late
    random spikes in simulated data should not become AR/MA orders.
    """
    m = min(max_candidate, len(values) - 1)
    max_order = min(max(1, int(user_max)), m)
    sig = np.abs(np.asarray(values[1:m + 1], dtype=float)) > bound

    for k in range(1, max_order + 1):
        if not sig[k - 1]:
            continue

        # For AR(p)/MA(q), the defining feature is that the relevant
        # correlation becomes insignificant after p or q.
        tail_sig = sig[k:]
        if tail_sig.sum() == 0:
            return k

    return 0


def _last_early_significant_lag(values, bound, max_candidate):
    """Return the last significant lag in the inspected early window."""
    m = min(max_candidate, len(values) - 1)
    sig_lags = [lag for lag in range(1, m + 1) if abs(values[lag]) > bound]
    return sig_lags[-1] if sig_lags else 0


def _looks_persistent(values, bound, max_candidate):
    """True if significant correlations persist through the inspected window."""
    m = min(max_candidate, len(values) - 1)
    sig = np.abs(np.asarray(values[1:m + 1], dtype=float)) > bound
    if len(sig) == 0:
        return False
    # Persistent means many significant bars or significance near the end.
    return sig.sum() >= max(3, m // 3) or sig[-1]


def _make_polynomial(param_by_lag, sign):
    """
    Build a polynomial dictionary.
    sign = -1 for AR factors: 1 - phi_1 B - ...
    sign = +1 for MA factors: 1 + theta_1 B + ...
    """
    poly = {0: 1.0}
    for lag, coef in param_by_lag.items():
        poly[int(lag)] = poly.get(int(lag), 0.0) + sign * float(coef)
    return poly


def _multiply_polynomials(poly_a, poly_b):
    """Multiply two polynomials stored as {lag: coefficient}."""
    out = {}
    for lag_a, coef_a in poly_a.items():
        for lag_b, coef_b in poly_b.items():
            lag = int(lag_a) + int(lag_b)
            out[lag] = out.get(lag, 0.0) + float(coef_a) * float(coef_b)
    return out


#3.
#Computes ACF and PACF values with 95% significance bounds
def compute_acf_pacf(series, max_lags=40):
    series = _clean_numeric_series(series)
    n = len(series)

    if n < 5:
        raise ValueError("Series is too short to compute ACF/PACF reliably.")

    nlags = int(min(max_lags, n // 2 - 1))
    nlags = max(1, nlags)
    bound = 1.96 / (n ** 0.5)

    acf_vals = acf(series, nlags=nlags, fft=True)
    #uses Fast Fourier Transform for computation

    pacf_vals = pacf(series, nlags=nlags, method="yw")
    #uses Yule-Walker equations

    return acf_vals, pacf_vals, bound, nlags


#4.
#Plots the ACF and PACF diagnostic pair chart
def plot_acf_pacf(acf_vals, pacf_vals, bound, n_obs, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    # ACF
    lags = range(len(acf_vals))
    ax1.bar(lags, acf_vals, width=0.4, color='steelblue')
    ax1.axhline(bound, color='red', linestyle='--', label='±1.96/√n')
    ax1.axhline(-bound, color='red', linestyle='--')
    ax1.axhline(0, color='black', linewidth=0.8)
    ax1.set_xlabel('Lag')
    ax1.set_ylabel('ACF')
    ax1.set_title('Sample Autocorrelation Function')
    ax1.legend()

    #PACF (skip lag 0)
    lags_pacf = range(1, len(pacf_vals))
    ax2.bar(lags_pacf, pacf_vals[1:], width=0.4, color='hotpink')
    ax2.axhline(bound, color='red', linestyle='--', label='±1.96/√n')
    ax2.axhline(-bound, color='red', linestyle='--')
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_xlabel('Lag')
    ax2.set_ylabel('PACF')
    ax2.set_title('Sample Partial Autocorrelation Function')
    ax2.legend()

    plt.suptitle(f"Diagnostic Pair Plot (n={n_obs}, bound=±{bound:.3f})")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)

    # Important for Streamlit: your GUI does fig = plot_acf_pacf(...); st.pyplot(fig)
    return fig


#5.
#Suggests ARIMA orders (p, q) by reading ACF/PACF patterns using Box-Jenkins rules
def suggest_orders_from_acf_pacf(acf_vals, pacf_vals, bound, p_max_user, q_max_user):
    max_lag = len(acf_vals) - 1

    # Do not read too far into the ACF/PACF for automatic p/q selection.
    # Late significant spikes are common sampling noise, especially in simulations.
    max_candidate = min(max_lag, max(10, int(p_max_user), int(q_max_user)))
    max_candidate = min(max_candidate, 20)

    p_cut = _detect_cutoff_lag(pacf_vals, bound, max_candidate, p_max_user)
    q_cut = _detect_cutoff_lag(acf_vals, bound, max_candidate, q_max_user)

    acf_persistent = _looks_persistent(acf_vals, bound, max_candidate)
    pacf_persistent = _looks_persistent(pacf_vals, bound, max_candidate)

    sig_acf = [i for i in range(1, max_candidate + 1) if abs(acf_vals[i]) > bound]
    sig_pacf = [i for i in range(1, max_candidate + 1) if abs(pacf_vals[i]) > bound]

    warning = ""

    #Rule 4: No significant lags = white noise
    if len(sig_acf) == 0 and len(sig_pacf) == 0:
        p_sug, q_sug = 0, 0
        msg = "No significant ACF/PACF lags → white noise → ARIMA(0,0,0)"

    #Rule 1: ACF cuts off + PACF tails off = MA(q)
    elif q_cut > 0 and p_cut == 0:
        q_sug = min(q_cut, int(q_max_user)) if int(q_max_user) > 0 else q_cut
        p_sug = 0
        if q_cut > int(q_max_user):
            warning = f" (WARNING: detected MA({q_cut}) exceeds your q_max={q_max_user}; increase q_max)"
        msg = (
            f"Pattern detected: ACF significant up to lag {q_cut} then cuts off; "
            f"PACF tails off → Suggest MA({q_cut})"
        )

    #Rule 2: PACF cuts off + ACF tails off = AR(p)
    elif p_cut > 0 and q_cut == 0:
        p_sug = min(p_cut, int(p_max_user)) if int(p_max_user) > 0 else p_cut
        q_sug = 0
        if p_cut > int(p_max_user):
            warning = f" (WARNING: detected AR({p_cut}) exceeds your p_max={p_max_user}; increase p_max)"
        msg = (
            f"Pattern detected: PACF significant up to lag {p_cut} then cuts off; "
            f"ACF tails off → Suggest AR({p_cut})"
        )

    # If both look cut off, finite-sample evidence is ambiguous. Use a small mixed model.
    elif p_cut > 0 and q_cut > 0:
        p_sug = min(p_cut, int(p_max_user)) if int(p_max_user) > 0 else p_cut
        q_sug = min(q_cut, int(q_max_user)) if int(q_max_user) > 0 else q_cut
        msg = (
            f"Both ACF and PACF show short cutoffs in the first {max_candidate} lags → "
            f"possible ARMA({p_sug},{q_sug}); confirm using AICc grid search"
        )

    #Rule 3: Both tail off, neither pure AR nor pure MA fits.
    elif acf_persistent and pacf_persistent:
        p_sug = 1 if int(p_max_user) >= 1 else 0
        q_sug = 1 if int(q_max_user) >= 1 else 0
        msg = (
            "Both ACF and PACF tail off/persist → start with a small ARMA model, "
            f"suggest ARMA({p_sug},{q_sug}); grid search will refine"
        )

    # Fallback: some significant spikes but no clean textbook pattern.
    else:
        p_sug = 1 if int(p_max_user) >= 1 and len(sig_pacf) > 0 else 0
        q_sug = 1 if int(q_max_user) >= 1 and len(sig_acf) > 0 else 0
        msg = (
            "No clean cutoff pattern detected. Significant early spikes exist, "
            f"so start with ARMA({p_sug},{q_sug}) and rely on AICc + residual validation."
        )

    return (p_sug, q_sug), msg + warning


#6.
#Translates a dominant spectral peak frequency from Axis 2 into a model suggestion
def suggest_from_spectral_peak(dominant_freq, s):
    if dominant_freq is None or dominant_freq <= 0:
        return "No significant spectral peak detected."

    period = 1.0 / dominant_freq

    # Seasonal peak? (within 10% of the seasonal period)
    if s is not None and s > 1 and abs(period - s) / s < 0.1:
        return f"Spectral peak near period {s} (seasonal). Try adding seasonal AR/MA terms (increase P_max or Q_max)."

    # Non-seasonal peak → suggest AR(2) with complex roots.
    # dominant_freq is assumed to be in cycles per observation.
    r = 0.9
    phi1 = round(2 * r * np.cos(2 * np.pi * dominant_freq), 4)
    phi2 = round(-r**2, 4)
    return f"Spectral peak at frequency {dominant_freq:.4f} (period ≈ {period:.2f}). Consider AR(2) with φ1 ≈ {phi1}, φ2 ≈ {phi2}."


#7.
#Fits all SARIMA(p,0,q)(P,0,Q)[s] combinations and returns them ranked by AICc
def grid_search_sarima(series, s, p_max, q_max, P_max, Q_max, progress_callback=None):
    """
    Fits all SARIMA(p,0,q)(P,0,Q)[s] combinations and returns them ranked by AICc.

    Parameters
    ----------
    series : pd.Series
        The stationary time series.
    s : int
        Seasonal period. Use s=1 for non-seasonal simulated ARMA data.
    p_max, q_max, P_max, Q_max : int
        Maximum orders to search.
    progress_callback : callable, optional
        Function called with (current, total) to update progress.

    Returns
    -------
    pd.DataFrame
        Top 10 models ranked by AICc.
    """
    series = _clean_numeric_series(series)
    n = len(series)

    if n < 8:
        raise ValueError("Series is too short for SARIMA grid search.")

    p_max = int(p_max)
    q_max = int(q_max)
    P_max = int(P_max)
    Q_max = int(Q_max)
    s = int(s)

    # If s <= 1, seasonal terms are mathematically meaningless.
    if s <= 1:
        P_max = 0
        Q_max = 0
        s = 1

    results = []
    total_models = (p_max + 1) * (q_max + 1) * (P_max + 1) * (Q_max + 1)
    current = 0

    for p in range(p_max + 1):
        for q in range(q_max + 1):
            for P in range(P_max + 1):
                for Q in range(Q_max + 1):
                    current += 1

                    # Report progress
                    if progress_callback is not None:
                        progress_callback(current, total_models)

                    try:
                        seasonal_order = (P, 0, Q, s) if (s > 1 and (P > 0 or Q > 0)) else (0, 0, 0, 0)

                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            model = SARIMAX(
                                series,
                                order=(p, 0, q),
                                seasonal_order=seasonal_order,
                                trend="c",  # allows a non-zero mean stationary series
                                enforce_stationarity=True,
                                enforce_invertibility=True
                            )
                            fit = model.fit(disp=False, maxiter=300)

                        # Skip non-converged fits when the optimizer reports failure.
                        if hasattr(fit, "mle_retvals") and not fit.mle_retvals.get("converged", True):
                            continue

                        k = len(fit.params)  # safer than p + q + P + Q + 1 because trend is estimated
                        aic = fit.aic
                        bic = fit.bic
                        ll = fit.llf

                        if n > k + 1:
                            aicc = aic + (2 * k * (k + 1)) / (n - k - 1)
                        else:
                            aicc = np.inf

                        model_label = f"SARIMA({p},0,{q})({P},0,{Q})[{s}]"

                        results.append({
                            "Model": model_label,
                            "p": p, "q": q, "P": P, "Q": Q, "s": s,
                            "k": k,
                            "AIC": aic, "AICc": aicc, "BIC": bic, "LogLik": ll,
                            "fit": fit
                        })

                    except Exception:
                        # Skip failed models but keep the GUI alive.
                        continue

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df = results_df.sort_values("AICc").reset_index(drop=True)
        results_df = results_df.head(10)
        results_df.insert(0, "Rank", range(1, len(results_df) + 1))
    else:
        results_df = pd.DataFrame(columns=[
            "Rank", "Model", "p", "q", "P", "Q", "s",
            "k", "AIC", "AICc", "BIC", "LogLik", "fit"
        ])

    return results_df


#8.
#Extracts the best model (lowest AICc) from the grid search results
def get_best_model(results_df):
    if results_df is None or len(results_df) == 0:
        raise ValueError("No fitted models available. Run grid search first.")
    best = results_df.iloc[0]
    return best['fit'], best['Model'], int(best['p']), int(best['q']), int(best['P']), int(best['Q']), int(best['s'])


#9.
#Get AR and MA coefficients with their lags and sigma² from a fitted model
def extract_ar_ma_coefficients(fitted_model):
    params = np.asarray(fitted_model.params, dtype=float)
    param_names = list(fitted_model.param_names)

    regular_ar = {}
    seasonal_ar = {}
    regular_ma = {}
    seasonal_ma = {}
    sigma2 = np.nan

    for name, coef in zip(param_names, params):
        # Seasonal AR, e.g. ar.S.L12 or ar.S.L24
        if name.startswith('ar.S.L'):
            seasonal_ar[int(name.split('ar.S.L')[1])] = coef

        # Regular AR, e.g. ar.L1
        elif name.startswith('ar.L'):
            regular_ar[int(name.split('ar.L')[1])] = coef

        # Seasonal MA, e.g. ma.S.L12 or ma.S.L24
        elif name.startswith('ma.S.L'):
            seasonal_ma[int(name.split('ma.S.L')[1])] = coef

        # Regular MA, e.g. ma.L1
        elif name.startswith('ma.L'):
            regular_ma[int(name.split('ma.L')[1])] = coef

        # Noise variance
        elif name == 'sigma2':
            sigma2 = coef

    # Multiplicative SARIMA correction:
    # AR polynomial = regular_AR(B) * seasonal_AR(B)
    # MA polynomial = regular_MA(B) * seasonal_MA(B)
    ar_poly_regular = _make_polynomial(regular_ar, sign=-1)
    ar_poly_seasonal = _make_polynomial(seasonal_ar, sign=-1)
    ar_poly = _multiply_polynomials(ar_poly_regular, ar_poly_seasonal)

    ma_poly_regular = _make_polynomial(regular_ma, sign=+1)
    ma_poly_seasonal = _make_polynomial(seasonal_ma, sign=+1)
    ma_poly = _multiply_polynomials(ma_poly_regular, ma_poly_seasonal)

    # Convert back to the form expected by theoretical_spectrum:
    # AR = 1 - sum(phi_lag exp(-iw lag))
    # MA = 1 + sum(theta_lag exp(-iw lag))
    ar_lags, ar_coeffs = [], []
    for lag in sorted(k for k in ar_poly.keys() if k != 0):
        phi = -ar_poly[lag]
        if abs(phi) > 1e-12:
            ar_lags.append(int(lag))
            ar_coeffs.append(float(phi))

    ma_lags, ma_coeffs = [], []
    for lag in sorted(k for k in ma_poly.keys() if k != 0):
        theta = ma_poly[lag]
        if abs(theta) > 1e-12:
            ma_lags.append(int(lag))
            ma_coeffs.append(float(theta))

    return ar_coeffs, ar_lags, ma_coeffs, ma_lags, sigma2


#10.
#Computes the theoretical spectral density of the fitted SARIMA model
def theoretical_spectrum(ar_coeffs, ar_lags,
                         ma_coeffs, ma_lags,
                         sigma2,
                         n_freqs=500):

    if sigma2 is None or not np.isfinite(sigma2) or sigma2 <= 0:
        sigma2 = 1e-12

    # Angular frequencies from 0 to pi.
    # In cycles/observation this is 0 to 0.5.
    frequencies = np.linspace(0, np.pi, n_freqs)

    spectrum = []

    for w in frequencies:
        # Compute AR part
        AR = 1.0 + 0j
        for phi, lag in zip(ar_coeffs, ar_lags):
            AR = AR - phi * np.exp(-1j * w * lag)

        # Compute MA part
        MA = 1.0 + 0j
        for theta, lag in zip(ma_coeffs, ma_lags):
            MA = MA + theta * np.exp(-1j * w * lag)

        # Spectral density formula
        denom = max(abs(AR) ** 2, 1e-12)
        S = sigma2 * abs(MA) ** 2 / (2 * np.pi * denom)
        spectrum.append(float(np.real(S)))

    # Correct frequency axis: cycles per observation, not normalized 0..1.
    return frequencies / (2 * np.pi), np.array(spectrum)


#11.
#Plots the theoretical spectral density curve of the fitted model
def plot_theoretical_spectrum(freqs, spec, model_name, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs, spec, color='darkred', linewidth=2, label=f'Theoretical spectrum – {model_name}')
    ax.set_xlabel('Frequency (cycles per observation)')
    ax.set_ylabel('Spectral Density')
    ax.set_title('Theoretical Spectral Density of Fitted Model')
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


#12.
#Returns a parameter summary table with estimates, standard errors, t-stats, and p-values
def extract_parameter_summary(fitted_model):
    param_names = list(fitted_model.param_names)
    params = np.asarray(fitted_model.params, dtype=float)
    bse = np.asarray(fitted_model.bse, dtype=float)
    tvalues = np.asarray(fitted_model.tvalues, dtype=float)
    pvalues = np.asarray(fitted_model.pvalues, dtype=float)

    summary_df = pd.DataFrame({
        'Parameter': param_names,
        'Estimate': params,
        'Std Error': bse,
        't-stat': tvalues,
        'p-value': pvalues
    })
    return summary_df


#13.
#Exports all model info and transformation parameters to CSV
def export_model_metadata(meta_axis1, model_name, p, q, P, Q, s,
                          ar_coeffs, ar_lags, ma_coeffs, ma_lags, sigma2,
                          log_lik, aicc, bic, save_path="axis3_model_meta.csv"):

    data = {
        'model_name': model_name,
        'p': p,
        'q': q,
        'd': meta_axis1['d'],
        'P': P,
        'Q': Q,
        'D': meta_axis1['D'],
        's': s,
        'boxcox_lambda': meta_axis1['boxcox_lambda'],
        'ar_coefficients': str(ar_coeffs),
        'ar_lags': str(ar_lags),
        'ma_coefficients': str(ma_coeffs),
        'ma_lags': str(ma_lags),
        'sigma2': sigma2,
        'log_lik': log_lik,
        'aicc': aicc,
        'bic': bic
    }
    pd.DataFrame([data]).to_csv(save_path, index=False)
    print(f"Exported model metadata to {save_path}")


# ------------------------------------------------------------------
# ADF test helper (for Tab 2)
# ------------------------------------------------------------------

def adf_test(series):
    """Perform Augmented Dickey-Fuller test."""
    from statsmodels.tsa.stattools import adfuller
    series = _clean_numeric_series(series)
    result = adfuller(series, autolag='AIC')
    return {
        'statistic': result[0],
        'pvalue': result[1],
        'critical_values': result[4],
        'stationary': result[1] < 0.05
    }
