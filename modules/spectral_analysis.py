import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import periodogram, welch, find_peaks
from scipy.stats import chi2


def prepare_numeric_series(data):
    if isinstance(data, pd.DataFrame):
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) == 0:
            raise ValueError("No numeric column found for spectral analysis.")
        series = data[numeric_cols[0]]
    else:
        series = pd.Series(data)

    series = pd.to_numeric(series, errors="coerce").dropna()
    return series


def apply_taper(x, taper_type="None", cosine_prop=0.10):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)

    if taper_type == "None":
        taper = np.ones(n)
    elif taper_type == "Hann":
        taper = np.hanning(n)
    elif taper_type == "Hamming":
        taper = np.hamming(n)
    elif taper_type == "Cosine Bell":
        taper = np.ones(n)
        p = max(1, int(cosine_prop * n))
        for t in range(p):
            taper[t] = 0.5 * (1 - np.cos(np.pi * (t + 1) / p))
            taper[n - t - 1] = 0.5 * (1 - np.cos(np.pi * (t + 1) / p))
    else:
        taper = np.ones(n)

    return x * taper


def raw_periodogram(x, taper_type="None"):
    x_tapered = apply_taper(x, taper_type=taper_type)
    frequencies, power = periodogram(x_tapered, scaling="density")
    return frequencies, power


def sample_autocovariance(x, max_lag):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)

    autocov = []
    for h in range(max_lag + 1):
        value = np.sum(x[:n - h] * x[h:]) / n
        autocov.append(value)

    return np.array(autocov)


def lag_window_weights(M, window_name):
    h = np.arange(0, M + 1)
    x = h / M

    if window_name == "Daniell":
        weights = np.ones(M + 1)

    elif window_name == "Bartlett":
        weights = 1 - x

    elif window_name == "Parzen":
        weights = np.zeros(M + 1)

        mask1 = x <= 0.5
        weights[mask1] = 1 - 6 * x[mask1] ** 2 + 6 * x[mask1] ** 3

        mask2 = (x > 0.5) & (x <= 1)
        weights[mask2] = 2 * (1 - x[mask2]) ** 3

    else:
        weights = np.ones(M + 1)

    return weights


def lag_window_spectrum(x, M=12, window_name="Bartlett", n_freq=256):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)

    M = int(M)
    M = max(1, min(M, len(x) - 2))

    gamma = sample_autocovariance(x, M)
    weights = lag_window_weights(M, window_name)

    frequencies = np.linspace(0, 0.5, n_freq)
    lambdas = 2 * np.pi * frequencies

    spectrum = []

    for lam in lambdas:
        value = gamma[0]

        for h in range(1, M + 1):
            value += 2 * weights[h] * gamma[h] * np.cos(h * lam)

        value = value / (2 * np.pi)
        spectrum.append(max(value, 0))

    spectrum = np.array(spectrum)

    equivalent_df = max(2, int(2 * M))

    lower = equivalent_df * spectrum / chi2.ppf(0.975, equivalent_df)
    upper = equivalent_df * spectrum / chi2.ppf(0.025, equivalent_df)

    return frequencies, spectrum, lower, upper, equivalent_df


def welch_spectrum(x, nperseg=32):
    x = np.asarray(x, dtype=float)
    nperseg = max(4, min(int(nperseg), len(x)))
    frequencies, power = welch(x - np.mean(x), nperseg=nperseg, scaling="density")
    return frequencies, power


def detect_dominant_peaks(frequencies, spectrum, min_prominence_ratio=0.10, max_peaks=8):
    frequencies = np.asarray(frequencies)
    spectrum = np.asarray(spectrum)

    valid = frequencies > 0
    f = frequencies[valid]
    s = spectrum[valid]

    if len(s) < 3:
        return pd.DataFrame(columns=["Rank", "Frequency", "Period", "Spectral_Power"])

    prominence = min_prominence_ratio * np.max(s)
    peaks, _ = find_peaks(s, prominence=prominence)

    if len(peaks) == 0:
        return pd.DataFrame(columns=["Rank", "Frequency", "Period", "Spectral_Power"])

    peak_freqs = f[peaks]
    peak_powers = s[peaks]
    periods = 1 / peak_freqs

    table = pd.DataFrame({
        "Frequency": peak_freqs,
        "Period": periods,
        "Spectral_Power": peak_powers
    })

    table = table.sort_values("Spectral_Power", ascending=False).head(max_peaks)
    table = table.reset_index(drop=True)
    table.insert(0, "Rank", table.index + 1)

    return table


def build_axis_values(frequencies, power, x_axis_mode):
    frequencies = np.asarray(frequencies)
    power = np.asarray(power)

    if x_axis_mode == "Frequency":
        return frequencies, power, "Frequency"

    valid = frequencies > 0
    periods = 1 / frequencies[valid]
    p_power = power[valid]

    order = np.argsort(periods)
    return periods[order], p_power[order], "Period"


def interpret_peaks(peaks_table):
    if peaks_table is None or len(peaks_table) == 0:
        return (
            "No dominant cycle was detected. The series may not contain a strong periodic component, "
            "or the smoothing bandwidth may need adjustment."
        )

    top = peaks_table.iloc[0]

    text = (
        f"The strongest spectral peak is located at frequency {top['Frequency']:.4f}, "
        f"which corresponds to an approximate period of {top['Period']:.2f} observations. "
        f"This suggests a repeating cycle in the stationary time series. "
        f"Axis 3 should try to capture this cycle using seasonal terms or AR components."
    )

    if len(peaks_table) > 1:
        second = peaks_table.iloc[1]
        text += f" A secondary cycle is detected at period {second['Period']:.2f} observations."

    return text


def plot_raw_periodogram(frequencies, power, x_axis_mode="Frequency"):
    x, y, xlabel = build_axis_values(frequencies, power, x_axis_mode)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x, y)
    ax.set_title("Raw Periodogram")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Spectral Density")
    ax.grid(True)

    fig.tight_layout()
    return fig


def plot_welch_comparison(raw_f, raw_p, welch_f, welch_p, x_axis_mode="Frequency"):
    x1, y1, xlabel = build_axis_values(raw_f, raw_p, x_axis_mode)
    x2, y2, _ = build_axis_values(welch_f, welch_p, x_axis_mode)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x1, y1, alpha=0.35, label="Raw Periodogram")
    ax.plot(x2, y2, linewidth=2, label="Welch Smoothed Spectrum")
    ax.set_title("Raw Periodogram vs Welch Smoothed Spectrum")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Spectral Density")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    return fig


def plot_lag_window_spectrum(frequencies, spectrum, lower, upper, x_axis_mode="Frequency"):
    x, y, xlabel = build_axis_values(frequencies, spectrum, x_axis_mode)
    _, low, _ = build_axis_values(frequencies, lower, x_axis_mode)
    _, up, _ = build_axis_values(frequencies, upper, x_axis_mode)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, y, label="Lag-window Smoothed Spectrum")
    ax.fill_between(x, low, up, alpha=0.25, label="95% Confidence Band")
    ax.set_title("Lag-window Smoothed Spectral Estimator with 95% Confidence Band")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Spectral Density")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    return fig


def plot_detected_peaks(frequencies, spectrum, peaks_table, x_axis_mode="Frequency"):
    x, y, xlabel = build_axis_values(frequencies, spectrum, x_axis_mode)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, y, label="Smoothed Spectrum")

    if peaks_table is not None and len(peaks_table) > 0:
        if x_axis_mode == "Frequency":
            peak_x = peaks_table["Frequency"].values
        else:
            peak_x = peaks_table["Period"].values

        peak_y = peaks_table["Spectral_Power"].values
        ax.scatter(peak_x, peak_y, s=60, label="Detected Peaks")

    ax.set_title("Detected Dominant Spectral Peaks")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Spectral Density")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    return fig