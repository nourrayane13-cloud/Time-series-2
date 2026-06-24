"""
  AXIS 4 — MODEL AUDITOR: Residual Diagnostics & Validation
  MAIN ENTRY POINT:
    results = validate_model(model)
"""
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
#  1. HELPER: SAMPLE ACF & PACF
def sample_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    n   = len(x)
    xc  = x - x.mean()
    var = np.dot(xc, xc) / n
    acf = np.zeros(max_lag + 1)
    acf[0] = 1.0
    for h in range(1, max_lag + 1):
        if h < n:
            acf[h] = np.dot(xc[:n - h], xc[h:]) / (n * var)
    return acf


def sample_pacf(x: np.ndarray, max_lag: int) -> np.ndarray:

    acf  = sample_acf(x, max_lag)
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0
    if max_lag < 1:
        return pacf

    phi = np.zeros((max_lag + 1, max_lag + 1))
    phi[1, 1] = acf[1]
    pacf[1]   = acf[1]

    for k in range(2, max_lag + 1):
        num = acf[k] - sum(phi[k-1, j] * acf[k - j] for j in range(1, k))
        den = 1.0   - sum(phi[k-1, j] * acf[j]      for j in range(1, k))
        phi[k, k]   = num / den if abs(den) > 1e-12 else 0.0
        for j in range(1, k):
            phi[k, j] = phi[k-1, j] - phi[k, k] * phi[k-1, k - j]
        pacf[k] = phi[k, k]

    return pacf
# TIME TEST
#  2. LJUNG-BOX PORTMANTEAU TEST  (B&D §9.4, Eq. 8)
def ljung_box_test(residuals: np.ndarray, max_lag: int, p: int, q: int) -> dict:

    n       = len(residuals)
    acf_r   = sample_acf(residuals, max_lag)
    lags       = np.arange(1, max_lag + 1)
    statistics = np.zeros(max_lag)
    pvalues    = np.zeros(max_lag)
    running = 0.0
    for i, h in enumerate(lags):
        running       += acf_r[h] ** 2 / (n - h)
        statistics[i]  = n * (n + 2) * running
        df             = max(h - p - q, 1)
        pvalues[i]     = 1.0 - stats.chi2.cdf(statistics[i], df=df)

    return {
        "lags":       lags,
        "statistics": statistics,
        "pvalues":    pvalues,
        "passed":     bool(np.all(pvalues > 0.05)),
        "min_pvalue": float(pvalues.min()),
    }


#  3. JARQUE-BERA NORMALITY TEST  (Eq. 9)
def jarque_bera_test(residuals: np.ndarray) -> dict:

    n  = len(residuals)
    S  = stats.skew(residuals)
    K  = stats.kurtosis(residuals, fisher=False)   # raw kurtosis
    jb = (n / 6.0) * (S ** 2 + (K - 3) ** 2 / 4.0)
    p  = 1.0 - stats.chi2.cdf(jb, df=2)

    return {
        "statistic": float(jb),
        "pvalue":    float(p),
        "skewness":  float(S),
        "kurtosis":  float(K),
        "passed":    bool(p > 0.05),
    }

#FREQUENCY TEST
#  4. CUMULATIVE PERIODOGRAM + KS TEST  (B&D §10.2.2, Eq. 10-11)
def cumulative_periodogram_test(residuals: np.ndarray) -> dict:
    n = len(residuals)
    q = (n - 1) // 2    # number of positive Fourier frequencies
    # Periodogram ordinates I(lambda_j) at lambda_j = 2*pi*j/n, j=1..q
    dft   = np.fft.rfft(residuals - residuals.mean())
    I_all = (np.abs(dft) ** 2) / (2 * np.pi * n)
    I_pos = I_all[1:q + 1]                          # j = 1 .. q
    total = I_pos.sum()
    if total < 1e-12:
        total = 1e-12
    C        = np.cumsum(I_pos) / total              # normalised cum. periodogram
    freqs    = np.arange(1, q + 1) / n              # omega_k = k/n
    ref_line = np.linspace(0, 1, q)                  # expected diagonal
    K05      = 1.358                                  # 95% KS critical value
    half     = K05 / np.sqrt(q)
    lower    = ref_line - half
    upper    = ref_line + half

    max_dev  = float(np.max(np.abs(C - ref_line)))
    passed   = bool(np.all((C >= lower) & (C <= upper)))

    return {
        "freqs":         freqs,
        "C":             C,
        "lower":         lower,
        "upper":         upper,
        "ref_line":      ref_line,
        "passed":        passed,
        "max_deviation": max_dev,
    }

#  5. SMOOTHED SPECTRAL DENSITY OF RESIDUALS  (B&D §10.4, Eq. 4-5)
def smoothed_spectral_density(
    residuals: np.ndarray,
    M: int = 10,
    window: str = "bartlett"
) -> dict:
    n = len(residuals)
    # Standardize / center residuals
    xc = residuals - residuals.mean()
    # Sample autocovariance (biased estimator — Brockwell & Davis convention)
    def gamma_hat(h):
        h = abs(h)

        if h >= n:
            return 0.0

        return np.dot(xc[:n - h], xc[h:]) / n
    # Lag windows
    def lag_weight(u):

        u = abs(u)

        if window.lower() == "bartlett":

            return max(0.0, 1.0 - u)

        elif window.lower() == "parzen":

            if u <= 0.5:
                return 1 - 6*u**2 + 6*u**3

            elif u <= 1.0:
                return 2 * (1 - u)**3

            return 0.0

        elif window.lower() == "daniell":

            return 1.0 if u <= 1.0 else 0.0

        else:
            raise ValueError(
                "window must be: 'bartlett', 'parzen', or 'daniell'"
            )

    # Frequency grid
    N_grid = 256
    lam_grid = np.linspace(0, np.pi, N_grid)
    f_hat = np.zeros(N_grid)
    # Smoothed spectral estimator
    for idx, lam in enumerate(lam_grid):

        total = 0.0 + 0.0j

        for h in range(-M, M + 1):

            if M > 0:
                w_h = lag_weight(h / M)
            else:
                w_h = 1.0

            total += (
                w_h
                * gamma_hat(h)
                * np.exp(-1j * h * lam)
            )

        f_hat[idx] = max(np.real(total) / (2 * np.pi), 0.0)
    # Equivalent degrees of freedom
    if M > 0:

        w_sq = sum(
            lag_weight(h / M) ** 2
            for h in range(-M, M + 1)
        )

    else:
        w_sq = 1.0

    nu = max(2.0, 2 * n / w_sq)
    # 95% confidence interval
    chi2_lo = stats.chi2.ppf(0.025, df=nu)
    chi2_hi = stats.chi2.ppf(0.975, df=nu)
    ci_lower = nu * f_hat / chi2_hi
    ci_upper = nu * f_hat / chi2_lo
    # Convert frequencies to cycles/unit
    freqs_cycles = lam_grid / (2 * np.pi)

    # White-noise reference level
    wn_level = 1.0 / (2 * np.pi)
    violations = (
        (ci_lower > wn_level) |
        (ci_upper < wn_level)
    )
    passed = not np.any(violations)

    violating_freqs = freqs_cycles[violations]
    # Return results
    return {

        "freqs": freqs_cycles,

        "f_hat": f_hat,

        "ci_lower": ci_lower,

        "ci_upper": ci_upper,

        "equiv_df": float(nu),

        "wn_level": wn_level,

        "window": window,

        "M": M,

        # NEW
        "passed": bool(passed),

        "violating_freqs": violating_freqs,

        "n_violations": int(np.sum(violations)),
    }
#  6. DIAGNOSTIC PLOT  (2×3 grid + LB p-values + spectrum)
def plot_diagnostics(results: dict, save_path: str = None) -> plt.Figure:

    res = results["residuals_standardised"]
    n   = len(res)
    bound_95 = 1.96 / np.sqrt(n)

    lb  = results["ljung_box"]
    jb  = results["jarque_bera"]
    cp  = results["cumulative_periodogram"]
    sp  = results["spectral_density"]

    fig = plt.figure(figsize=(16, 14))
    fig.patch.set_facecolor("#1a1d23")
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            hspace=0.46, wspace=0.33,
                            top=0.94, bottom=0.06,
                            left=0.07, right=0.97)

    # ── Helper ─────────────────────────────────────────────────────────────
    def style(ax):
        ax.set_facecolor("#22262f")
        for sp_ in ax.spines.values():
            sp_.set_edgecolor("#2c3140")
        ax.tick_params(colors="#ecf0f1", labelsize=7)
        ax.xaxis.label.set_color("#aaa")
        ax.yaxis.label.set_color("#aaa")
        ax.title.set_color("#ecf0f1")
        ax.grid(True, color="#2c3140", linewidth=0.5, alpha=0.6)

    # ── [0,0] Residuals over time ──────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0]); style(ax)
    ax.plot(res, color="#3498db", linewidth=0.8, alpha=0.85)
    ax.axhline(0,  color="#888", lw=0.8, ls="--")
    ax.axhline(3,  color="#e74c3c", lw=0.7, ls=":", label="±3σ")
    ax.axhline(-3, color="#e74c3c", lw=0.7, ls=":")
    ax.set_title("1. Standardised Residuals", fontsize=10, pad=4)
    ax.set_xlabel("Time Index"); ax.set_ylabel("Z̃ₜ")
    ax.legend(fontsize=7)

    # ── [0,1] ACF of residuals ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1]); style(ax)
    max_lag  = min(40, n // 4)
    acf_vals = sample_acf(res, max_lag)[1:]
    lags_arr = np.arange(1, max_lag + 1)
    colors   = ["#e74c3c" if abs(v) > bound_95 else "#3498db" for v in acf_vals]
    ax.bar(lags_arr, acf_vals, color=colors, alpha=0.8, width=0.6)
    ax.axhline( bound_95, color="#f1c40f", lw=1, ls="--",
                label=f"±1.96/√n = ±{bound_95:.3f}")
    ax.axhline(-bound_95, color="#f1c40f", lw=1, ls="--")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_ylim(-1.1, 1.1)
    ax.set_title("2. ACF of Residuals", fontsize=10, pad=4)
    ax.set_xlabel("Lag"); ax.set_ylabel("ρ̂(h)")
    ax.legend(fontsize=7)

    # ── [0,2] PACF of residuals ────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2]); style(ax)
    pacf_vals = sample_pacf(res, max_lag)[1:]
    colors_p  = ["#e74c3c" if abs(v) > bound_95 else "#9b59b6" for v in pacf_vals]
    ax.bar(lags_arr, pacf_vals, color=colors_p, alpha=0.8, width=0.6)
    ax.axhline( bound_95, color="#f1c40f", lw=1, ls="--")
    ax.axhline(-bound_95, color="#f1c40f", lw=1, ls="--")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_ylim(-1.1, 1.1)
    ax.set_title("3. PACF of Residuals", fontsize=10, pad=4)
    ax.set_xlabel("Lag"); ax.set_ylabel("φ̂ₖₖ")

    # ── [1,0] QQ-Plot ──────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0]); style(ax)
    (osm, osr), (slope, intercept, _) = stats.probplot(res, dist="norm")
    ax.scatter(osm, osr, color="#3498db", s=8, alpha=0.7, zorder=3)
    line_x = np.array([osm[0], osm[-1]])
    ax.plot(line_x, slope * line_x + intercept,
            color="#f39c12", lw=1.5, label="Reference")
    ax.set_title("4. QQ-Plot of Residuals", fontsize=10, pad=4)
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.legend(fontsize=7)

    # ── [1,1] Histogram + KDE + Normal ────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1]); style(ax)
    ax.hist(res, bins=30, density=True, color="#3498db",
            alpha=0.45, edgecolor="#555", label="Residuals")
    x_g = np.linspace(res.min() - 0.5, res.max() + 0.5, 300)
    bw  = 1.06 * res.std(ddof=1) * n ** (-0.2)
    kde = np.array([np.mean(stats.norm.pdf((xi - res) / bw)) / bw for xi in x_g])
    ax.plot(x_g, kde, color="#f39c12", lw=1.8, label="KDE")
    ax.plot(x_g, stats.norm.pdf(x_g), color="#27ae60",
            lw=1.8, ls="--", label="N(0,1)")
    ax.set_title(
        f"5. Histogram  [JB={jb['statistic']:.3f}, p={jb['pvalue']:.3f}]",
        fontsize=9, pad=4)
    ax.set_xlabel("Value"); ax.set_ylabel("Density")
    ax.legend(fontsize=7)

    # ── [1,2] Cumulative Periodogram ───────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2]); style(ax)
    ax.plot(cp["freqs"], cp["ref_line"], color="#888", lw=1, ls="--",
            label="Expected")
    ax.fill_between(cp["freqs"], cp["lower"], cp["upper"],
                    color="#3498db", alpha=0.15)
    ax.plot(cp["freqs"], cp["lower"], color="#3498db", lw=0.8, ls=":")
    ax.plot(cp["freqs"], cp["upper"], color="#3498db", lw=0.8, ls=":")
    cp_color = "#27ae60" if cp["passed"] else "#e74c3c"
    cp_label = "C(ω) — PASS ✔" if cp["passed"] else "C(ω) — FAIL ✘"
    ax.plot(cp["freqs"], cp["C"], color=cp_color, lw=1.5, label=cp_label)
    ax.set_title("6. Cumulative Periodogram (KS Test)", fontsize=10, pad=4)
    ax.set_xlabel("Frequency (cycles/unit)"); ax.set_ylabel("C(ω)")
    ax.legend(fontsize=7)

    # ── [2,0:2] Ljung-Box p-values (spans 2 columns) ──────────────────────
    ax = fig.add_subplot(gs[2, 0:2]); style(ax)
    lb_colors = ["#e74c3c" if p < 0.05 else "#27ae60"
                 for p in lb["pvalues"]]
    ax.bar(lb["lags"], lb["pvalues"], color=lb_colors, alpha=0.8,
           width=0.7, zorder=3)
    ax.axhline(0.05, color="#f39c12", lw=1.5, ls="--",
               label="5% significance level")
    ax.set_ylim(0, min(1.05, lb["pvalues"].max() * 1.3 + 0.1))
    ax.set_title("Ljung-Box — p-values per Lag  (green = PASS, red = FAIL)",
                 fontsize=10, pad=4)
    ax.set_xlabel("Lag h"); ax.set_ylabel("p-value")
    ax.legend(fontsize=7)

    # ── [2,2] Smoothed spectral density ───────────────────────────────────
    ax = fig.add_subplot(gs[2, 2]); style(ax)
    ax.fill_between(sp["freqs"], sp["ci_lower"], sp["ci_upper"],
                    color="#3498db", alpha=0.2, label="95% CI")
    ax.plot(sp["freqs"], sp["f_hat"], color="#3498db", lw=1.5,
            label=f"f̂(λ)  [{sp['window']}, M={sp['M']}]")
    ax.axhline(sp["wn_level"], color="#27ae60", lw=1.5, ls="--",
               label=f"WN level ≈ {sp['wn_level']:.3f}")
    ax.set_title("Smoothed Spectrum of Residuals", fontsize=10, pad=4)
    ax.set_xlabel("Frequency (cycles/unit)"); ax.set_ylabel("f̂(λ)")
    ax.legend(fontsize=7)

    # ── Super title ────────────────────────────────────────────────────────
    verdict      = results["verdict"]
    title_color  = "#27ae60" if verdict["passed"] else "#e74c3c"
    title_text   = ("MODEL ADEQUATE ✔" if verdict["passed"]
                    else "MODEL INADEQUATE ✘")
    fig.suptitle(f"Axis 4 — Residual Diagnostics    {title_text}",
                 fontsize=13, color=title_color, fontweight="bold", y=0.98)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="#1a1d23")

    return fig


#  7.  MAIN ENTRY POINT
def validate_model(model: dict,
                   max_lag: int = 30,
                   spectral_bandwidth: int = 10,
                   spectral_window: str = "bartlett") -> dict:

    # ── Validate input ─────────────────────────────────────────────────────
    if "residuals" not in model:
        raise ValueError("model dict must contain key 'residuals'.")

    raw = np.asarray(model["residuals"], dtype=float)
    p   = int(model.get("p", 0))
    q   = int(model.get("q", 0))

    if len(raw) < 10:
        raise ValueError("Need at least 10 residuals to run diagnostics.")

    # ── Standardise residuals ──────────────────────────────────────────────
    mu    = raw.mean()
    sigma = raw.std(ddof=1)
    res   = (raw - mu) / sigma if sigma > 1e-12 else raw - mu

    # ── Run tests ──────────────────────────────────────────────────────────
    lb = ljung_box_test(res, max_lag, p, q)
    jb = jarque_bera_test(res)
    cp = cumulative_periodogram_test(res)
    sp = smoothed_spectral_density(res, M=spectral_bandwidth,
                                   window=spectral_window)

    # ── Build verdict ──────────────────────────────────────────────────────
    all_pass = lb["passed"] and jb["passed"] and cp["passed"] and sp["passed"]

    summary_lines = [
        "===== MODEL VALIDATION SUMMARY =====",
        f"  Ljung-Box Test (h={max_lag}):",
        f"    p-value = {lb['min_pvalue']:.4f}  {'[PASS]' if lb['passed'] else '[FAIL]'}",
        f"  Jarque-Bera Test:",
        f"    p-value = {jb['pvalue']:.4f}  {'[PASS]' if jb['passed'] else '[FAIL]'}",
        f"  Cum. Periodogram Test: {'[PASS]' if cp['passed'] else '[FAIL]'}",
        f"  Smoothed Spectrum Test: {'[PASS]' if sp['passed'] else '[FAIL]'}"
        f"  ({sp['n_violations']} violating frequencies)",
        "  ─────────────────────────────────────",
    ]

    if all_pass:
        summary_lines += [
            "  VERDICT: MODEL IS ADEQUATE.",
            "  Residuals are consistent with Gaussian White Noise.",
            "  Proceed to Forecasting (Tab 6).",
        ]
    else:
        failing = []
        if not lb["passed"]: failing.append("Ljung-Box")
        if not jb["passed"]: failing.append("Jarque-Bera")
        if not cp["passed"]: failing.append("Cum. Periodogram")
        if not sp["passed"]: failing.append("Smoothed Spectrum")
        summary_lines += [
            "  VERDICT: MODEL IS INADEQUATE.",
            f"  Failed: {', '.join(failing)}.",
            "  Return to Tab 4 (Model Identification)",
            "  and consider alternative specifications.",
            "  The Forecasting tab must remain disabled.",
        ]

    summary_lines.append("=====================================")
    summary = "\n".join(summary_lines)
    verdict = {
    "passed":    all_pass,
    "lb_passed": lb["passed"],
    "jb_passed": jb["passed"],
    "cp_passed": cp["passed"],
    "sp_passed": sp["passed"],          
    "summary":   summary,
}

    return {
        "residuals_standardised": res,
        "ljung_box":              lb,
        "jarque_bera":            jb,
        "cumulative_periodogram": cp,
        "spectral_density":       sp,
        "verdict":                verdict,
    }


