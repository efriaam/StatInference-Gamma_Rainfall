import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import optimize, stats
from scipy.special import gammaln, polygamma


warnings.filterwarnings("ignore", category=RuntimeWarning)
sns.set_theme(style="whitegrid")
np.random.seed(42)


def load_rainfall_series(csv_path: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    labels = df["Original_Column"].astype(str).str.strip()
    month_mask = labels.str.match(r"^\d{4}-\d{2}$")
    value_cols = [c for c in df.columns if c != "Original_Column"]
    monthly = df.loc[month_mask, value_cols].apply(pd.to_numeric, errors="coerce")
    dates = pd.to_datetime(labels[month_mask], format="%Y-%m")
    rainfall = monthly.mean(axis=1, skipna=True)
    rainfall.index = dates
    rainfall.name = "Rainfall"
    return rainfall.dropna()


def nll_gamma(params: np.ndarray, x: np.ndarray) -> float:
    a, b = params
    if a <= 0 or b <= 0:
        return np.inf
    n = x.size
    return -((a - 1) * np.sum(np.log(x)) - np.sum(x / b) - n * a * np.log(b) - n * gammaln(a))


def hessian(fun, params: np.ndarray, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p = len(params)
    h = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            ei = np.zeros(p)
            ej = np.zeros(p)
            ei[i] = eps
            ej[j] = eps
            fpp = fun(params + ei + ej, x)
            fpm = fun(params + ei - ej, x)
            fmp = fun(params - ei + ej, x)
            fmm = fun(params - ei - ej, x)
            h[i, j] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
    return h


def fisher_per_obs(alpha: float, beta: float) -> np.ndarray:
    return np.array([[polygamma(1, alpha), -1.0 / beta], [-1.0 / beta, alpha / (beta**2)]])


def ad_stat_gamma(x: np.ndarray, a: float, b: float) -> float:
    x_sorted = np.sort(x)
    n = x_sorted.size
    fi = stats.gamma.cdf(x_sorted, a=a, loc=0, scale=b)
    fi = np.clip(fi, 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    s = np.sum((2 * i - 1) * (np.log(fi) + np.log(1 - fi[::-1])))
    return -n - s / n


def main() -> None:
    csv_file = "CSV_Jaraikela_rainfall_reordered.csv"
    rainfall = load_rainfall_series(csv_file)
    monsoon = rainfall[rainfall.index.month.isin([6, 7, 8, 9])]
    zero_or_neg = int((monsoon <= 0).sum())
    if zero_or_neg > 0:
        monsoon = monsoon[monsoon > 0] + 1e-6
    x = monsoon.to_numpy(float)
    n = x.size

    # Step 1 stats
    mean_x = float(np.mean(x))
    var_x = float(np.var(x, ddof=1))
    skew_x = float(stats.skew(x, bias=False))
    kurt_x = float(stats.kurtosis(x, fisher=True, bias=False))

    # Step 2 MLE
    a_fit, _, b_fit = stats.gamma.fit(x, floc=0)
    a0 = mean_x**2 / var_x if var_x > 0 else 1.0
    b0 = var_x / mean_x if mean_x > 0 else 1.0
    opt = optimize.minimize(
        nll_gamma,
        x0=np.array([a0, b0]),
        args=(x,),
        method="L-BFGS-B",
        bounds=[(1e-8, None), (1e-8, None)],
    )
    if not opt.success:
        raise RuntimeError(f"Optimization failed: {opt.message}")
    a_mle, b_mle = opt.x

    h = hessian(nll_gamma, np.array([a_mle, b_mle]), x)
    cov = np.linalg.inv(h)
    se_a, se_b = np.sqrt(np.diag(cov))
    mu_hat = a_mle * b_mle
    var_hat = a_mle * (b_mle**2)

    # Step 3 CRLB
    info = n * fisher_per_obs(a_mle, b_mle)
    crlb = np.linalg.inv(info)
    crlb_match = np.allclose(np.diag(cov), np.diag(crlb), rtol=0.12, atol=1e-6)

    # Step 4 CIs
    z = 1.96
    ci_a = (a_mle - z * se_a, a_mle + z * se_a)
    ci_b = (b_mle - z * se_b, b_mle + z * se_b)
    grad_mu = np.array([b_mle, a_mle])
    var_mu = grad_mu @ cov @ grad_mu
    se_mu = float(np.sqrt(var_mu))
    ci_mu = (mu_hat - z * se_mu, mu_hat + z * se_mu)

    # Step 5 GOF
    # Chi-square with equiprobable bins under fitted gamma.
    k = int(max(6, min(np.ceil(np.log2(n) + 1), n // 5)))
    probs = np.linspace(0, 1, k + 1)
    edges = stats.gamma.ppf(probs, a=a_mle, loc=0, scale=b_mle)
    edges[0] = 0.0
    edges[-1] = np.inf
    observed = np.histogram(x, bins=edges)[0]
    expected = np.full(k, n / k)
    chi2_stat = float(np.sum((observed - expected) ** 2 / expected))
    chi2_df = int(k - 3)
    chi2_crit = float(stats.chi2.ppf(0.95, chi2_df))
    chi2_p = float(1 - stats.chi2.cdf(chi2_stat, chi2_df))
    chi2_decision = "REJECT H0" if chi2_stat > chi2_crit else "FAIL TO REJECT H0"

    ks_stat, ks_p = stats.kstest(x, "gamma", args=(a_mle, 0, b_mle))
    ks_decision = "REJECT H0" if ks_p < 0.05 else "FAIL TO REJECT H0"

    ad_obs = ad_stat_gamma(x, a_mle, b_mle)
    b = 400
    ad_boot = np.empty(b)
    for i in range(b):
        s = stats.gamma.rvs(a=a_mle, loc=0, scale=b_mle, size=n)
        aa, _, bb = stats.gamma.fit(s, floc=0)
        ad_boot[i] = ad_stat_gamma(s, aa, bb)
    ad_levels = [15, 10, 5, 2.5, 1]
    ad_crit = np.percentile(ad_boot, [85, 90, 95, 97.5, 99])
    ad_p = float(np.mean(ad_boot >= ad_obs))
    ad_decision = "REJECT H0" if ad_obs > ad_crit[2] else "FAIL TO REJECT H0"

    # Step 6 competing models
    ll_gamma = float(np.sum(stats.gamma.logpdf(x, a=a_mle, loc=0, scale=b_mle)))
    ln_s, _, ln_scale = stats.lognorm.fit(x, floc=0)
    ll_ln = float(np.sum(stats.lognorm.logpdf(x, s=ln_s, loc=0, scale=ln_scale)))
    _, ex_scale = stats.expon.fit(x, floc=0)
    ll_exp = float(np.sum(stats.expon.logpdf(x, loc=0, scale=ex_scale)))
    wb_c, _, wb_scale = stats.weibull_min.fit(x, floc=0)
    ll_wb = float(np.sum(stats.weibull_min.logpdf(x, c=wb_c, loc=0, scale=wb_scale)))
    models = [
        ("Gamma", f"a={a_mle:.4f}, b={b_mle:.4f}", ll_gamma, -2 * ll_gamma + 2 * 2, -2 * ll_gamma + 2 * np.log(n)),
        (
            "LogNormal",
            f"mu={np.log(ln_scale):.4f}, sigma={ln_s:.4f}",
            ll_ln,
            -2 * ll_ln + 2 * 2,
            -2 * ll_ln + 2 * np.log(n),
        ),
        ("Exponential", f"lambda={1/ex_scale:.4f}", ll_exp, -2 * ll_exp + 2 * 1, -2 * ll_exp + np.log(n)),
        ("Weibull", f"c={wb_c:.4f}, s={wb_scale:.4f}", ll_wb, -2 * ll_wb + 2 * 2, -2 * ll_wb + 2 * np.log(n)),
    ]
    best_model = min(models, key=lambda t: t[3])[0]

    # Plots
    xs = np.linspace(np.min(x), np.max(x), 700)

    # 1. Histogram + fits
    plt.figure(figsize=(10, 6))
    sns.histplot(x, bins=25, stat="density", color="#8ecae6", edgecolor="white", alpha=0.65, label="Monsoon rainfall")
    sns.kdeplot(x=x, color="black", linewidth=1.8, label="KDE")
    plt.plot(xs, stats.gamma.pdf(xs, a=a_mle, loc=0, scale=b_mle), linewidth=2.2, label="Gamma PDF")
    plt.plot(xs, stats.lognorm.pdf(xs, s=ln_s, loc=0, scale=ln_scale), linewidth=2, label="LogNormal PDF")
    plt.plot(xs, stats.expon.pdf(xs, loc=0, scale=ex_scale), linewidth=2, label="Exponential PDF")
    plt.axvline(mu_hat, color="red", linestyle="--", linewidth=2, label=f"Gamma mean={mu_hat:.2f}")
    plt.xlabel("Rainfall")
    plt.ylabel("Density")
    plt.title("Monsoon Rainfall: Histogram with Fitted PDFs")
    plt.legend()
    plt.tight_layout()
    plt.savefig("monsoon_fig1_histogram_gamma_fit.png", dpi=220)
    plt.close()

    # 2. ECDF vs Gamma CDF
    x_sorted = np.sort(x)
    ecdf = np.arange(1, n + 1) / n
    cdf_g = stats.gamma.cdf(x_sorted, a=a_mle, loc=0, scale=b_mle)
    idx = np.argmax(np.abs(ecdf - cdf_g))
    plt.figure(figsize=(10, 6))
    plt.step(x_sorted, ecdf, where="post", linewidth=2, label="Empirical CDF")
    plt.plot(x_sorted, cdf_g, linewidth=2, label="Gamma CDF (MLE)")
    plt.vlines(x_sorted[idx], min(ecdf[idx], cdf_g[idx]), max(ecdf[idx], cdf_g[idx]), colors="red", linestyles="--", label=f"KS D={ks_stat:.4f}")
    plt.xlabel("Rainfall")
    plt.ylabel("CDF")
    plt.title("Monsoon ECDF vs Gamma CDF")
    plt.legend()
    plt.tight_layout()
    plt.savefig("monsoon_fig2_ecdf_ks.png", dpi=220)
    plt.close()

    # 3. QQ plot with envelope
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo_q = stats.gamma.ppf(probs, a=a_mle, loc=0, scale=b_mle)
    samp_q = np.sort(x)
    sim_q = np.zeros((300, n))
    for i in range(300):
        sim_q[i, :] = np.sort(stats.gamma.rvs(a=a_mle, loc=0, scale=b_mle, size=n))
    lo = np.percentile(sim_q, 2.5, axis=0)
    hi = np.percentile(sim_q, 97.5, axis=0)
    plt.figure(figsize=(10, 6))
    plt.scatter(theo_q, samp_q, s=16, alpha=0.75, label="Empirical quantiles")
    plt.plot(theo_q, theo_q, "r--", linewidth=2, label="45-degree line")
    plt.fill_between(theo_q, lo, hi, color="gray", alpha=0.25, label="95% envelope")
    plt.xlabel("Theoretical Gamma Quantiles")
    plt.ylabel("Empirical Monsoon Quantiles")
    plt.title("Monsoon Gamma Q-Q Plot")
    plt.legend()
    plt.tight_layout()
    plt.savefig("monsoon_fig3_qqplot.png", dpi=220)
    plt.close()

    # 4. Binned frequency plot (rainfall vs number of months)
    plt.figure(figsize=(10, 6))
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    bw = 2 * iqr * (n ** (-1 / 3)) if iqr > 0 else (np.std(x) * 0.3)
    if bw <= 0:
        bw = max((np.max(x) - np.min(x)) / 20, 1e-6)
    kfine = int(np.clip(np.ceil((np.max(x) - np.min(x)) / bw), 20, 80))
    counts, be, _ = plt.hist(x, bins=kfine, color="#4361ee", alpha=0.85, edgecolor="white", label="Binned frequency")
    centers = 0.5 * (be[:-1] + be[1:])
    plt.plot(centers, counts, color="#f72585", linewidth=1.8, label="Frequency curve")
    plt.xlabel("Rainfall")
    plt.ylabel("Number of months")
    plt.title("Monsoon Rainfall Frequency (Fine Bins)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("monsoon_fig4_rainfall_frequency_finebinned.png", dpi=220)
    plt.close()

    # 5. AIC comparison
    names = [m[0] for m in models]
    aics = [m[3] for m in models]
    best_idx = int(np.argmin(aics))
    plt.figure(figsize=(9, 6))
    bars = plt.bar(names, aics, color="#adb5bd")
    bars[best_idx].set_color("#2a9d8f")
    plt.ylabel("AIC")
    plt.title("Monsoon Model Comparison by AIC")
    plt.tight_layout()
    plt.savefig("monsoon_fig5_model_comparison_aic.png", dpi=220)
    plt.close()

    # Report
    lines = [
        "===== MONSOON-ONLY GAMMA INFERENCE REPORT (JARAIKELA, JHARKHAND) =====",
        f"Dataset: {csv_file}",
        "Season used: Monsoon months only (June, July, August, September)",
        f"Observations after preprocessing: n = {n}",
        f"Nonpositive values handled: {zero_or_neg}",
        "",
        "Descriptive statistics:",
        f"  mean = {mean_x:.4f}",
        f"  variance = {var_x:.4f}",
        f"  skewness = {skew_x:.4f}",
        f"  kurtosis(excess) = {kurt_x:.4f}",
        "",
        "Gamma MLE:",
        f"  scipy fit: alpha={a_fit:.4f}, beta={b_fit:.4f}",
        f"  manual MLE: alpha={a_mle:.4f}, beta={b_mle:.4f}",
        f"  estimated mean = alpha*beta = {mu_hat:.4f}",
        f"  estimated variance = alpha*beta^2 = {var_hat:.4f}",
        f"  SE(alpha) = {se_a:.4f}",
        f"  SE(beta) = {se_b:.4f}",
        "",
        "CRLB:",
        f"  Var(alpha) Hessian = {cov[0,0]:.6f}, CRLB(alpha) = {crlb[0,0]:.6f}",
        f"  Var(beta)  Hessian = {cov[1,1]:.6f}, CRLB(beta)  = {crlb[1,1]:.6f}",
        f"  MLE achieves CRLB: {'YES' if crlb_match else 'NO'}",
        "",
        "95% Confidence intervals:",
        f"  alpha: ({ci_a[0]:.4f}, {ci_a[1]:.4f})",
        f"  beta:  ({ci_b[0]:.4f}, {ci_b[1]:.4f})",
        f"  mean (delta method): ({ci_mu[0]:.4f}, {ci_mu[1]:.4f})",
        "",
        "Hypothesis testing (H0: monsoon rainfall follows Gamma):",
        "Chi-Square GOF (alpha=0.05):",
        f"  bins K = {k}, df = K - 3 = {chi2_df}",
        f"  chi2 statistic = {chi2_stat:.4f}",
        f"  critical value chi2_(0.95, df={chi2_df}) = {chi2_crit:.4f}",
        f"  p-value = {chi2_p:.4f}",
        f"  decision = {chi2_decision}",
        "",
        "Kolmogorov-Smirnov:",
        f"  D = {ks_stat:.4f}, p = {ks_p:.4f}, decision = {ks_decision}",
        "  caveat: conservative when parameters are estimated from same data.",
        "",
        "Anderson-Darling (bootstrap-calibrated):",
        f"  A2 = {ad_obs:.4f}",
        f"  15% critical = {ad_crit[0]:.4f}",
        f"  10% critical = {ad_crit[1]:.4f}",
        f"   5% critical = {ad_crit[2]:.4f}",
        f" 2.5% critical = {ad_crit[3]:.4f}",
        f"   1% critical = {ad_crit[4]:.4f}",
        f"  bootstrap p-value = {ad_p:.4f}",
        f"  decision at 5% = {ad_decision}",
        "",
        "Competing models (MLE):",
        "  Model | Params | LogLik | AIC | BIC",
    ]
    for model, params, ll, aic, bic in models:
        lines.append(f"  {model} | {params} | {ll:.4f} | {aic:.4f} | {bic:.4f}")
    lines += [
        f"Best model by AIC: {best_model}",
        "",
        "Figures generated:",
        "  monsoon_fig1_histogram_gamma_fit.png",
        "  monsoon_fig2_ecdf_ks.png",
        "  monsoon_fig3_qqplot.png",
        "  monsoon_fig4_rainfall_frequency_finebinned.png",
        "  monsoon_fig5_model_comparison_aic.png",
        "",
        "Overall conclusion:",
        f"  Chi-square: {chi2_decision}; KS: {ks_decision}; AD: {ad_decision}.",
        "=====================================================================",
    ]
    with open("rainfall_monsoon_gamma_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Console output
    print("\n===== MONSOON GAMMA PIPELINE COMPLETED =====")
    print(f"n = {n}")
    print(f"alpha_hat = {a_mle:.4f}, beta_hat = {b_mle:.4f}, mean = {mu_hat:.4f}")
    print(f"Chi-square: stat={chi2_stat:.4f}, df={chi2_df}, crit={chi2_crit:.4f}, p={chi2_p:.4f}, {chi2_decision}")
    print(f"KS: D={ks_stat:.4f}, p={ks_p:.4f}, {ks_decision}")
    print(f"AD: A2={ad_obs:.4f}, p~{ad_p:.4f}, {ad_decision}")
    print(f"Best AIC model: {best_model}")
    print("Saved report: rainfall_monsoon_gamma_report.txt")


if __name__ == "__main__":
    main()
