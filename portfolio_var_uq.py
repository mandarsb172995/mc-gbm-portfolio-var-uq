import datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import yfinance as yf


def fetch_portfolio_data(tickers, years: int = 2):
    """
    Download Adjusted Close prices via yfinance (matching Chapter 5 of Bhosale, 2021)
    with modern auto_adjust=False compatibility and automatic cleanup for renamed tickers.
    """
    end = dt.datetime.today()
    start = dt.datetime(end.year - years, end.month, end.day)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    stock = raw["Adj Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    # Drop any ticker column that is completely empty (e.g., legacy 'FB' ticker)
    stock = stock.dropna(axis=1, how="all").dropna(how="any")
    return stock


def main():
    # Original 10-stock list from Chapter 5 ('FB' updated to 'META' for live yfinance lookup)
    stick = ["DB", "META", "F", "C", "MSFT", "JPM", "MS", "IBM", "B", "TSLA"]
    stock = fetch_portfolio_data(stick, years=2)
    active_tickers = list(stock.columns)
    n_assets = len(active_tickers)

    # Daily percentage returns and covariance matrix (Section 4.2 & Chapter 5)
    returns = stock.pct_change().dropna()
    cov_matrix = returns.cov()
    print("=== Covariance Matrix of Daily Returns ===")
    print(cov_matrix.round(6))

    # ---------------------------------------------------------
    # 5.1 VaR using Variance-Covariance Method
    # ---------------------------------------------------------
    weights = np.full(n_assets, 1.0 / n_assets)
    avg_returns = returns.mean()

    Exp_Ret = float(weights @ avg_returns)
    EPV = float(np.sqrt(weights @ cov_matrix.values @ weights.T))
    print(f"\nExpected Portfolio Return (Exp_Ret): {Exp_Ret:.8f}")
    print(f"Portfolio Standard Deviation (EPV):  {EPV:.8f}")

    CL = 0.05
    VaR = float(norm.ppf(CL, Exp_Ret, EPV))
    print(f"Parametric 1-Day VaR at 5% tail (95% confidence): {VaR:.8f}")

    # 95% confidence interval around Expected Return: Exp_Ret +/- 2 * EPV / sqrt(n)
    n_obs = len(returns)
    L = Exp_Ret - 2.0 * EPV / np.sqrt(n_obs)
    H = Exp_Ret + 2.0 * EPV / np.sqrt(n_obs)
    Conf_Int = (L, H)
    print(f"95% Confidence Interval for Expected Return: ({Conf_Int[0]:.8f}, {Conf_Int[1]:.8f})")

    # ---------------------------------------------------------
    # 5.2 VaR using Monte Carlo Simulation (Geometric Brownian Motion)
    # ---------------------------------------------------------
    n = 10000
    t = 30
    cov = np.array(cov_matrix)
    st = [np.sqrt(cov[i][i]) for i in range(len(cov))]
    Vol = float(np.mean(st))
    print(f"\nMean Asset Daily Volatility (Vol): {Vol:.8f}")

    rfr = 0.0
    dt_step = t / n
    s0 = float(np.sum(stock.iloc[-1, :]))  # Latest total portfolio basket value

    rng = np.random.default_rng(42)
    r = rng.standard_normal(n)
    a = Vol * np.sqrt(dt_step)
    d = (rfr - (Vol ** 2) / 2.0) * dt_step
    ret = s0 * np.exp(d + a * r)

    # Multi-confidence VaR percentiles (matching Table in Section 5.2)
    CL_list = [0.01, 0.1, 1.0, 2.5, 5.0, 10.0]
    VaR0 = np.percentile(ret - s0, CL_list)
    VaRt = pd.DataFrame(VaR0, index=CL_list, columns=["VaR"])
    print("\n=== Monte Carlo GBM VaR Table (Losses Relative to S0) ===")
    print(VaRt)

    # Multi-horizon k-day VaR scaling: VaR_k = VaR * sqrt(k)
    k = 10
    VaRk = VaR * (k ** 0.5)
    print(f"\n10-Day Scaled Parametric VaR (VaR * sqrt({k})): {VaRk:.8f}")

    # ---------------------------------------------------------
    # UQ Extension: Standard MC O(1/sqrt(N)) vs Antithetic & Control Variates
    # ---------------------------------------------------------
    sample_sizes = [500, 2000, 8000, 32000, 128000]
    n_trials = 50
    exact_gbm_var_5 = float(s0 * (np.exp(d + a * norm.ppf(0.05)) - 1.0))
    rmse_std, rmse_anti, rmse_cv = [], [], []

    for N in sample_sizes:
        es, ea, ec = [], [], []
        for tr in range(n_trials):
            rng_tr = np.random.default_rng(1000 + tr)
            z_std = rng_tr.standard_normal(N)
            loss_std = np.percentile(s0 * (np.exp(d + a * z_std) - 1.0), 5.0)

            z_half = rng_tr.standard_normal(N // 2)
            z_anti = np.concatenate([z_half, -z_half])
            loss_anti = np.percentile(s0 * (np.exp(d + a * z_anti) - 1.0), 5.0)

            # Control variate using linearized normal return s0 * (d + a * Z)
            lin_mc = np.percentile(s0 * (d + a * z_std), 5.0)
            lin_exact = s0 * (d + a * norm.ppf(0.05))
            loss_cv = loss_std - (lin_mc - lin_exact)

            es.append((loss_std - exact_gbm_var_5) ** 2)
            ea.append((loss_anti - exact_gbm_var_5) ** 2)
            ec.append((loss_cv - exact_gbm_var_5) ** 2)

        rmse_std.append(np.sqrt(np.mean(es)))
        rmse_anti.append(np.sqrt(np.mean(ea)))
        rmse_cv.append(np.sqrt(np.mean(ec)))

    print("\n=== UQ Estimator RMSE Across Sample Budgets N (5% Tail VaR) ===")
    for N, rs, ra, rc in zip(sample_sizes, rmse_std, rmse_anti, rmse_cv):
        print(f"N = {N:7d} | Std MC RMSE = {rs:7.4f} | Antithetic RMSE = {ra:7.4f} | Control-Variate RMSE = {rc:7.4f}")

    # ---------------------------------------------------------
    # Visualization with Clear, Non-Overlapping Labels (2-Panel Figure)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel 1: GBM Terminal Value Histogram & VaR Thresholds
    counts, _, _ = axes[0].hist(ret, density=True, bins=90, alpha=0.65, color="steelblue", label="Simulated Value ($S_T$)")
    line_specs = [
        (0.01, "cyan", "0.01% Tail (99.99% CL)"),
        (0.1,  "brown", "0.10% Tail (99.90% CL)"),
        (1.0,  "blue", "1.00% Tail (99.00% CL)"),
        (2.5,  "red", "2.50% Tail (97.50% CL)"),
        (5.0,  "goldenrod", "5.00% Tail (95.00% CL)"),
        (10.0, "black", "10.0% Tail (90.00% CL)"),
    ]
    for cl_val, col, lbl in line_specs:
        threshold = float(VaRt.loc[cl_val, "VaR"]) + s0
        axes[0].axvline(threshold, color=col, linestyle="--", linewidth=1.7, label=f"{lbl}: {threshold:.2f}")

    axes[0].axvline(s0, color="darkgreen", linestyle=":", linewidth=1.8, label=f"Initial Basket $S_0$: {s0:.2f}")
    axes[0].set_ylim(0, max(counts) * 1.38)
    axes[0].set_xlabel("Simulated Portfolio Value ($S_T$)", fontsize=11)
    axes[0].set_ylabel("Probability Density", fontsize=11)
    axes[0].set_title("GBM Monte Carlo Distribution & VaR Thresholds", fontsize=12, fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Panel 2: UQ Variance Reduction Convergence
    axes[1].loglog(sample_sizes, rmse_std, "o-", linewidth=1.8, markersize=6, color="firebrick", label="Standard MC ($O(1/\\sqrt{N})$)")
    axes[1].loglog(sample_sizes, rmse_anti, "s-", linewidth=1.8, markersize=6, color="darkorange", label="Antithetic Variates")
    axes[1].loglog(sample_sizes, rmse_cv, "^-", linewidth=1.8, markersize=6, color="teal", label="Control Variate (Linear)")
    ref_line = [rmse_std[0] * np.sqrt(sample_sizes[0] / num) for num in sample_sizes]
    axes[1].loglog(sample_sizes, ref_line, "--", linewidth=1.4, color="gray", label="$O(1/\\sqrt{N})$ Reference")
    axes[1].set_ylim(min(rmse_cv) * 0.5, max(rmse_std) * 3.0)
    axes[1].set_xlabel("Number of Monte Carlo Paths $N$", fontsize=11)
    axes[1].set_ylabel("VaR Estimator RMSE", fontsize=11)
    axes[1].set_title("UQ Variance Reduction Efficiency", fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=9.0, frameon=True, framealpha=0.92)
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)

    plt.tight_layout(pad=1.5)
    plt.savefig("portfolio_var_uq_verification.png", dpi=220, bbox_inches="tight")
    print("\nSaved figure to portfolio_var_uq_verification.png")


if __name__ == "__main__":
    main()
