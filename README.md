# Portfolio Value-at-Risk (VaR) & Uncertainty Quantification via GBM Monte Carlo

Modernized **Python (`NumPy` / `SciPy` / `Matplotlib`)** and **MATLAB / GNU Octave** implementation extending **M. S. Bhosale**, *Risk Analysis in Finance using Machine Learning* (M.Sc. Mathematics Project Report, supervised by Dr. Selby Jose, Department of Mathematics, The Institute of Science, Dr. Homi Bhabha State University, Mumbai, May 2021).

This repository benchmarks parametric **Variance–Covariance Value-at-Risk (VaR)** against **Geometric Brownian Motion (GBM) Monte Carlo** simulation across the 10-asset equity portfolio studied in the M.Sc. thesis (`B`, `C`, `DB`, `F`, `FB`, `IBM`, `JPM`, `MS`, `MSFT`, `TSLA`), and extends the analysis into **Uncertainty Quantification (UQ)** by evaluating **Antithetic Variates** and **Control Variates** against standard $O(1/\sqrt{N})$ Monte Carlo sampling.

---

## Key Mathematical Definitions & Concepts

* **Market Risk & Portfolio Return:** Market risk is the uncertainty in investment outcomes arising from stochastic fluctuations in equity prices, interest rates, or exchange rates. Given historical adjusted closing prices $x_{i,j}$ for asset $C_j$ ($j = 1, \dots, k$) on trading day $i$, the daily percentage return is defined as:
  $$r_{i,j} = \frac{x_{i+1,j} - x_{i,j}}{x_{i,j}}.$$

* **Value at Risk ($\mathrm{VaR}_\alpha$):** A quantile-based downside risk measure quantifying the maximum expected portfolio loss $L = S_0 - S_T$ over a specified holding horizon $T$ at a given confidence level $1 - \alpha$ (tail probability $\alpha \in (0, 1)$, such as $\alpha = 0.05$ for $95\%$ confidence):
  $$\mathbb{P}(L \le \mathrm{VaR}_\alpha) = 1 - \alpha.$$

* **Variance–Covariance (Parametric) Method:** An analytical risk estimation framework assuming jointly normally distributed asset returns. It computes expected portfolio return and portfolio volatility directly from the empirical sample mean vector $\mu$ and covariance matrix $\Sigma$, evaluating tail losses via the inverse standard normal cumulative distribution function (percent point function $\Phi^{-1}$).

* **Geometric Brownian Motion (GBM):** A continuous-time stochastic differential equation (SDE) modeling non-negative asset prices driven by deterministic drift and a standard Wiener process (Brownian motion) $W_t$. Applying Itô's lemma yields an exact log-normal terminal distribution for scenario-based Monte Carlo risk simulation.

* **Monte Carlo Uncertainty Quantification & Variance Reduction:** Standard Monte Carlo quantile and expectation estimators converge algebraically at rate $O(1/\sqrt{N})$ across $N$ independent trajectories, requiring large sample budgets to resolve extreme tail probabilities ($\alpha \le 1\%$). Variance-reduction techniques—specifically **Antithetic Variates** (pairing $Z$ and $-Z$) and **Control Variates** (exploiting the analytically known quantile of the linearized normal model)—dramatically reduce estimator root-mean-square error (RMSE) at fixed computational cost.

---

## Mathematical Formulation

### 1. Portfolio Moments & Parametric Variance–Covariance VaR

Consider an equal-weighted portfolio of $k = 10$ equities (`B`, `C`, `DB`, `F`, `FB`, `IBM`, `JPM`, `MS`, `MSFT`, `TSLA`) with weight vector $w = [w_1, \dots, w_k]^T$ satisfying $\sum_{j=1}^k w_j = 1$ ($w_j = 0.1$ for each asset), initial capital $S_0$, daily expected return vector $\mu = [\bar{r}_1, \dots, \bar{r}_k]^T$, and $k \times k$ sample covariance matrix $\Sigma = [\mathrm{Cov}(r_{\cdot,i}, r_{\cdot,j})]$:

$$
\mu_p = w^T \mu = \sum_{j=1}^k w_j \bar{r}_j, \qquad \sigma_p = \sqrt{w^T \Sigma w}.
$$

Under the multivariate normal assumption at confidence level $1 - \alpha$, the 1-day parametric Value at Risk and the $95\%$ confidence neighborhood $\Gamma = z \frac{\sigma_p}{\sqrt{n}}$ around $\mu_p$ (over $n$ historical observations) are given by:

$$
\mathrm{VaR}_\alpha^{\text{param}} = -\big(\mu_p + \Phi^{-1}(\alpha)\sigma_p\big) S_0, \qquad \mu_p \in \left(\hat{\mu}_p - z\frac{\sigma_p}{\sqrt{n}}, \; \hat{\mu}_p + z\frac{\sigma_p}{\sqrt{n}}\right).
$$

### 2. Geometric Brownian Motion (GBM) Monte Carlo Simulation

Under continuous-time log-normal dynamics with drift $\mu_p$ (or risk-free rate $r_f$) and portfolio volatility $\sigma_p$, the portfolio value evolves according to:

$$
dS_t = \mu_p S_t\,dt + \sigma_p S_t\,dW_t.
$$

Over a holding period of $T = k$ trading days, the exact terminal portfolio value is simulated across $N$ stochastic paths via:

$$
S_T^{(m)} = S_0 \exp\!\left(\left(\mu_p - \frac{1}{2}\sigma_p^2\right)T + \sigma_p\sqrt{T}\,Z^{(m)}\right), \qquad Z^{(m)} \sim \mathcal{N}(0, 1), \quad m = 1, \dots, N.
$$

The empirical Monte Carlo Value at Risk at tail probability $\alpha$ is extracted as the $(1 - \alpha)$ sample quantile of simulated losses $L^{(m)} = S_0 - S_T^{(m)}$:

$$
\widehat{\mathrm{VaR}}_\alpha^{\text{MC}} = \mathrm{Quantile}_{1-\alpha}\!\left(\left\{S_0 - S_T^{(m)}\right\}_{m=1}^N\right).
$$

### 3. Multi-Horizon Square-Root-of-Time Scaling & Control Variates

For i.i.d. daily normal returns, parametric $k$-day VaR scales with the square root of the holding horizon $k$:

$$
\mathrm{VaR}_{\alpha, k}^{\text{param}} = \mathrm{VaR}_{\alpha, 1}^{\text{param}} \sqrt{k}.
$$

To accelerate Monte Carlo convergence in the tail, the linearized normal loss $L_{\text{lin}}^{(m)} = -S_0(\mu_p T + \sigma_p\sqrt{T}Z^{(m)})$—whose exact analytical quantile $q_{\text{lin}}^{\text{exact}} = -(\mu_p T + \Phi^{-1}(\alpha)\sigma_p\sqrt{T})S_0$ is known in closed form—serves as a highly correlated control variate:

$$
\widehat{\mathrm{VaR}}_\alpha^{\text{CV}} = \widehat{q}_{\text{GBM}} - \left(\widehat{q}_{\text{lin}}^{\text{MC}} - q_{\text{lin}}^{\text{exact}}\right).
$$

---

## Numerical Verification Results

### 1. Multi-Confidence 1-Day VaR Comparison ($S_0 = 15{,}000$, $\mu_p = 0.251\%$, $\sigma_p = 2.135\%$)

Evaluating tail risk across the confidence levels examined in Chapter 5 of the M.Sc. thesis ($99.9\%$, $99.0\%$, $97.5\%$, $95.0\%$, and $90.0\%$) shows close agreement between parametric normal VaR and high-resolution GBM Monte Carlo ($N = 500{,}000$), with expected right-skewness divergence in the extreme $0.1\%$–$1.0\%$ tail:

| Tail Probability ($\alpha$) | Confidence Level ($1-\alpha$) | Parametric Normal VaR | GBM Monte Carlo VaR ($N=500{,}000$) |
| :---: | :---: | :---: | :---: |
| 0.10% | 99.90% | 951.8855 | 928.3559 |
| 1.00% | 99.00% | 707.2958 | 692.4162 |
| 2.50% | 97.50% | 589.9825 | 581.1857 |
| 5.00% | 95.00% | 489.0867 | 484.3088 |
| 10.00% | 90.00% | 372.7602 | 371.2566 |

### 2. UQ Estimator RMSE Across Sample Budgets ($95\%$ VaR, 50 Independent Trials)

Benchmarking estimator root-mean-square error (RMSE) against the exact analytical log-normal GBM quantile confirms the $O(1/\sqrt{N})$ decay of standard Monte Carlo and demonstrates a **~25× to ~34× RMSE reduction** using the parametric control variate:

| Sample Budget ($N$) | Standard MC RMSE ($O(1/\sqrt{N})$) | Antithetic Variates RMSE | Control-Variate RMSE | Variance-Reduction Speedup |
| :---: | :---: | :---: | :---: | :---: |
| 500 | 24.2343 | 26.3714 | 0.8622 | **~28×** |
| 2,000 | 13.7683 | 12.8467 | 0.5425 | **~25×** |
| 8,000 | 7.5641 | 6.3781 | 0.2703 | **~28×** |
| 32,000 | 4.0066 | 2.7278 | 0.1365 | **~29×** |
| 128,000 | 1.9006 | 1.9755 | 0.0561 | **~34×** |

![Portfolio VaR UQ Verification](portfolio_var_uq_verification.png)

---

## Repository Structure & Execution

* `portfolio_var_uq.py` — Standalone Python solver and plotting script (`NumPy`, `SciPy`, `Matplotlib`).
* `portfolio_var_uq.m` — Equivalent MATLAB and GNU Octave implementation.
* `portfolio_var_uq_verification.png` — Three-panel verification figure illustrating the GBM terminal distribution, UQ variance-reduction RMSE convergence, and multi-horizon $\sqrt{k}$ risk scaling.

### Running in Python
```bash
pip install numpy scipy matplotlib
python portfolio_var_uq.py
```

### Running in MATLAB or GNU Octave
```matlab
run('portfolio_var_uq.m')
```

---

## References

1. **Bhosale, M. S. (2021).** *Risk Analysis in Finance using Machine Learning.* M.Sc. Mathematics Project Report (Supervisor: Dr. Selby Jose), Department of Mathematics, The Institute of Science, Dr. Homi Bhabha State University, Mumbai.
2. **Li, W. (2012).** *Value at Risk (VaR) and its calculations: an overview.* Financial Risk Management Technical Review.
3. **Driels, M. R., & Shin, Y. S. (2004).** *Determining the number of iterations for Monte Carlo simulations of weapon effectiveness.* Naval Postgraduate School Technical Report NPS-MAE-04-005, Monterey, CA.
4. **Jorion, P. (2006).** *Value at Risk: The New Benchmark for Managing Financial Risk* (3rd ed.). McGraw-Hill.
5. **Glasserman, P. (2003).** *Monte Carlo Methods in Financial Engineering*. Springer.
6. **Black, F., & Scholes, M. (1973).** The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3), 637–654.
7. **Hull, J. C. (2021).** *Options, Futures, and Other Derivatives* (11th ed.). Pearson.
8. **Caflisch, R. E. (1998).** Monte Carlo and quasi-Monte Carlo methods. *Acta Numerica*, 7, 1–49.
9. **McNeil, A. J., Frey, R., & Embrechts, P. (2015).** *Quantitative Risk Management: Concepts, Techniques and Tools* (Rev. ed.). Princeton University Press.
10. **Smith, R. C. (2013).** *Uncertainty Quantification: Theory, Implementation, and Applications*. SIAM.
11. **Sullivan, T. J. (2015).** *Introduction to Uncertainty Quantification*. Springer.
