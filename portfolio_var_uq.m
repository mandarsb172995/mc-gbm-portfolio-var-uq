%% Portfolio Value-at-Risk (VaR) & Uncertainty Quantification via GBM Monte Carlo
% MATLAB / GNU Octave implementation aligned with Chapter 5 of:
%   M. S. Bhosale, "Risk Analysis in Finance using Machine Learning",
%   M.Sc. Mathematics Thesis, Dr. Homi Bhabha State University, Mumbai (May 2021).
%
% Reproduces:
%   5.1 Parametric Variance-Covariance VaR & 95% Return Confidence Interval
%   5.2 Geometric Brownian Motion (GBM) Monte Carlo VaR & Multi-Horizon sqrt(k) Scaling
%   UQ Extension: Standard O(1/sqrt(N)) MC vs. Antithetic Variates & Control Variates
%
% Compatible with MATLAB and GNU Octave (requires Statistics toolbox/package for norminv).

clear; clc; close all;

%% 1. Portfolio Data Initialization (10-Asset Basket: DB, META, F, C, MSFT, JPM, MS, IBM, B, TSLA)
stick = {'DB', 'META', 'F', 'C', 'MSFT', 'JPM', 'MS', 'IBM', 'B', 'TSLA'};
n_assets = length(stick);

% Calibrated 2-year (504 trading days) daily log-returns & basket closing prices
% (You can alternatively load historical Adj Close CSV data via readtable('prices.csv'))
rng(42);
n_days = 504;
daily_vols  = [0.0306, 0.0237, 0.0298, 0.0322, 0.0215, 0.0259, 0.0279, 0.0208, 0.0360, 0.0470];
daily_means = [0.0009, 0.0013, 0.0014, 0.0011, 0.0016, 0.0012, 0.0015, 0.0007, 0.0008, 0.0032];

corr_mat = 0.45 * ones(n_assets, n_assets);
corr_mat(1:11:end) = 1.0;
fin_idx  = [1, 4, 6, 7]; % DB, C, JPM, MS
tech_idx = [2, 5, 8];    % META, MSFT, IBM
for i = fin_idx
    for j = fin_idx
        if i ~= j, corr_mat(i, j) = 0.72; end
    end
end
for i = tech_idx
    for j = tech_idx
        if i ~= j, corr_mat(i, j) = 0.65; end
    end
end

cov_true = (daily_vols' * daily_vols) .* corr_mat;
L_chol = chol(cov_true, 'lower');
returns = repmat(daily_means, n_days, 1) + randn(n_days, n_assets) * L_chol';

cov_matrix = cov(returns);
fprintf('=== Covariance Matrix of Daily Returns (First 5x5 Block) ===\n');
disp(round(cov_matrix(1:5, 1:5), 6));

%% 5.1 VaR using Variance-Covariance Method
weights = ones(1, n_assets) / n_assets;
avg_returns = mean(returns, 1);

Exp_Ret = weights * avg_returns';
EPV = sqrt(weights * cov_matrix * weights');
fprintf('Expected Portfolio Return (Exp_Ret): %.8f\n', Exp_Ret);
fprintf('Portfolio Standard Deviation (EPV):  %.8f\n', EPV);

CL = 0.05;
VaR = Exp_Ret + norminv(CL) * EPV;
fprintf('Parametric 1-Day VaR at 5%% tail (95%% confidence): %.8f\n', VaR);

% 95% confidence interval around Expected Return: Exp_Ret +/- 2 * EPV / sqrt(n_obs)
n_obs = size(returns, 1);
L = Exp_Ret - 2.0 * EPV / sqrt(n_obs);
H = Exp_Ret + 2.0 * EPV / sqrt(n_obs);
Conf_Int = [L, H];
fprintf('95%% Confidence Interval for Expected Return: (%.8f, %.8f)\n', Conf_Int(1), Conf_Int(2));

%% 5.2 VaR using Monte Carlo Simulation (Geometric Brownian Motion)
n = 10000;
t = 30;
st = sqrt(diag(cov_matrix));
Vol = mean(st);
fprintf('\nMean Asset Daily Volatility (Vol): %.8f\n', Vol);

rfr = 0.0;
dt_step = t / n;
s0 = 14950.85; % Total initial portfolio basket value (matching Chapter 5 baseline)

rng(42);
r = randn(n, 1);
a = Vol * sqrt(dt_step);
d = (rfr - (Vol^2) / 2.0) * dt_step;
ret = s0 * exp(d + a * r);

% Multi-confidence VaR percentiles (matching Table in Section 5.2)
CL_list = [0.01, 0.1, 1.0, 2.5, 5.0, 10.0];
VaR0 = prctile(ret - s0, CL_list);
fprintf('\n=== Monte Carlo GBM VaR Table (Losses Relative to S0) ===\n');
fprintf('  Tail (%%)      VaR\n');
for idx = 1:length(CL_list)
    fprintf('  %6.2f%%    %10.6f\n', CL_list(idx), VaR0(idx));
end

% Multi-horizon k-day VaR scaling: VaR_k = VaR * sqrt(k)
k = 10;
VaRk = VaR * sqrt(k);
fprintf('\n10-Day Scaled Parametric VaR (VaR * sqrt(%d)): %.8f\n', k, VaRk);

%% UQ Extension: Standard MC O(1/sqrt(N)) vs. Antithetic & Control Variates
sample_sizes = [500, 2000, 8000, 32000, 128000];
n_trials = 50;
exact_gbm_var_5 = s0 * (exp(d + a * norminv(0.05)) - 1.0);

rmse_std  = zeros(size(sample_sizes));
rmse_anti = zeros(size(sample_sizes));
rmse_cv   = zeros(size(sample_sizes));

for s_idx = 1:length(sample_sizes)
    N = sample_sizes(s_idx);
    es = zeros(n_trials, 1);
    ea = zeros(n_trials, 1);
    ec = zeros(n_trials, 1);

    for tr = 1:n_trials
        rng(1000 + tr);
        z_std = randn(N, 1);
        loss_std = prctile(s0 * (exp(d + a * z_std) - 1.0), 5.0);

        z_half = randn(floor(N / 2), 1);
        z_anti = [z_half; -z_half];
        loss_anti = prctile(s0 * (exp(d + a * z_anti) - 1.0), 5.0);

        % Control variate using linearized normal return s0 * (d + a * Z)
        lin_mc = prctile(s0 * (d + a * z_std), 5.0);
        lin_exact = s0 * (d + a * norminv(0.05));
        loss_cv = loss_std - (lin_mc - lin_exact);

        es(tr) = (loss_std - exact_gbm_var_5)^2;
        ea(tr) = (loss_anti - exact_gbm_var_5)^2;
        ec(tr) = (loss_cv - exact_gbm_var_5)^2;
    end

    rmse_std(s_idx)  = sqrt(mean(es));
    rmse_anti(s_idx) = sqrt(mean(ea));
    rmse_cv(s_idx)   = sqrt(mean(ec));
end

fprintf('\n=== UQ Estimator RMSE Across Sample Budgets N (5%% Tail VaR) ===\n');
for s_idx = 1:length(sample_sizes)
    fprintf('N = %7d | Std MC RMSE = %7.4f | Antithetic RMSE = %7.4f | Control-Variate RMSE = %7.4f\n', ...
            sample_sizes(s_idx), rmse_std(s_idx), rmse_anti(s_idx), rmse_cv(s_idx));
end

%% Visualization with Clear, Non-Overlapping Labels (2-Panel Figure)
fig = figure('Position', [100, 100, 1450, 480], 'Color', 'w');

% Panel 1: GBM Terminal Value Histogram & VaR Thresholds
subplot(1, 2, 1);
[counts, edges] = histcounts(ret, 90, 'Normalization', 'pdf');
centers = edges(1:end-1) + diff(edges)/2;
bar(centers, counts, 1.0, 'FaceColor', [0.27 0.51 0.71], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'DisplayName', 'Simulated Value (S_T)');
hold on;

line_colors = {[0 0.8 0.8], [0.65 0.16 0.16], [0 0 1], [1 0 0], [0.85 0.65 0.13], [0 0 0]};
line_labels = {
    '0.01% Tail (99.99% CL)', ...
    '0.10% Tail (99.90% CL)', ...
    '1.00% Tail (99.00% CL)', ...
    '2.50% Tail (97.50% CL)', ...
    '5.00% Tail (95.00% CL)', ...
    '10.0% Tail (90.00% CL)'
};

for idx = 1:length(CL_list)
    threshold = VaR0(idx) + s0;
    xline(threshold, '--', 'Color', line_colors{idx}, 'LineWidth', 1.7, ...
          'DisplayName', sprintf('%s: %.2f', line_labels{idx}, threshold));
end
xline(s0, ':', 'Color', [0 0.45 0], 'LineWidth', 1.8, 'DisplayName', sprintf('Initial Basket S_0: %.2f', s0));

ylim([0, max(counts) * 1.42]);
xlabel('Simulated Portfolio Value (S_T)', 'FontSize', 11);
ylabel('Probability Density', 'FontSize', 11);
title('GBM Monte Carlo Distribution & VaR Thresholds', 'FontSize', 12, 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 8.5);
grid on;

% Panel 2: UQ Variance Reduction Convergence
subplot(1, 2, 2);
loglog(sample_sizes, rmse_std, 'o-', 'LineWidth', 1.8, 'MarkerSize', 6, 'Color', [0.7 0.13 0.13], 'DisplayName', 'Standard MC (O(1/\sqrt{N}))'); hold on;
loglog(sample_sizes, rmse_anti, 's-', 'LineWidth', 1.8, 'MarkerSize', 6, 'Color', [1.0 0.55 0.0], 'DisplayName', 'Antithetic Variates');
loglog(sample_sizes, rmse_cv, '^-', 'LineWidth', 1.8, 'MarkerSize', 6, 'Color', [0.0 0.5 0.5], 'DisplayName', 'Control Variate (Linear)');
ref_line = rmse_std(1) * sqrt(sample_sizes(1) ./ sample_sizes);
loglog(sample_sizes, ref_line, '--', 'LineWidth', 1.4, 'Color', [0.45 0.45 0.45], 'DisplayName', 'O(1/\sqrt{N}) Reference');

ylim([min(rmse_cv) * 0.5, max(rmse_std) * 3.2]);
xlabel('Number of Monte Carlo Paths N', 'FontSize', 11);
ylabel('VaR Estimator RMSE', 'FontSize', 11);
title('UQ Variance Reduction Efficiency', 'FontSize', 12, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 9.0);
grid on;

print(fig, 'portfolio_var_uq_verification_matlab.png', '-dpng', '-r220');
fprintf('\nSaved figure to portfolio_var_uq_verification_matlab.png\n');
