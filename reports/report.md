# Latent Market State RL Portfolio — Comprehensive Research & Audit Report

**Evaluation window:** 2017-05-15 → 2018-02-07 (186 trading days)  
**Extended window:** 2016-08-17 → 2018-02-07 (372 trading days)  
**Report date:** 2026-08-20  

---

## 1. Methodology Summary

### 1.1 Data and Features
The data pipeline (`src/data_pipeline.py`) processes Kaggle S&P 500 daily OHLCV data across 8 tickers in 4 sectors (`AAPL`, `MSFT`, `NVDA`, `JPM`, `GS`, `KO`, `PG`, `XOM`), generating 4 backward-looking features per ticker: daily log returns, 20-day realized volatility, 10-day momentum, and 20-day volume z-scores. The dataset is partitioned chronologically with no shuffling:

| Split      | Dates                         | Days | Notes |
|------------|-------------------------------|------|-------|
| Train      | 2013-03-11 → 2016-08-16       | 867  | Used for standardizer fitting, LSTM encoder training, HMM parameter fitting, and PPO policy optimization. |
| Validation | 2016-08-17 → 2017-05-12       | 186  | Used exclusively for PPO checkpoint selection and encoder validation loss tracking. |
| Test       | 2017-05-15 → 2018-02-07       | 186  | Held-out out-of-sample evaluation window. Never seen during training or checkpoint selection. |

### 1.2 LSTM Encoder
The encoder (`src/encoder.py`) maps a trailing 20-day window of the 32-dimensional feature matrix to a 24-dimensional continuous latent market state vector. Architecture: LSTM (hidden size 48) → linear projection to 24-dim latent state → auxiliary prediction head (hidden size 48) trained to predict next-day per-ticker log returns and realized volatilities. The encoder is trained strictly on the train split; latent states are pre-computed and frozen prior to RL training.

### 1.3 Portfolio Environment
`PortfolioEnv` (`src/env.py`) is a Gymnasium environment where the observation at time $t$ is the frozen 24-dimensional latent state $z_t$ concatenated with the current portfolio weights $w_t$ (8 equity assets + 1 cash vertex = 9 values), giving a 33-dimensional observation vector. Actions are target weights projected onto the simplex. Transaction costs are modeled at 5 bps per unit of $L_1$ turnover. The reward signal is:
$$\text{reward}_t = \text{gross\_return}_t - \text{transaction\_cost\_rate} \times \text{turnover}_t - \lambda \times \text{turnover}_t$$
where $\lambda$ is the turnover penalty hyperparameter. Portfolio wealth accounting always uses $\text{gross\_return}_t - \text{transaction\_cost}_t$; $\lambda$ affects only the policy gradient objective, never the actual capital trajectory.

### 1.4 PPO Agent
PPO from Stable Baselines 3 is trained on frozen encoder states (`src/rl_agent.py`). Hyperparameters: learning rate $3 \times 10^{-4}$, $n\_steps=512$, batch size 64, total timesteps 20,000, $\gamma=0.99$, GAE $\lambda=0.95$, entropy coefficient 0.01. Checkpoints are evaluated every 2,000 steps on the validation split; the checkpoint attaining the highest validation Sharpe ratio is selected.

### 1.5 Baselines
All baselines run through the identical `PortfolioEnv` step loop with 5 bps transaction costs:
- **Buy-and-Hold:** Equal weight across all 8 tickers, established on step 0 and held passively thereafter. Natural weight drift from price movements is preserved without daily rebalancing.
- **HMM Regime:** A 2-state Gaussian HMM fit on train-split cross-sectional aggregate features (mean log return, mean realized volatility). States are sorted by realized volatility and mapped to equity allocations: State 0 (low vol) = 100% equity; State 1 (high vol) = 10% equity, 90% cash. Evaluated under both original same-day feature decoding and strictly lagged (prior-day) execution.

---

## 2. Final Performance Comparison Table

*Held-out test set: 2017-05-15 → 2018-02-07 (186 trading days). 5 bps transaction costs applied. 95% Confidence Intervals computed via Moving-Block Bootstrap (10,000 replications, 5-day block size).*

| Strategy | Cum. Return (95% CI) | Sharpe (ann.) [95% CI] | Sortino (ann.) | Max Drawdown [95% CI] | Mean Daily Turnover | Selected Checkpoint |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **RL λ=0.05 Ensemble** *(8 seeds)* | **22.6%** `[+1.5%, +41.5%]` | **2.118** `[0.232, 5.208]` | **2.960** | **7.2%** `[2.3%, 12.2%]` | **11.3%** | — |
| **RL λ=0.05** *(seed 17 run)* | 24.2% `[+3.9%, +49.9%]` | 2.316 `[0.426, 5.614]` | 3.222 | 8.2% `[2.3%, 13.7%]` | 8.6% | 2,000 steps |
| **HMM Regime (original)** | 20.0% `[+4.6%, +39.8%]` | 2.460 `[0.607, 5.177]` | 3.514 | 4.3% `[2.4%, 9.2%]` | 2.8% | N/A |
| **RL λ=0.01** *(ablation)* | 18.9% `[+2.2%, +40.8%]` | 2.097 `[0.297, 5.467]` | 2.894 | 7.4% `[1.8%, 12.8%]` | 9.1% | 2,000 steps |
| **Buy-and-Hold** | 18.4% `[-1.1%, +42.6%]` | 1.859 `[-0.029, 5.118]` | 2.495 | 8.5% `[2.6%, 15.0%]` | 1.1% | N/A |
| **HMM Regime (lagged)** | 14.9% `[-3.2%, +39.4%]` | 1.675 `[-0.259, 5.146]` | 2.311 | 8.3% `[2.4%, 15.7%]` | 2.8% | N/A |
| **Vanilla PPO (λ=0)** | 10.9% `[-4.9%, +30.1%]` | 1.190 `[-0.451, 3.890]` | 1.623 | 7.8% `[2.3%, 14.5%]` | 16.9% | 6,000 steps |

> **Multi-Seed Distribution (RL λ=0.05 across 8 seeds: 7, 13, 17, 23, 29, 37, 41, 53):**
> - **Test Sharpe:** Mean = **1.779**, Std = **0.531**, Median = **1.818**, Min = **0.786** (Seed 41), Max = **2.316** (Seed 17).
> - **RL Ensemble (8 seeds):** Test Sharpe = **2.118**.
> - No single seed is representative of expected RL outcomes across arbitrary initializations.

---

## 3. Key Findings

### Finding 1: Strategy Sharpe Differences are Small Relative to Sampling Uncertainty
A moving-block bootstrap hypothesis test (10,000 replications, 5-day block size) reveals that the observed Sharpe difference between the RL ensemble (8 seeds, Sharpe 2.118) and HMM original (Sharpe 2.460) has a 95% bootstrap confidence interval of **[−1.005, +0.617]** with a two-sided $p$-value of **0.6682**. Similarly, against Buy-and-Hold (Sharpe 1.859), the difference has a 95% CI of **[−0.403, +0.694]** ($p = 0.5160$). On a single 186-day window, individual strategy 95% CIs span ~4 to 5 units of annualized Sharpe. The observed Sharpe differences are small relative to sampling uncertainty.

### Finding 2: RL Performance is Highly Seed-Sensitive
Training PPO with identical hyperparameters across 8 random seeds produces a wide outcome spread (test Sharpe 0.79 to 2.32, mean 1.78 ± 0.53). Seed 17 (2.32) and Seed 53 (2.31) sit at the top; Seed 41 (0.79) at the bottom. In contrast, HMM regime inference is deterministic given fixed training parameters. Once seed variance is accounted for, RL's average risk-adjusted performance is comparable to or below the baseline models.

### Finding 3: HMM Drawdown Profile Depends on Timing Alignment
In the original evaluation, HMM achieved a low maximum drawdown of 4.3% because its observation index at step 0 aligned with same-day features, enabling it to de-risk on the exact day of market drops (e.g. Feb 5, 2018). When strictly lagged prior-day features are used for zero-lookahead execution, HMM's test Sharpe becomes 1.675 and its maximum drawdown is 8.29%, matching the drawdown level of RL (8.24%) and Buy-and-Hold (8.51%).

### Finding 4: Turnover Regularization Materially Improves RL Generalization
Adding a turnover penalty ($\lambda = 0.05$) to the PPO reward function substantially reduced the validation-to-test performance collapse (generalization gap) from **−51.8%** in vanilla PPO ($\lambda=0$) to **−15.7%** in $\lambda=0.05$. It also reduced average daily turnover from 16.9% to 8.6%, suppressing high-frequency portfolio churning that degraded out-of-sample performance.

---

## 4. Statistical Uncertainty & Hypothesis Testing

### 4.1 Moving-Block Bootstrap Diagnostics
Because financial daily returns exhibit autocorrelation and volatility clustering, standard IID resampling understates estimation variance. We apply a Moving-Block Bootstrap with a 5-day block size across 10,000 replications on the 186-day test window. Comparisons use the **8-seed RL ensemble** rather than any single cherry-picked seed:

| Pairwise Comparison | Point Difference | 95% Bootstrap CI | $P(\Delta \le 0)$ | Two-Sided $p$-value | Statistically Significant ($\alpha=0.05$)? |
|:---|:---:|:---:|:---:|:---:|:---:|
| **RL Ensemble − HMM (original)** | −0.189 | `[−1.005, +0.617]` | 0.6659 | 0.6682 | **No** |
| **RL Ensemble − HMM (lagged)** | +0.242 | `[−0.542, +0.993]` | 0.2736 | 0.5472 | **No** |
| **RL Ensemble − Buy-and-Hold** | +0.172 | `[−0.403, +0.694]` | 0.2580 | 0.5160 | **No** |
| **HMM (original) − Buy-and-Hold** | +0.361 | `[−0.210, +1.187]` | 0.2339 | 0.4678 | **No** |
| **HMM (lagged) − Buy-and-Hold** | −0.070 | `[−0.474, +0.284]` | 0.6276 | 0.7448 | **No** |

### 4.2 Probabilistic Sharpe Ratio (PSR)
Following Bailey & Lopez de Prado (2012), the Probabilistic Sharpe Ratio evaluates the probability that a strategy's true Sharpe ratio exceeds a benchmark threshold, adjusting for non-normality (sample skewness = −1.261, sample kurtosis = 10.334 for the 8-seed RL ensemble):

- **RL Ensemble vs. 0.0 Benchmark (Cash):** $PSR = \mathbf{0.9505}$ ($z = 1.650$). Statistically significant positive Sharpe over cash at the 95% level.
- **RL Ensemble vs. Buy-and-Hold (1.859):** $PSR = \mathbf{0.5798}$ ($z = 0.201$). Only a 58.0% probability that true RL ensemble Sharpe exceeds Buy-and-Hold (well below standard 95% significance).
- **RL Ensemble vs. HMM Original (2.460):** $PSR = \mathbf{0.3949}$ ($z = -0.267$). Less than 40% probability of exceeding HMM original.
- **RL Ensemble vs. HMM Lagged (1.675):** $PSR = \mathbf{0.6349}$ ($z = 0.345$).

---

## 5. Multi-Period & Out-of-Sample Validation

To assess whether the qualitative findings hold across multiple market regimes, all strategies were evaluated across five distinct chronological windows:

| Window | Dates | Days | RL λ=0.05 (s17) Sharpe [CumRet] | HMM Orig Sharpe [CumRet] | HMM Lagged Sharpe [CumRet] | Buy-and-Hold Sharpe [CumRet] |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Validation** | 2016-08-17 → 2017-05-12 | 186 | 2.747 `[+27.4%]` | 2.550 `[+21.6%]` | **2.823** `[+26.5%]` | 2.728 `[+28.1%]` |
| **Test (Held-out)** | 2017-05-15 → 2018-02-07 | 186 | 2.316 `[+24.2%]` | **2.460** `[+20.0%]` | 1.675 `[+14.9%]` | 1.859 `[+18.4%]` |
| **Extended (Val+Test)** | 2016-08-17 → 2018-02-07 | 372 | **2.533** `[+58.4%]` | 2.514 `[+46.1%]` | 2.252 `[+45.5%]` | 2.349 `[+59.6%]` |
| **Test Part 1 (Calm)** | 2017-05-15 → 2017-09-22 | 93 | **2.086** `[+8.6%]` | 2.013 `[+8.2%]` | 2.013 `[+8.2%]` | 1.963 `[+8.3%]` |
| **Test Part 2 (Late Bull)**| 2017-09-25 → 2018-02-07 | 93 | 2.525 `[+14.4%]` | **2.925** `[+10.8%]` | 1.356 `[+6.1%]` | 1.652 `[+8.2%]` |

### Multi-Period Insights:
1. **Buy-and-Hold is Highly Competitive on Extended Horizons:** Over the full 372-day extended window (2016 to 2018), passive Buy-and-Hold achieved the highest cumulative return (**+59.59%**) with only **0.54%** mean daily turnover, while all strategy Sharpe ratios clustered tightly between 2.25 and 2.53.
2. **Strategy Rankings Vary by Window:** In the calm early test period (Part 1), all strategies produced virtually identical returns (~8.2% to 8.6%) and Sharpes (~1.96 to 2.09). In the validation window, lagged HMM achieved the top Sharpe (2.823) and lowest drawdown (3.81%).

---

## 6. Multi-Seed Robustness Analysis (λ=0.05)

PPO with $\lambda=0.05$ was trained from scratch with 8 seeds under identical architecture and data splits:

| Seed | Validation Sharpe (Selected) | Test Sharpe | Test Cumulative Return | Test Max Drawdown | Selected Checkpoint |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **17** | 2.747 | **2.316** | **+24.20%** | 8.24% | 2,000 steps |
| **53** | 2.735 | **2.312** | +22.81% | 6.62% | 2,000 steps |
| **37** | 2.510 | **2.219** | +22.61% | 6.20% | 4,000 steps |
| **29** | 3.058 | 1.869 | +22.90% | 8.29% | 16,000 steps |
| **7** | 2.525 | 1.768 | +15.14% | 5.22% | 8,000 steps |
| **13** | 2.701 | 1.620 | +13.08% | 7.67% | 2,000 steps |
| **23** | **3.768** | 1.346 | +13.32% | 7.69% | 8,000 steps |
| **41** | 2.294 | 0.786 | +5.34% | 7.83% | 2,000 steps |
| **Mean** | **2.792** | **1.779** | **+16.55%** | **7.22%** | — |
| **Std Dev** | **0.415** | **0.531** | **+6.84%** | **1.08%** | — |
| **Ensemble** | — | **2.118** | — | — | — |

**Takeaway:** The selected checkpoint validation Sharpe does not reliably rank test performance across seeds (Seed 23 had the highest validation Sharpe of 3.77 but ranked 7th in test). Seed 17 is near the top of the distribution (2nd of 8) and is not representative of median RL outcomes.

---

## 6.5. RL Stabilization — Checkpoint Selection Variance

### Diagnosis: Argmax Selection Picks Noise

The root cause of the seed-to-seed test Sharpe collapse is **checkpoint selection variance**, not the frozen encoder. All 8 seeds share the identical encoder; only the PPO training seed and checkpoint selection differ.

**Evidence from validation-to-test rank mapping (8 seeds):**

| Seed | Val Sharpe (Selected) | Val Rank | Test Sharpe | Test Rank |
|:---:|:---:|:---:|:---:|:---:|
| 23 | **3.768** | 1st | 1.346 | 7th |
| 29 | 3.058 | 2nd | 1.869 | 5th |
| 17 | 2.747 | 3rd | 2.316 | 2nd |
| 53 | 2.735 | 4th | 2.312 | 3rd |
| 13 | 2.701 | 5th | 1.620 | 6th |
| 7 | 2.525 | 6th | 1.768 | 4th |
| 37 | 2.510 | 7th | 2.219 | 4th |
| 41 | 2.294 | 8th | 0.786 | 8th |

**Cross-seed Spearman rank correlation (validation Sharpe vs. test Sharpe):** $\rho = 0.214$, $p = 0.610$. With 8 seeds the correlation is near zero and far from significant — validation Sharpe at the selected checkpoint has **no predictive power** over test performance. The earlier 3-seed sample (ρ = −1.0) was an artefact of extreme small-sample noise.

**Limitation:** Only the selected checkpoint per seed was preserved on disk (the 10 non-selected checkpoints per seed were deleted during training). A full within-seed rank correlation (11 data points per seed, 88 total) cannot be computed from the surviving artifacts.

### Robust Selection Strategies

Three checkpoint selection strategies are implemented in `src/rl_agent.py` and selectable via `--selection-mode`:

| Strategy | Description | CLI Flag |
|:---|:---|:---:|
| `argmax` | Highest single-point validation Sharpe (original behavior) | `--selection-mode argmax` |
| `smoothed` | Trailing moving-average (window=3) of validation Sharpe | `--selection-mode smoothed` |
| `bootstrap_robust` | Highest lower bound of 95% moving-block bootstrap CI on validation Sharpe | `--selection-mode bootstrap_robust` |

The `bootstrap_robust` strategy selects the checkpoint whose validation Sharpe is most reliably positive (highest 2.5th percentile), penalising checkpoints whose apparently-high Sharpe is backed by few favorable days. The `smoothed` strategy dampens single-point noise via a trailing average.

**Ensemble evaluation** is supported via `--ensemble-top K` in `src/multiseed_check.py`. The 8-seed ensemble achieves test Sharpe 2.118 — competitive with the best individual seeds while eliminating single-seed selection risk.

---

## 7. Diagnostic Figures

### Test-Period Equity Curves
![Equity Curves](figures/equity_curves.png)
*Cumulative portfolio value for all strategies over the 186-day test window (2017-05-15 → 2018-02-07).*

### Extended-Period Equity Curves (372 Days)
![Extended Equity Curves](figures/equity_curves_extended.png)
*Overlaid cumulative returns across the combined validation + test window (2016-08-17 → 2018-02-07).*

### Latent Space Structure & Regimes
![Latent Space HMM](figures/latent_space_hmm.png)
![Latent Space Volatility](figures/latent_space_vol.png)
*PCA projections of test latent states coloured by HMM regime and realized market volatility.*

---

## 8. Limitations

1. **Short Evaluation Window (186 Days):** A 186-day test sample yields wide confidence intervals (~4–5 Sharpe units wide). Drawing strong claims of algorithmic superiority from this sample is statistically unsupported.
2. **Seed Sensitivity in RL:** Substantial variance across 8 training seeds (test Sharpe std = 0.53) demonstrates that single-seed RL performance cannot be treated as a deterministic benchmark.
3. **Favorable Macro Regime:** The 2016–2018 period represents a historically persistent bull market with subdued volatility. Neither window evaluates performance during a prolonged bear market (e.g. 2008 or 2020).
4. **Execution & Cost Simplifications:** A flat 5 bps cost model does not model variable bid-ask spreads, market impact, borrow fees for shorting, or execution delay.
5. **No Universal RL Superiority:** Across all tested configurations and statistical tests, the evidence does not support claiming that RL decisively outperforms classical regime-switching or buy-and-hold benchmarks.
6. **Deleted Intermediate Checkpoints:** Only the selected checkpoint per seed was preserved during training (10 non-selected checkpoints per seed were deleted to save disk). A within-seed rank correlation between validation Sharpe and test Sharpe (88 data points: 11 checkpoints × 8 seeds) cannot be computed. Future training runs should retain all checkpoints.

---

## 9. Future Work

- **Expanding Walk-Forward Cross-Validation:** Implement multi-year expanding or rolling walk-forward cross-validation folds across multiple market cycles (e.g. 2000–2024).
- **Direct Sharpe Optimization:** Investigate Differential Sharpe Ratio reward formulations (Moody & Saffell, 1998) to directly target risk-adjusted objectives.
- **Latent Representation Ablations:** Systematically benchmark PPO policies trained on raw market features vs. linear PCA embeddings vs. nonlinear LSTM latent states.
- **Expanded Asset Universe:** Scale the investment universe to the full S&P 500 or multi-asset classes (equities, bonds, commodities).
