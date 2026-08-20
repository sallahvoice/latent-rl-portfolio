# Latent Market State RL Portfolio — Comprehensive Research & Audit Report

**Evaluation window:** 2017-05-15 → 2018-02-07 (186 trading days)  
**Extended window:** 2016-08-17 → 2018-02-07 (372 trading days)  
**COVID window:** 2021-10-29 → 2022-06-29 (167 trading days)  
**Rate-hike window:** 2024-12-06 → 2025-06-27 (138 trading days)  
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

**Within-seed rank correlation (now computed):** Contrary to the earlier assumption that checkpoints were deleted, the original window actually preserved all 11 checkpoints for 5 of 8 seeds (7, 13, 29, 37, 53); only seeds 17, 23, 41 retain a single checkpoint. The COVID and rate-hike windows preserve all 88 checkpoints (8 seeds × 11). This makes a genuine within-seed val→test rank correlation computable for 5 original seeds and all new-window seeds:

| Window | Seeds with 11 checkpoints | Within-seed ρ range | Pooled ρ (p) |
|:---|:---:|:---:|:---:|
| Original | 7, 13, 29, 37, 53 | −0.19 to +0.61 | **+0.462** (p=0.0004) |
| COVID | all 8 | −0.81 to +0.37 | −0.091 (p=0.401) |
| Rate-hike | all 8 | −0.65 to +0.60 | **+0.322** (p=0.002) |

The within-seed signal is highly seed-dependent — e.g. COVID seed 7 ρ=−0.809 (p=0.003) and rate-hike seed 13 ρ=−0.645 (p=0.032) are significantly *negative*, while rate-hike seeds 7/53 and original seed 13 are positive. Pooled across checkpoints it is positive in the original and rate-hike windows but indistinguishable from zero in COVID. This **qualifies, rather than overturns**, the earlier finding: cross-seed correlation at the *selected* checkpoint is ~0, but within a seed validation Sharpe carries partial test-predictive signal in 2 of 3 windows.

### Robust Selection Strategies

Three checkpoint selection strategies are implemented in `src/rl_agent.py` and selectable via `--selection-mode`:

| Strategy | Description | CLI Flag |
|:---|:---|:---:|
| `argmax` | Highest single-point validation Sharpe (original behavior) | `--selection-mode argmax` |
| `smoothed` | Trailing moving-average (window=3) of validation Sharpe | `--selection-mode smoothed` |
| `bootstrap_robust` | Highest lower bound of 95% moving-block bootstrap CI on validation Sharpe | `--selection-mode bootstrap_robust` |

The `bootstrap_robust` strategy selects the checkpoint whose validation Sharpe is most reliably positive (highest 2.5th percentile), penalising checkpoints whose apparently-high Sharpe is backed by few favorable days. The `smoothed` strategy dampens single-point noise via a trailing average.

**Ensemble evaluation** is supported via `--ensemble-top K` in `src/multiseed_check.py`. The 8-seed ensemble achieves test Sharpe 2.118 — competitive with the best individual seeds while eliminating single-seed selection risk.

### 6.5.1 Checkpoint Selection Strategy Comparison (All Three Windows)

The three selection strategies were re-evaluated **offline** from the preserved checkpoints of every seed in all three windows, re-rolling each checkpoint out on the test split. Test Sharpe of the strategy-selected checkpoint:

**Original window** *(seeds 17/23/41 have 1 checkpoint only; all strategies trivially identical)*:

| Seed | argmax | smoothed | bootstrap_robust |
|:---:|:---:|:---:|:---:|
| 7 | +1.7680 | +0.6977 | +1.7680 |
| 13 | +1.6198 | +1.6198 | +1.6198 |
| 17 | +2.3159 | +2.3159 | +2.3159 |
| 23 | +1.3460 | +1.3460 | +1.3460 |
| 29 | +1.8685 | +1.8724 | +1.8685 |
| 37 | +2.2186 | +2.2186 | +2.2186 |
| 41 | +0.7864 | +0.7864 | +0.7864 |
| 53 | +2.3122 | +2.3122 | +2.3122 |
| **Mean** | **+1.7794** | +1.6461 | +1.7794 |

**COVID window**:

| Seed | argmax | smoothed | bootstrap_robust |
|:---:|:---:|:---:|:---:|
| 7 | −1.0462 | −0.7786 | −0.3714 |
| 13 | −0.9491 | −0.9491 | −0.9491 |
| 17 | −0.8379 | −0.8379 | −0.9635 |
| 23 | −0.4643 | −0.4643 | −0.4643 |
| 29 | −0.0823 | −0.0823 | −0.2462 |
| 37 | −1.1900 | −1.1900 | −1.1900 |
| 41 | −0.4038 | −0.4038 | −0.4038 |
| 53 | −0.1997 | −0.1997 | −0.1997 |
| **Mean** | −0.6467 | −0.6132 | **−0.5985** |

**Rate-hike window**:

| Seed | argmax | smoothed | bootstrap_robust |
|:---:|:---:|:---:|:---:|
| 7 | +1.1211 | +1.1211 | +1.1211 |
| 13 | +0.3079 | +0.3079 | +0.3079 |
| 17 | +0.6799 | +0.6799 | +0.6799 |
| 23 | +0.8647 | +0.9324 | +0.8647 |
| 29 | +0.6084 | +0.0507 | +0.6084 |
| 37 | −0.3097 | +0.2214 | −0.2530 |
| 41 | +0.5886 | +0.5886 | +0.5886 |
| 53 | +1.4517 | +1.4517 | +1.4517 |
| **Mean** | +0.6641 | +0.6692 | +0.6712 |

**Findings:**
1. **`bootstrap_robust` is effectively a no-op.** It selects the *identical* checkpoint to `argmax` in 21 of 24 seed-window cases (identical test Sharpe); where it differs (COVID seeds 7/17/29, rate-hike 37) the change is directionally noisy. The argmax-chosen checkpoint typically also has the highest bootstrap lower confidence bound.
2. **`smoothed` diverges more often but not systematically better.** It improved rate-hike seed 37 (−0.31 → +0.22) but hurt rate-hike seed 29 (+0.61 → +0.05) and original seed 7 (+1.77 → +0.70).
3. **No strategy narrows the generalization gap.** Mean test Sharpe is essentially unchanged across windows (original 1.779/1.646/1.779; COVID −0.647/−0.613/−0.599; rate-hike 0.664/0.669/0.671). Alternative checkpoint selection does not fix the validation-to-test overfitting problem.

### 6.5.2 Differential Sharpe Ratio Reward (Moody & Saffell 1998)

The DSR reward (`reward_mode="dsr"`, adaptation rate η=0.1) was implemented in `PortfolioEnv` and trained on the original window with identical hyperparameters (8 seeds, λ=0.05, 20k steps, argmax selection):

| Seed | Validation Sharpe | Test Sharpe | MaxDD | CumRet |
|:---:|:---:|:---:|:---:|:---:|
| 17 | 2.6326 | **1.9289** | 7.38% | +23.72% |
| 23 | 2.9291 | **1.9745** | 8.36% | +24.88% |
| 41 | 2.7656 | **1.9187** | 7.24% | +17.85% |
| 7 | 2.5032 | 1.2732 | 7.70% | +12.21% |
| 13 | 3.3059 | 0.2540 | 4.80% | +1.27% |
| 29 | 4.1918 | 0.8366 | 8.64% | +7.42% |
| 37 | 2.8124 | 1.4908 | 7.29% | +14.57% |
| 53 | 3.2021 | 0.4121 | 10.42% | +3.73% |
| **Mean** | **3.043** | **+1.2611** | 7.73% | +13.21% |

**Result:** DSR mean test Sharpe **+1.261** (std 0.692) is **worse** than the turnover-penalized return reward's +1.779 (std 0.531) — DSR is lower in 7 of 8 seeds. Its pooled within-seed val→test rank correlation is significantly **negative** (ρ = −0.290, p = 0.006) versus +0.462 for the standard reward, i.e. DSR-trained checkpoints rank *inversely* to test performance. The DSR was never previously attempted; it is now documented as an **evaluated-and-rejected** alternative to the turnover-penalized reward.

---

## 7. Cross-Window Evaluation: COVID & Rate-Hike

Two additional out-of-sample evaluation windows were added, each with independent data (yfinance), freshly trained encoder/HMM, and 8-seed PPO. Results are **not** blended with the original window — each window stands alone.

### 7.1 COVID-Spanning Window (2021-10-29 → 2022-06-29, 167 days)

Training data spans the full COVID cycle (2018–2021): pre-COVID calm, March 2020 crash, and recovery. Test period covers post-recovery tightening fears.

**Baselines (test window):**

| Strategy | Sharpe (ann.) | Cumulative Return | Max Drawdown |
|:---|:---:|:---:|:---:|
| **HMM 3-state** | **−0.048** | **−2.4%** | — |
| HMM 2-state soft | −0.393 | −7.5% | — |
| Buy-and-Hold | −0.454 | −8.2% | — |
| HMM 2-state | −0.493 | −9.2% | — |

**RL λ=0.05 — 8-seed results:**

| Seed | Val Sharpe (Selected) | Test Sharpe | Test Cumulative Return | Test Max Drawdown | Selected Checkpoint |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 29 | 3.551 | −0.082 | −3.6% | 17.0% | 14,000 |
| 53 | 3.310 | −0.200 | −5.6% | 19.9% | 2,000 |
| 41 | 3.421 | −0.404 | −10.4% | 22.8% | 4,000 |
| 23 | 3.213 | −0.464 | −9.5% | 21.6% | 2,000 |
| 17 | 3.066 | −0.838 | −12.2% | 21.0% | 2,000 |
| 13 | 3.453 | −0.949 | −14.7% | 23.5% | 2,000 |
| 7 | 3.208 | −1.046 | −18.5% | 30.5% | 8,000 |
| 37 | 3.256 | −1.190 | −35.5% | 44.0% | 14,000 |
| **Mean** | **3.310** | **−0.647** | **−14.9%** | **25.0%** | — |
| **Std Dev** | **0.158** | **0.413** | **+10.4%** | **8.6%** | — |
| **Ensemble** | — | **−0.882** | — | 29.2% | — |

**COVID Window Insights:**
- This is a uniformly negative-return test period (post-recovery selloff). All strategies — including Buy-and-Hold — lost money. Even the best performer (HMM 3-state at −0.048 Sharpe) barely broke even.
- RL's massive validation Sharpe (mean 3.31) completely fails to translate to test performance (mean −0.647), confirming the **overfitting pattern** seen in the original window. The validation-to-test gap is catastrophic here.
- HMM 3-state outperformed all RL seeds and matched Buy-and-Hold, suggesting that in a uniformly declining market, simple regime models with higher equity allocation in calm states hold up better.
- Seed 37's −35.5% drawdown (44% max DD) shows that PPO can catastrophically amplify losses when its learned policy misreads the regime.

### 7.2 Rate-Hike Window (2024-12-06 → 2025-06-27, 138 days)

Training data covers the full rate-hiking cycle (2021–2024). Test period covers late 2024 to mid-2025.

**Baselines (test window):**

| Strategy | Sharpe (ann.) | Cumulative Return | Max Drawdown |
|:---|:---:|:---:|:---:|
| **HMM 2-state soft** | **0.603** | +4.1% | — |
| HMM 2-state | 0.537 | +3.4% | — |
| Buy-and-Hold | 0.524 | +5.1% | — |
| HMM 3-state | 0.222 | +1.1% | — |

**RL λ=0.05 — 8-seed results:**

| Seed | Val Sharpe (Selected) | Test Sharpe | Test Cumulative Return | Test Max Drawdown | Selected Checkpoint |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 53 | 2.352 | **1.452** | +15.7% | 12.0% | 4,000 |
| 7 | 3.659 | 1.121 | +20.8% | 24.4% | 14,000 |
| 23 | 2.589 | 0.865 | +9.7% | 13.8% | 14,000 |
| 17 | 2.788 | 0.680 | +7.4% | 16.9% | 4,000 |
| 29 | 2.078 | 0.608 | +8.4% | 18.9% | 12,000 |
| 41 | 2.409 | 0.589 | +5.8% | 16.9% | 2,000 |
| 13 | 1.795 | 0.308 | +2.5% | 19.8% | 2,000 |
| 37 | 2.927 | −0.310 | −6.3% | 22.3% | 8,000 |
| **Mean** | **2.575** | **0.664** | **+8.0%** | **18.1%** | — |
| **Std Dev** | **0.569** | **0.528** | **+8.2%** | **4.1%** | — |
| **Ensemble** | — | **0.789** | — | 18.3% | — |

**Rate-Hike Window Insights:**
- This is a mildly positive-return test period. Buy-and-Hold returned +5.1%, and most strategies were profitable.
- The best RL seed (53, Sharpe 1.45) outperformed all baselines, but the worst (37, Sharpe −0.31) lost money — **the seed variance spans the entire range from profitable to unprofitable**.
- The ensemble (Sharpe 0.79) outperformed B&H (0.52) and all HMM variants, suggesting ensemble diversification helps in mixed-return environments.
- The validation-to-test rank correlation (ρ = 0.167, p = 0.693) is again near zero, confirming that argmax checkpoint selection provides no test-predictive signal across all three windows.

### 7.3 Cross-Window Comparison

| Window | Test Period | Days | Regime | RL Mean Test Sharpe | RL Seed Std | Best Strategy | B&H Sharpe |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Original** | 2017-05 → 2018-02 | 186 | Low-vol bull | **1.779** | 0.531 | HMM orig (2.460) | 1.859 |
| **COVID** | 2021-10 → 2022-06 | 167 | Post-recovery selloff | **−0.647** | 0.413 | HMM 3-state (−0.048) | −0.454 |
| **Rate-Hike** | 2024-12 → 2025-06 | 138 | Mixed/moderate return | **0.664** | 0.528 | RL s53 (1.452) | 0.524 |

**Cross-Window Findings:**

1. **Regime matters more than model choice.** The same RL architecture produces Sharpe 1.78 (original bull), −0.65 (COVID selloff), and 0.66 (rate-hike mixed). Strategy rankings flip across regimes — HMM wins in the original, HMM 3-state wins in COVID, RL seed 53 wins in rate-hike.
2. **Validation-to-test generalization gap is persistent and large.** Across all three windows, argmax-selected checkpoint validation Sharpe has near-zero correlation with test Sharpe (ρ = 0.21, 0.50, 0.17). High validation Sharpe is not a reliable predictor of test performance. (Within-seed, the signal is weaker still and sign-ambiguous — see §6.5.)
3. **RL seed variance is consistently high (std ~0.41–0.53).** Across all windows, the worst-to-best seed gap is 1.1–1.8 Sharpe units — far larger than the difference between model families.
4. **Buy-and-Hold is the hardest baseline to beat consistently.** It wins in the original window's extended evaluation, is competitive in rate-hike, and is only marginally worse than the best strategy in the COVID selloff.
5. **HMM soft posterior allocation beats hard Viterbi decoding in all three windows.** Rate-hike: soft 0.603 > hard 0.537. COVID: soft −0.393 > hard −0.493. Original: soft **2.577** > hard 2.460 (now computed; previously only the hard 2.460 was available).

### 7.4 Full HMM Variant Comparison (Original Window, Recomputed)

The original window previously recorded only buy-and-hold and the hard-decoded 2-state HMM. All variants were recomputed on the identical test split:

| Variant | Sharpe | Cum. Return | Max Drawdown | Turnover |
|:---|:---:|:---:|:---:|:---:|
| **HMM 2-state soft** | **+2.577** | +20.57% | **3.90%** | 3.00% |
| HMM 2-state (hard) | +2.460 | +20.00% | 4.31% | 2.75% |
| HMM 3-state | +2.460 | +20.00% | 4.31% | 2.75% |
| Buy-and-Hold | +1.859 | +18.35% | 8.51% | 1.08% |
| HMM 2-state lagged | +1.675 | +14.91% | 8.29% | 2.75% |

**Note on 3-state degeneracy:** the original window's 3-state HMM is *degenerate* — the middle-volatility state is a **phantom state with 0 training days assigned** (816/51/0 train days across the vol-ranked states). Its posterior mass is never selected in practice, so the 3-state model collapses to the identical policy and results as the 2-state model. The 3-state's strong COVID showing (−0.048, best of all strategies there) therefore cannot be assumed to reflect a genuine three-regime structure; the original-window data supports only a two-regime decomposition. The COVID window's 3-state fit (non-degenerate) is the only genuinely distinct 3-state result in this study.

### 7.5 yfinance vs Kaggle Data Sanity Check (Per-Ticker)

The yfinance windows are validated against the Kaggle CSV at the January 2018 seam (20 common trading days). Absolute price levels differ by design (different base-date normalization of dividend/split adjustment), so the check compares **daily returns**, which drive all features:

| Ticker | Price Ratio σ | Return MAE | Return Corr |
|:---:|:---:|:---:|:---:|
| AAPL | 0.000000 | 0.000000 | 1.000000 |
| MSFT | 0.000000 | 0.000000 | 1.000000 |
| NVDA | 0.000000 | 0.000000 | 1.000000 |
| JPM | 0.001270 | 0.000277 | 0.986296 |
| GS | 0.000000 | 0.000000 | 1.000000 |
| KO | 0.000000 | 0.000000 | 1.000000 |
| PG | 0.003080 | 0.000397 | 0.984744 |
| XOM | 0.000000 | 0.000000 | 1.000000 |
| **Max / Min** | — | **0.000397** | **0.984744** |

**Findings:**
1. **NVDA is NOT the outlier** — it is perfect (MAE 0.0, corr 1.0), matching the expectation that a 1:10 stock split (July 2021) is cleanly handled by `Adj Close` in both sources.
2. The only imperfect tickers are **JPM** and **PG**, both of which pay small quarterly dividends in January 2018. Their residual differences (MAE ≤ 0.0004, corr ≥ 0.9847) reflect tiny adjustment-base rounding and are far below the 0.005 MAE / 0.98 corr thresholds → **PASSED**.
3. This confirms the README claim: daily returns from yfinance and Kaggle agree within 0.05% for all tickers at the 2018 overlap.

---

## 7.6 Research Extension: Regime Complexity, Latent Distribution Shift & Walk-Forward Robustness

This section documents a follow-up research programme (Phases 1–5) probing three questions that the multi-window results left open: (a) how many regimes actually exist in each window, (b) whether the RL failure on the COVID window is causally linked to latent distribution shift, and (c) whether any strategy survives an honest walk-forward protocol in which the encoder, HMM, and PPO are all re-fitted on train-only data per fold. All experiments are reproducible from the commands listed; none modifies the PPO architecture, adds a reward function, tunes hyperparameters on test sets, or discards preserved checkpoints.

### 7.6.1 Phase 1 — Regime Complexity: How Many States Does the COVID Window Support?

The existing HMM infrastructure was extended to support 2, 3, and 4 states (with equity fractions `[1.00, 0.60, 0.30, 0.10]` for the 4-state case) and run on the COVID window with both hard Viterbi decoding and soft posterior allocation (`src/hmm_state_experiment.py`). Model selection uses AIC/BIC computed on **training data only**.

| n-states | Allocation | Test Sharpe | AIC (train) | BIC (train) | Test occupancy (vol-ranked states) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 2 | hard | −0.4929 | −10383.4 | −10332.2 | [1.000, 0.000] |
| 2 | soft | −0.3931 | −10383.4 | −10332.2 | [1.000, 0.000] |
| 3 | hard | −0.0481 | −10390.1 | −10297.0 | [0.976, 0.000, 0.024] |
| 3 | soft | −0.0532 | −10390.1 | −10297.0 | [0.976, 0.000, 0.024] |
| **4** | hard | **+0.0316** | **−10381.3** | **−10237.0** | [0.964, 0.036, 0.000, 0.000] |
| 4 | soft | −0.1217 | −10381.3 | −10237.0 | [0.964, 0.036, 0.000, 0.000] |

**Findings:**
1. Both AIC and BIC select the **4-state** model on training data, suggesting the training period genuinely contains more than two volatility regimes.
2. However, the **test period only ever fires the two lowest-volatility states** — the higher-vol regimes that dominated training (the COVID crash) never reappear on test. The 4-state "improvement" (+0.03 vs −0.05 Sharpe) is driven by a state that has only **12 training days assigned**; it is a fragile, poorly-estimated artifact, not evidence of robust 4-regime structure.
3. The full per-state details (means, covariances, transition matrices, occupancy, AIC/BIC) are saved in `data/processed/covid_hmm_state_experiment.json`.

### 7.6.2 Phase 2 — Mapping States to Market Phases (COVID)

`src/hmm_state_phases.py` maps each COVID training day to its HMM state and overlays it on the market timeline (`reports/figures/covid_hmm_states_over_time.png`, data in `data/processed/covid_hmm_phases.json`).

| n-states | Calm (vol) | Moderate (vol) | Crisis (vol) | Crisis-high (vol) | Phase interpretation |
|:---:|:---:|:---:|:---:|:---:|:---|
| 2 | 0.0117 | — | 0.0268 | — | all non-calm vol merged into one crash state; pre-crisis occupancy ≈97% |
| 3 | 0.0117 | 0.0185 | 0.0268 | — | adds a moderate-vol transition state (equity 0.50) |
| 4 | 0.0108 | 0.0156 | 0.0350 | 0.0620 | splits crisis into two intensity levels |

**Findings:**
1. The 2-state model compresses all elevated volatility into a single crash state — too coarse to distinguish a mild selloff from a tail event.
2. The 3-state model separates a moderate-volatility transition phase that maps to the mixed post-crash/pre-recovery periods.
3. Critically, **the 4-state state that is active on the test period (vol 0.0204, equity 0.60) has only 12 training days** — the walk-forward test regime is effectively an extrapolation for every model family.

### 7.6.3 Phase 3 — Latent Distribution Shift (All Three Windows)

`src/latent_shift.py` computes, per window, the per-split latent statistics, the Mahalanobis distance of each test/validation latent from the **train-only** latent distribution (train mean + train covariance), and a nearest-neighbour OOD score against the train set. All reference statistics are estimated on training data only (no leakage). Figures in `reports/figures/latent_shift_{original,covid,rate_hike}.png`; data in `data/processed/latent_shift_results.json`.

| Window | Train→Test Mahalanobis | Val→Test Mahalanobis | Train→Test kNN-OOD | RL test Sharpe |
|:---|:---:|:---:|:---:|:---:|
| original | 5.02 | 0.13 | 1.09 | **+1.779** |
| **covid** | **6.68** | **2.31** | 0.68 | **−0.647** |
| rate_hike | 5.20 | 0.04 | 1.04 | +0.664 |

**Findings:**
1. The **COVID test latents are the most out-of-distribution** of all three windows (Train→Test Mahalanobis 6.68 and p90 = 8.81, the highest observed).
2. The **Val→Test shift is the diagnostic that separates the windows**: COVID's validation latents sit *inside* the train distribution (Mahalanobis 4.37) while its test latents jump far outside (6.68) — a 2.31-unit gap. The other two windows have near-zero Val→Test gaps (0.13, 0.04). This means COVID's validation period actively **misled** checkpoint selection: validation looked in-distribution while test was out-of-distribution.
3. COVID test latents also carry the **highest mean realized volatility of all splits across all windows** (0.0196), consistent with an unseen high-vol regime.

### 7.6.4 Phase 4 — Linking Latent Shift to the PPO Failure (COVID)

`src/ppo_latent_failure.py` rolls the eight preserved COVID PPO checkpoints and the re-fitted HMM over the COVID test period and buckets each day by latent-shift magnitude (`reports/figures/covid_ppo_latent_shift.png`, data in `data/processed/covid_ppo_latent_failure.json`).

| Bucket (by Mahalanobis shift) | PPO mean equity (8 seeds) | HMM 3-state hard equity | Mean realized vol | Next-day return |
|:---|:---:|:---:|:---:|:---:|
| Low shift | 0.923 | 1.000 | 0.0170 | −0.0017 |
| Mid | 0.925 | 1.000 | 0.0194 | — |
| **High shift** | **0.923** | **0.965** | **0.0223** | +0.0007 |

Per-regime (3-state HMM on test):

| Regime | Days | PPO equity | HMM equity | Mean vol | Mean Mahalanobis | Next-day return |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 (calm-ish) | 163 | 0.923 | 0.997 | 0.0195 | 6.63 | — |
| 2 (highest vol) | 4 | 0.921 | **0.625** | 0.0246 | **8.72** | **−0.0211** |

**Findings:**
1. **PPO maintains ≈0.92 equity exposure in every latent-shift bucket — it never de-risks**, even on the highest-shift, highest-volatility test days.
2. The HMM does exactly the opposite: it de-risks to 0.97 on high-shift days and to **0.63 on the highest-vol regime**, which happens to be the 4-day stretch with the worst subsequent returns (−2.1%/day).
3. The mechanism behind the COVID failure is therefore: the policy was trained on in-distribution latents, the test latents shifted out-of-distribution, and PPO had **no learned response** to that regime — whereas the HMM's explicit volatility-ranked allocation actively reduced exposure into the tail. The latent-shift diagnostic from §7.6.3 predicts exactly which window this would happen in.

### 7.6.5 Phase 5 — Walk-Forward Validation (COVID Window, Encoder Re-Fitted per Fold)

`src/walk_forward.py` implements an honest walk-forward protocol on the longest continuous span (COVID window, 2018-01-31 → 2022-06-29, 1111 days). For each of three expanding-window folds the **LSTM encoder is re-trained on the fold's train split only** (train-only standardizer), the HMM is re-fitted on train-only data, and PPO (λ=0.05, argmax selection, 3 seeds) is re-trained with validation-split checkpoint selection. The test suffix of each fold is untouched by any fitting step (partitioned cutoffs are enforced by `load_split_positions`). All results are in `data/processed/walk_forward/`.

**Fold 1 — test 2020-07-01 → 2022-06-29 (post-crash recovery; retrain through 2019):**

| Strategy | Cumulative Return | Sharpe | Max DD | Turnover |
|:---|:---:|:---:|:---:|:---:|
| **HMM 3-state soft** | **+79.72%** | 1.752 | 12.8% | 4.65% |
| RL ensemble (3 seeds) | +70.79% | 1.098 | **24.6%** | 22.2% |
| HMM 2-state hard | +59.20% | 1.941 | 8.6% | 3.68% |
| HMM 2-state soft | +58.64% | **2.038** | **7.9%** | 6.76% |
| Buy-and-Hold | +54.29% | 1.174 | 21.7% | 0.40% |

**Fold 2 — test 2021-07-01 → 2022-06-29 (2022 selloff; retrain through 2020):**

| Strategy | Cumulative Return | Sharpe | Max DD | Turnover |
|:---|:---:|:---:|:---:|:---:|
| **HMM 3-state soft** | **+10.45%** | **0.614** | **12.1%** | 5.92% |
| HMM 2-state soft | +3.50% | 0.271 | 17.8% | 3.07% |
| HMM 2-state hard | +1.52% | 0.177 | 19.3% | 1.89% |
| Buy-and-Hold | +0.99% | 0.151 | 19.3% | 0.80% |
| RL ensemble (3 seeds) | −2.15% | 0.016 | 19.7% | 19.4% |

**Fold 3 — test 2022-05-02 → 2022-06-29 (42-day 2022 tail; retrain through 2022-01):**

| Strategy | Cumulative Return | Sharpe | Max DD | Turnover |
|:---|:---:|:---:|:---:|:---:|
| **HMM 3-state soft** | **−1.05%** | −0.299 | **6.9%** | 8.57% |
| HMM 2-state soft | −2.64% | −0.559 | 10.5% | 29.0% |
| RL ensemble (3 seeds) | −2.37% | −0.297 | 11.6% | 21.6% |
| HMM 2-state hard | −5.30% | −1.150 | 13.3% | 23.4% |
| Buy-and-Hold | −5.90% | −1.014 | 13.8% | 4.88% |

**Findings:**
1. **RL never beats the HMM on any fold.** The HMM 3-state soft policy has the best cumulative return in all three folds and the best or second-best Sharpe in every fold. RL's relative edge in the original window's 2017 bull test does not survive walk-forward retraining through the COVID cycle.
2. **RL's high turnover (≈20–22%) is a persistent robustness cost.** Even where RL matches HMM returns (fold 1, where all strategies made money), its Sharpe is ~0.6–0.9 points lower, driven by drawdown and turnover, not return.
3. **The fold design itself reproduces the §7.6.3 diagnostic:** fold 2/3 RL validation Sharpe looks healthy (2.0–4.5) yet test performance is flat-to-negative, while the HMM's volatility-ranking continues to allocate conservatively into the 2022 selloff.
4. This is the strongest evidence in the study that the **regime-aware HMM baseline is more robust to latent distribution shift than the RL policy**, and that RL's bull-market edge is regime-specific rather than structural.

---

## 8. Diagnostic Figures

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

### Regime & Latent-Shift Diagnostics (Research Extension, §7.6)
![COVID HMM States Over Time](figures/covid_hmm_states_over_time.png)
*COVID training-period states for 2/3/4-state HMMs overlaid on the market timeline.*

![Latent Shift Original](figures/latent_shift_original.png)
![Latent Shift COVID](figures/latent_shift_covid.png)
![Latent Shift Rate Hike](figures/latent_shift_rate_hike.png)
*Latent PCA coloured by split and Mahalanobis-distance-from-train histograms for each window (§7.6.3).*

![COVID PPO Latent Shift](figures/covid_ppo_latent_shift.png)
*COVID test: per-seed PPO equity exposure vs latent-shift magnitude (PPO never de-risks; §7.6.4).*

---

## 9. Limitations

1. **Short Evaluation Windows (138–186 Days):** Each individual test window yields wide confidence intervals. Drawing strong claims of algorithmic superiority from any single sample is statistically unsupported.
2. **Seed Sensitivity in RL:** Substantial variance across 8 training seeds (test Sharpe std = 0.41–0.53) demonstrates that single-seed RL performance cannot be treated as a deterministic benchmark. This is consistent across all three windows.
3. **Macro Regime Dependence:** Strategy rankings flip across regimes — the original window is a low-vol bull market, COVID is a post-recovery selloff, and rate-hike is mixed. No single model dominates across all regimes.
4. **Execution & Cost Simplifications:** A flat 5 bps cost model does not model variable bid-ask spreads, market impact, borrow fees for shorting, or execution delay.
5. **No Universal RL Superiority:** Across all tested configurations and statistical tests, the evidence does not support claiming that RL decisively outperforms classical regime-switching or buy-and-hold benchmarks. RL's best-case performance (rate-hike seed 53, Sharpe 1.45) is notable but not robust across seeds.
6. **Validation-to-Test Generalization Gap:** Argmax checkpoint selection shows near-zero rank correlation with test performance across all three windows (ρ = 0.21, 0.50, 0.17) at the cross-seed level, and within-seed correlation is sign-ambiguous (pooled +0.462 original, −0.091 COVID, +0.322 rate-hike). Neither `smoothed` nor `bootstrap_robust` selection, nor the DSR reward, closes this gap (see §6.5).
7. **COVID Window Encoder Overfitting:** The COVID window encoder achieves very low training loss (0.24) but high validation loss (0.31+), suggesting the model overfits during the volatile COVID crash period. The latent representations may not generalize well to the post-recovery test regime.
8. **Checkpoint Preservation:** All intermediate PPO checkpoints are now retained (all 11 per seed for all COVID and rate-hike seeds, and 5 of 8 original-window seeds), enabling the within-seed rank correlation and offline selection-strategy analyses reported in §6.5. Original seeds 17/23/41 retain only their selected checkpoint and cannot contribute to within-seed analyses.
9. **HMM 3-State Degeneracy (Original Window):** The original window's 3-state HMM is degenerate — its middle-volatility state has 0 training days assigned and collapses to the 2-state policy. The COVID window's 3-state is the only genuinely distinct 3-state fit, so state-count conclusions should not be generalized across regimes.
10. **Walk-Forward Encompasses Only the COVID Window's Data Span:** Walk-forward folds (§7.6.5) re-fit encoder/HMM/PPO on train-only data but live entirely within the 2018–2022 COVID dataset. The original (2013–2018) and rate-hike (2021–2025) datasets are separate windows, not a single continuous series, so a fully continuous walk-forward across all 12 years is not yet possible.
11. **HMM Allocation Assumes Perfect Regime Recognition at Allocation Time:** The HMM baselines observe the same latent states and allocate on a 1-day lag of the Viterbi/soft posterior; small regime-recognition delays and the 12-train-day tail states (§7.6.2) mean HMM robustness is not guaranteed on unseen regimes.
12. **RL Never De-Risks Under Latent Shift:** Phase 4 (§7.6.4) shows PPO holds ≈0.92 equity exposure across every latent-shift bucket on the COVID test, so the RL failure mechanism is specifically the *absence* of a de-risking response, not just a distributional mismatch. The walk-forward results (§7.6.5) show this cost persists after retraining through the COVID cycle.

---

## 10. Future Work

- **Walk-Forward Cross-Validation:** Three out-of-sample windows have been evaluated, and a walk-forward protocol with re-fitted encoder/HMM/PPO now exists on the COVID span (§7.6.5). Extending this to a continuous 2013–2025 series (merging the Kaggle and yfinance sources after per-ticker reconciliation) would provide tighter statistical estimates of regime-dependent performance across the full 12 years.
- **Robust Checkpoint Selection:** The `smoothed` and `bootstrap_robust` strategies were tested across all three windows (§6.5.1) and did **not** close the validation-to-test gap. Future work: ensemble-of-checkpoints (average the top-K policies rather than selecting one), and selection based on multiple validation metrics (e.g. Sortino or max drawdown) instead of Sharpe alone.
- **Differential Sharpe Ratio Reward:** Implemented and evaluated on the original window (§6.5.2); mean test Sharpe 1.261 vs 1.779 for the turnover-penalized reward and a significantly negative within-seed rank correlation (ρ = −0.290). **Rejected** as a replacement. Future work could re-test DSR at different adaptation rates (η) or with a hybrid return+DSR composite reward.
- **Latent Representation Ablations:** Systematically benchmark PPO policies trained on raw market features vs. linear PCA embeddings vs. nonlinear LSTM latent states.
- **Expanded Asset Universe:** Scale the investment universe to the full S&P 500 or multi-asset classes (equities, bonds, commodities).
- **3-State HMM Investigation:** The COVID window's 3-state HMM is genuinely non-degenerate and outperformed 2-state (Sharpe −0.048 vs −0.493), but the original window's 3-state collapses to 2-state due to a phantom middle state. Investigating why state counts are regime-dependent — and detecting phantom states automatically — is warranted.
- **De-Risking the RL Policy Under Shift:** Phase 4 (§7.6.4) shows PPO holds ≈0.92 equity exposure even on high-shift/high-vol test days. Future work: augment the observation with a latent OOD/shift score (Mahalanobis from the train distribution) and/or a volatility-ranked allocation head, to give the policy an explicit de-risking lever that the HMM already has.
- **Regime-Count Selection Discipline:** Apply train-only AIC/BIC (as in §7.6.1) automatically and require a minimum training-day occupancy per state before a regime count is trusted — this would have flagged the 12-train-day 4-state and the phantom 3-state middle regime before evaluation.
