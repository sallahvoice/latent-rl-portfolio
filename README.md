# Latent Market State RL Portfolio

An end-to-end quantitative portfolio allocation system that learns continuous, low-dimensional market representations via an LSTM sequence encoder and trains a Proximal Policy Optimization (PPO) reinforcement learning agent on frozen latent representations. Evaluated across an 8-asset equity + cash portfolio under realistic 5 bps transaction costs and compared against classical benchmarks (Buy-and-Hold and a 2-State Gaussian Hidden Markov Model regime-switching strategy).

---

## Dataset

### Original Window (2013–2018)
- **Source:** Kaggle S&P 500 Stock Data — [`camnugent/sandp500`](https://www.kaggle.com/datasets/camnugent/sandp500)
- **Scope:** ~5 years of daily OHLCV data across 8 tickers in 4 distinct sectors:
  - *Technology:* `AAPL`, `MSFT`, `NVDA`
  - *Financials:* `JPM`, `GS`
  - *Consumer Goods:* `KO`, `PG`
  - *Energy:* `XOM`
- **Chronological Partitions (no shuffling, zero lookahead leakage):**
  - **Train:** 2013-03-11 → 2016-08-16 (867 trading days)
  - **Validation:** 2016-08-17 → 2017-05-12 (186 trading days)
  - **Test:** 2017-05-15 → 2018-02-07 (186 trading days)

### New Windows (2018–2025) — Pulled via yfinance
- **Source:** Pulled programmatically via the [`yfinance`](https://github.com/ranaroussi/yfinance) library (v1.6). This is standard public financial data — there is no static hosted dataset URL to link. The data is fetched live from Yahoo Finance at runtime and saved as CSV.
- **Tickers:** `AAPL`, `MSFT`, `NVDA`, `JPM`, `GS`, `KO`, `PG`, `XOM` (same 8 tickers, 4 sectors)
- **Pull date:** 2026-08-20
- **Adjustment:** `Adj Close` (dividend/split adjusted) is used, matching the Kaggle CSV semantics. A sanity check confirms that daily returns from both sources agree within 0.05% for all tickers at the Jan 2018 overlap.

#### COVID-spanning Window
- **Data range pulled:** 2018-01-01 → 2022-06-30
- **Chronological Partitions:**
  - **Train:** 2018-01-31 → 2021-03-03 (777 trading days)
  - **Validation:** 2021-03-04 → 2021-10-28 (167 trading days)
  - **Test:** 2021-10-29 → 2022-06-29 (167 trading days)
- **Regime:** Pre-COVID calm, March 2020 crash, and recovery all in training data; test period covers late 2021 to mid-2022 (post-recovery tightening fears).

#### Rate-Hike Window
- **Data range pulled:** 2021-10-01 → 2025-06-30
- **Chronological Partitions:**
  - **Train:** 2021-10-29 → 2024-05-20 (642 trading days)
  - **Validation:** 2024-05-21 → 2024-12-05 (138 trading days)
  - **Test:** 2024-12-06 → 2025-06-27 (138 trading days)
- **Regime:** Tightening cycle and aftermath; test period covers Dec 2024 to Jun 2025.

---

## Repository Structure

```text
.
├── data/
│   ├── raw/                 # Downloaded Kaggle S&P 500 CSV (all_stocks_5yr.csv, excluded from git)
│   └── processed/           # Feature Parquet, split cutoffs, frozen latent states, checkpoints & logs
├── reports/
│   ├── figures/             # Figures: loss curves, PCA projections, PPO training logs, equity curves
│   └── report.md            # Comprehensive research report (methodology, results, ablations, limitations)
├── src/
│   ├── data_pipeline.py     # Stage 1: Ingest CSV, clean, align 8 tickers, engineer 4 features/ticker, split
│   ├── encoder.py           # Stage 2: LSTM sequence encoder + auxiliary return/vol predictive head
│   ├── env.py               # Stage 3: Gymnasium PortfolioEnv with simplex projection & 5 bps cost model
│   ├── rl_agent.py          # Stage 4: PPO training & validation Sharpe checkpoint selection
│   ├── baselines.py         # Stage 5: Equal-weight Buy-and-Hold & Gaussian HMM regime-switching baselines
│   ├── evaluate.py          # Stage 6: Test evaluation, performance metrics, and comparison figures
│   ├── statistical_tests.py # Stage 7: Moving-block bootstrap CIs, PSR, and hypothesis testing
│   ├── multiseed_check.py   # Multi-seed robustness check (seeds 17, 23, 41)
│   ├── selection_mode_compare.py  # Offline argmax/smoothed/bootstrap_robust checkpoint selection comparison
│   ├── run_dsr_original.py  # DSR-reward (Moody & Saffell) PPO comparison on the original window
│   ├── run_window.py        # Full pipeline runner for new evaluation windows (yfinance)
│   ├── run_crisis_exposure.py  # A/B/C crisis-exposure experiment runner (staged CLI)
│   ├── partc_train.py       # Risk-aware observation augmentation ablation (drawdown state)
│   ├── extended_eval.py     # 372-day extended window evaluation
│   ├── hmm_state_experiment.py  # Research: 2/3/4-state HMM × hard/soft on COVID with AIC/BIC
│   ├── hmm_state_phases.py      # Research: map HMM states to market phases over time
│   ├── latent_shift.py          # Research: latent distribution-shift diagnostics (all windows)
│   ├── ppo_latent_failure.py    # Research: PPO vs HMM exposure under latent shift (COVID)
│   └── walk_forward.py          # Research: walk-forward validation (encoder re-fit per fold)
├── tests/
│   ├── test_data_pipeline.py    # Unit tests for data alignment, feature sanity, and splits
│   ├── test_encoder.py          # Unit tests for LSTM shapes, temporal lookback windows, and state scaling
│   ├── test_env.py              # Unit tests for PortfolioEnv step/reset, turnover costs, and cash vertex
│   ├── test_rl_agent.py         # Unit tests for validation rollouts, degeneracy checks, and checkpoint picking
│   ├── test_statistical_tests.py # Unit tests for bootstrap CIs and Probabilistic Sharpe Ratio
│   └── test_crisis_exposure.py   # Chronology/leakage + configuration tests for the A/B/C experiment
├── project_spec.md          # Original project build specification
├── requirements.txt         # Pinned Python package dependencies
└── README.md                # Project documentation and reproduction guide
```

---

## Setup

### Prerequisites
- **Python:** 3.10 to 3.13 (tested on Python 3.13)
- **OS:** Linux, macOS, or Windows

### Installation
```bash
# Clone the repository
git clone https://github.com/username/latent-rl-portfolio.git
cd latent-rl-portfolio

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## How to Reproduce

Run the end-to-end pipeline in sequence:

### 1. Data Pipeline & Feature Engineering (Stage 1)
```bash
# Process local CSV if present in data/raw/all_stocks_5yr.csv:
python src/data_pipeline.py --input data/raw/all_stocks_5yr.csv

# Or automatically download via kagglehub:
python src/data_pipeline.py --download
```
*Outputs: `data/processed/market_features.parquet`, `split_cutoffs.json`, `data_summary.json`.*

### 2. Train LSTM Predictive Encoder (Stage 2)
```bash
python src/encoder.py
```
*Outputs: `data/processed/latent_states.parquet`, `encoder.pt`, `reports/figures/encoder_loss_curves.png`, `reports/figures/latent_states_test_pca.png`.*

### 3. Environment Sanity Checks & Unit Tests (Stage 3)
```bash
# Run environment simulation checks
python src/env.py

# Run the complete test suite
python -m unittest discover -s tests -v
```

### 4. Train PPO Agent with Turnover Regularization (Stage 4)
```bash
# Train headline regularized policy (lambda=0.05)
python src/rl_agent.py --turnover-penalty 0.05 --output-dir data/processed/lambda_0.05 --figures-dir reports/figures/lambda_0.05

# (Optional) Train ablation variants:
python src/rl_agent.py --turnover-penalty 0.01 --output-dir data/processed/lambda_0.01 --figures-dir reports/figures/lambda_0.01
python src/rl_agent.py --turnover-penalty 0.0 --output-dir data/processed --figures-dir reports/figures
```

### 5. Fit & Run Classical Baselines (Stage 5)
```bash
# Fit 2-state Gaussian HMM on train split and run Buy-and-Hold on test split
python src/baselines.py --hmm-states 2 --output data/processed/baselines_results.json

# (Optional) Run with strict lag-1 features (zero lookahead):
python src/baselines.py --hmm-states 2 --lag-features
```

### 6. Full Test Evaluation & Comparison (Stage 6)
```bash
python src/evaluate.py \
  --checkpoint data/processed/lambda_0.05/ppo_checkpoints/ppo_frozen_latent_2000_steps.zip \
  --hmm-states 2 \
  --extra-checkpoints "RL λ=0.01:data/processed/lambda_0.01/ppo_checkpoints/ppo_frozen_latent_2000_steps.zip" "RL λ=0.05:data/processed/lambda_0.05/ppo_checkpoints/ppo_frozen_latent_2000_steps.zip"
```
*Outputs: `data/processed/evaluation_results.json`, `data/processed/test_comparison_table.csv`, `reports/figures/equity_curves.png`, `reports/figures/latent_space_hmm.png`, `reports/figures/latent_space_vol.png`.*

### 7. Statistical Uncertainty, Multi-Seed & Multi-Period Audits
```bash
# Full Moving-Block Bootstrap, PSR, and multi-period hypothesis testing:
python src/statistical_tests.py

# Multi-seed variance audit across seeds 17, 23, 41:
python src/multiseed_check.py

# 372-day extended window evaluation (2016-08-17 → 2018-02-07):
python src/extended_eval.py
```
*Outputs: `data/processed/statistical_analysis.json`, `multiseed_results.json`, `extended_eval_results.json`, `reports/figures/equity_curves_extended.png`.*

### 8. New Evaluation Windows (COVID & Rate-Hike)
```bash
# COVID-spanning window (data pulled via yfinance, 2018–2022):
python src/run_window.py --window covid

# Rate-hike window (data pulled via yfinance, 2021–2025):
python src/run_window.py --window rate_hike

# Resume from existing intermediate results (skip completed seeds/stages):
python src/run_window.py --window covid --resume
```
*Each window runs the full pipeline end-to-end: data pull → feature engineering → LSTM encoder training → baselines (B&H, HMM 2-state, 2-state lagged, 2-state soft posterior, 3-state) → 8-seed PPO → ensemble evaluation. Results are saved under `data/processed/windows/<window_name>/`.*

### 9. Research Extension: Regime Complexity, Latent Shift & Walk-Forward Robustness
```bash
# Phase 1: 2/3/4-state HMM × hard/soft on COVID, with train-only AIC/BIC model selection:
python src/hmm_state_experiment.py --window covid

# Phase 2: map HMM states to market phases over time (state-sequence figure):
python src/hmm_state_phases.py --window covid

# Phase 3: latent distribution-shift diagnostics (Mahalanobis + kNN-OOD vs train, per window):
python src/latent_shift.py

# Phase 4: PPO vs HMM exposure under latent shift on COVID test (preserved checkpoints):
python src/ppo_latent_failure.py

# Phase 5: walk-forward validation (encoder re-fit per fold, 3 expanding folds):
python src/walk_forward.py --total-timesteps 20000 --seeds 13,17,37
```
*Outputs: `data/processed/covid_hmm_state_experiment.json`, `data/processed/covid_hmm_phases.json`, `data/processed/latent_shift_results.json`, `data/processed/covid_ppo_latent_failure.json`, `data/processed/walk_forward/walk_forward_summary.json`, plus figures under `reports/figures/` (see report §7.6).*

### 10. Crisis-Exposure A/B/C Experiment

Distinguishes the effect of **more historical data** from the effect of **explicit 2008-crisis exposure** on the latent encoder. All three variants use the identical held-out COVID test window and identical architecture, hyperparameters, seeds, and evaluation procedure. Only the encoder training span differs.

**Data availability:** `data/raw/yfinance_extended_2005_2025.csv` provides all 8 tickers with zero missing rows from **2005-01-03 → 2025-06-27** (5154 trading days each). After the 20-day feature warm-up the earliest usable feature date is **2005-02-01**.

**Variants** (all share train_end 2021-03-03, validation 2021-03-04 → 2021-10-28, test 2021-10-29 → 2022-06-29):

| Label | Variant | Encoder span | Train rows | Val rows | Test rows | Content |
|:---:|:---|:---|:---:|:---:|:---:|:---|
| A | `short_history` | 2018-01-31 → 2022-06-29 | 777 | 167 | 167 | Existing short-history encoder (COVID window baseline) |
| B | `long_normal` | 2009-03-10 → 2022-06-29 | 3017 | 167 | 167 | 12y history, **excludes** the 2008 crisis |
| C | `long_crisis` | 2005-02-01 → 2022-06-29 | 4049 | 167 | 167 | 17y history, **includes** the 2008 crisis |

**Leakage rules (enforced by `tests/test_crisis_exposure.py`):** the test window (≥ 2021-10-29) never enters encoder training, feature scaling (standardizer fit on train only), HMM fitting (train only), PPO training, checkpoint selection, or hyperparameter selection. All splits are gapless and chronological.

**Fixed configuration (identical to the existing COVID window):** 8 PPO seeds `[7, 13, 17, 23, 29, 37, 41, 53]`; turnover penalty λ = 0.05; encoder lookback 20 / hidden 48 / latent 24 / prediction-hidden 48 / lr 1e-3 / 80 epochs / batch 64 / seed 7; PPO lr 3e-4 / n_steps 512 / batch 64 / 20k timesteps / eval every 2k / γ 0.99 / GAE 0.95 / ent 0.01 / seed 17; 5 bps transaction costs; argmax checkpoint selection.

**Staged runner (each stage is resumable; nothing is overwritten):**
```bash
# 1. Build extended features + the three variant splits (cheap, already done)
python src/run_crisis_exposure.py prepare

# 2. Train the LSTM encoder for one or all variants (resumable)
python src/run_crisis_exposure.py encoder --variant long_crisis --device cuda

# 3. 8-seed PPO training (resumable per seed; the expensive step)
python src/run_crisis_exposure.py ppo --variant all --device cuda --resume
python src/run_crisis_exposure.py ppo --variant long_normal --device cuda --resume

# 4. COVID test-window evaluation (per-seed + HMM/B&H baselines + ensemble)
python src/run_crisis_exposure.py eval --variant all

# 5. Latent Mahalanobis/kNN shift diagnostics
python src/run_crisis_exposure.py latent --variant all

# 6. Volatility-vs-equity-exposure analysis
python src/run_crisis_exposure.py exposure --variant all

# 7. Cross-variant statistics + figures (bootstrap CIs)
python src/run_crisis_exposure.py report
```

**Outputs:** per-variant artifacts under `data/processed/windows/short_history/`, `data/processed/windows/long_normal/`, `data/processed/windows/long_crisis/`; cross-variant summary at `data/processed/windows/crisis_exposure/run_abc_summary.json`; figures under `reports/figures/crisis_exposure/run_abc_*.png`. Existing windows (`covid/`, `crisis_exposure/B_covid/`, `B_norm/`, `C_covid/`, `C_norm/`) are left untouched.

**Expected workload (CPU):** encoder ~1–3 min per variant; PPO ~22–38 s per seed → ~3–5 min per variant, ~10–20 min total for all 24 runs. Run the PPO stage on a Colab GPU (`--device cuda`) to cut this to minutes. No results are reported here — the experiment is infrastructure-complete and awaiting the training runs.

---

## Key Results

### Final Performance Comparison Table
*Held-out test set: 2017-05-15 → 2018-02-07 (186 trading days). 5 bps transaction costs applied. 95% CIs from Moving-Block Bootstrap (10k replications, 5-day block size).*

| Strategy | Cumulative Return (95% CI) | Annualized Sharpe [95% CI] | Annualized Sortino | Max Drawdown [95% CI] | Mean Daily Turnover | Selected Checkpoint |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **RL λ=0.05** *(seed 17 run)* | **24.2%** `[+3.9%, +49.9%]` | **2.316** `[0.426, 5.614]` | **3.222** | **8.2%** `[2.3%, 13.7%]` | **8.6%** | **2,000 steps** |
| **HMM Regime (original)** | 20.0% `[+4.6%, +39.8%]` | 2.460 `[0.607, 5.177]` | 3.514 | 4.3% `[2.4%, 9.2%]` | 2.8% | N/A |
| **RL λ=0.01** *(ablation)* | 18.9% `[+2.2%, +40.8%]` | 2.097 `[0.297, 5.467]` | 2.894 | 7.4% `[1.8%, 12.8%]` | 9.1% | 2,000 steps |
| **Buy-and-Hold** | 18.4% `[-1.1%, +42.6%]` | 1.859 `[-0.029, 5.118]` | 2.495 | 8.5% `[2.6%, 15.0%]` | 1.1% | N/A |
| **HMM Regime (lagged)** | 14.9% `[-3.2%, +39.4%]` | 1.675 `[-0.259, 5.146]` | 2.311 | 8.3% `[2.4%, 15.7%]` | 2.8% | N/A |
| **Vanilla PPO (λ=0)** | 10.9% `[-4.9%, +30.1%]` | 1.190 `[-0.451, 3.890]` | 1.623 | 7.8% `[2.3%, 14.5%]` | 16.9% | 6,000 steps |

> **Multi-Seed Distribution (RL λ=0.05 across 8 seeds):** Test Sharpe spans **0.79 to 2.32** (mean = **1.779**, std = **0.531**). Seed 17 sits at the upper tail of this distribution; no single seed is representative of expected outcomes.

### Headline Findings
1. **Sharpe Differences are Small Relative to Sampling Uncertainty:** On the 186-day test window, the 95% bootstrap confidence interval for the Sharpe difference between RL (seed 17) and HMM spans **[-0.922, +1.134]** ($p = 0.7822$). Individual 95% CIs span ~4 to 5 Sharpe units.
2. **RL is Highly Seed-Sensitive:** Training PPO across random seeds yields large variance (test Sharpe std = 0.531 across 8 seeds on the original window), whereas HMM regime inference is deterministic given fixed training parameters.
3. **HMM Drawdown Dynamics Depend on Timing:** Under same-day feature observation, HMM de-risks on crash days (4.3% MaxDD); under strict lag-1 execution without lookahead, HMM experiences an 8.3% MaxDD matching RL (8.2%) and Buy-and-Hold (8.5%).
4. **Turnover Regularization Improves Generalization:** A turnover penalty ($\lambda = 0.05$) reduces validation-to-test performance degradation from −51.8% in vanilla PPO to −15.7% and halves daily turnover.

For full research discussions, multi-period evaluations, and bootstrap distributions, see the **[Research Report](reports/report.md)**.

---

## Limitations

- **Short Test Period (186 Days):** A single 186-day chronological window in a low-volatility bull market generates high sampling uncertainty. The two additional windows (COVID, rate-hike) remain short (138–167 days).
- **RL Seed Variance:** Outcomes vary widely by initialization seed (Sharpe 0.79–2.32 on the original window; std 0.41–0.53 across all three windows); single runs must not be presented as general algorithm benchmarks.
- **Limited Universe & Macro Regimes:** Covers 8 equity tickers across three windows (2013–2018 original, 2018–2022 COVID, 2021–2025 rate-hike). All three are equity-only US large-cap periods; other asset classes and multi-decade histories are unmeasured.
- **Execution Simplifications:** Flat 5 bps transaction costs do not model variable bid-ask spreads, slippage, or short borrow fees.
- **No Claim of Universal RL Superiority:** The empirical evidence does not support claiming that RL decisively outperforms classical regime-switching or Buy-and-Hold strategies. This holds across all three windows, the alternative checkpoint-selection strategies, the DSR reward, and the walk-forward experiment (report §7.6.5), where the HMM 3-state soft policy had the best cumulative return in every fold and RL never beat the HMM.
- **RL Never De-Risks Under Latent Shift:** On the COVID test, PPO holds ≈0.92 equity exposure even on the highest latent-shift, highest-volatility days, whereas the HMM actively reduces exposure into the tail (report §7.6.4).
- **Walk-Forward Confined to 2018–2022:** The walk-forward folds re-fit encoder/HMM/PPO on train-only data but live within the COVID dataset's span; a fully continuous 2013–2025 walk-forward awaits a merged Kaggle+yfinance series.

---

## License

This project is open source and available under the [MIT License](https://opensource.org/licenses/MIT).
