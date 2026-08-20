# Latent Market State RL Portfolio

An end-to-end quantitative portfolio allocation system that learns continuous, low-dimensional market representations via an LSTM sequence encoder and trains a Proximal Policy Optimization (PPO) reinforcement learning agent on frozen latent representations. Evaluated across an 8-asset equity + cash portfolio under realistic 5 bps transaction costs and compared against classical benchmarks (Buy-and-Hold and a 2-State Gaussian Hidden Markov Model regime-switching strategy).

---

## Dataset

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
│   ├── multiseed_check.py   # Multi-seed robustness check (seeds 17, 23, 41)
│   ├── partc_train.py       # Risk-aware observation augmentation ablation (drawdown state)
│   └── extended_eval.py     # 372-day extended window evaluation
├── tests/
│   ├── test_data_pipeline.py # Unit tests for data alignment, feature sanity, and splits
│   ├── test_encoder.py       # Unit tests for LSTM shapes, temporal lookback windows, and state scaling
│   ├── test_env.py           # Unit tests for PortfolioEnv step/reset, turnover costs, and cash vertex
│   └── test_rl_agent.py      # Unit tests for validation rollouts, degeneracy checks, and checkpoint picking
├── project_spec.md          # Original project build specification
├── requirements.txt         # Pinned Python package dependencies
└── README.md                # Project documentation and reproduction guide
```

---

## Setup

### Prerequisites
- **Python:** 3.10 to 3.13 (tested on Python 3.13.11)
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
```

### 6. Full Test Evaluation & Comparison (Stage 6)
```bash
python src/evaluate.py \
  --checkpoint data/processed/lambda_0.05/ppo_checkpoints/ppo_frozen_latent_2000_steps.zip \
  --hmm-states 2 \
  --extra-checkpoints "RL λ=0.01:data/processed/lambda_0.01/ppo_checkpoints/ppo_frozen_latent_2000_steps.zip" "RL λ=0.05:data/processed/lambda_0.05/ppo_checkpoints/ppo_frozen_latent_2000_steps.zip"
```
*Outputs: `data/processed/evaluation_results.json`, `data/processed/test_comparison_table.csv`, `reports/figures/equity_curves.png`, `reports/figures/latent_space_hmm.png`, `reports/figures/latent_space_vol.png`.*

### 7. Multi-Seed & Extended Window Robustness (Optional)
```bash
# Multi-seed variance audit across seeds 17, 23, 41:
python src/multiseed_check.py

# 372-day extended window evaluation (2016-08-17 → 2018-02-07):
python src/extended_eval.py
```

---

## Key Results

### Final Performance Comparison Table
*Held-out test set: 2017-05-15 → 2018-02-07 (186 trading days). 5 bps transaction costs applied.*

| Strategy | Cumulative Return | Annualized Sharpe | Annualized Sortino | Max Drawdown | Mean Daily Turnover | Selected Checkpoint |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **HMM Regime (2-State)** | 20.0% | **2.460** *(deterministic)* | **3.514** | **4.3%** | **2.8%** | N/A |
| **RL λ=0.05** *(seed 17 run)* | **24.2%** | **2.316** | **3.222** | **8.2%** | **8.6%** | **2,000 steps** |
| **RL λ=0.01** *(ablation)* | 18.9% | 2.097 | 2.894 | 7.4% | 9.1% | 2,000 steps |
| **Buy-and-Hold** | 18.4% | 1.859 | 2.495 | 8.5% | 1.1% | N/A |
| **Vanilla PPO (λ=0)** | 10.9% | 1.190 | 1.623 | 7.8% | 16.9% | 6,000 steps |

> **Multi-Seed Distribution (λ=0.05 across seeds 17, 23, 41):** Test Sharpe spans **0.79 to 2.32** (mean ≈ 1.48, std ≈ 0.77). Seed 17 sits near the top of this distribution.

### Honest Headline Findings
1. **RL and HMM are statistically indistinguishable on Sharpe:** On the single 186-day test window, the top RL policy (Sharpe 2.316) and the 2-state Gaussian HMM (Sharpe 2.460) differ by only 0.144 Sharpe units, which is well within standard sampling error.
2. **HMM is substantially more capital-efficient:** The HMM baseline achieves roughly half the maximum drawdown of the RL agents (4.3% vs 8.2%) by actively de-risking into cash during elevated volatility regimes, maintaining a highly defensive risk profile.
3. **RL results are highly seed-sensitive:** Training PPO across multiple random seeds reveals substantial outcome variance (test Sharpe std = 0.77), whereas HMM inference is deterministic and stable given train-fitted parameters.
4. **Turnover regularization is essential for RL generalization:** Adding a turnover penalty ($\lambda = 0.05$) reduces validation-to-test performance collapse from −51.8% in vanilla PPO to −15.7%, curbing excessive portfolio churn.

For the complete analysis, diagnostic plots, latent space geometry, and extended window evaluations, read the **[Full Report](reports/report.md)**.

---

## Limitations

- **Single Time-Series Split:** Evaluation relies on a single 186-day chronological test window in a historically low-volatility bull market. Walk-forward cross-validation is needed to establish regime-invariant robustness.
- **Seed Variance in RL:** High sensitivity across training seeds highlights that single-seed RL results cannot be treated as deterministic benchmarks.
- **No Significance Testing:** A single 186-step sample lacks statistical power for block-bootstrap hypothesis testing between top models.
- **Simplified Execution Model:** A flat 5 bps cost model does not incorporate dynamic bid-ask spreads, liquidity constraints, or short-borrowing fees.

See [Section 5 in `reports/report.md`](reports/report.md#5-limitations) for full discussion.

---

## License

This project is open source and available under the [MIT License](https://opensource.org/licenses/MIT).

