# Latent Market State RL Portfolio — Build Spec

## Goal
Build a scoped-down version of: *learn a latent market representation with a
sequence encoder, feed it to an RL agent that outputs portfolio weights,
compare against a buy-and-hold baseline and a simple HMM regime baseline.*

Optimize for: working end-to-end pipeline + clean evaluation + report,
not maximal model sophistication. A simple thing that runs beats a fancy
thing that half-works.

## Dataset
- Source: Kaggle "S&P 500 stock data" (camnugent/sandp500)
  https://www.kaggle.com/datasets/camnugent/sandp500
- Use 8-10 tickers spanning 2-3 sectors (e.g. tech: AAPL, MSFT, NVDA;
  financials: JPM, GS; consumer: KO, PG; energy: XOM)
- Daily OHLCV, ~5 years
- Chronological split: ~70% train / 15% validation / 15% test (no shuffling —
  this is time series, leakage from the future is the #1 way to invalidate
  results)

## Repo structure
```
project/
  data/
    raw/                  # downloaded CSVs
    processed/            # cleaned, feature-engineered parquet/csv
  src/
    data_pipeline.py       # load, clean, align tickers, engineer features
    encoder.py              # LSTM sequence encoder + training loop
    env.py                  # gym.Env wrapping the portfolio trading logic
    rl_agent.py              # PPO training script (stable-baselines3)
    baselines.py            # buy-and-hold, HMM regime-switching
    evaluate.py              # Sharpe/Sortino/max-drawdown, plots, comparison table
  notebooks/
    exploration.ipynb       # EDA, sanity checks (optional but useful for report)
  reports/
    figures/
  README.md                 # must include dataset link (requirement)
  requirements.txt
```

## Stage 1 — Data pipeline (`data_pipeline.py`)
1. Load per-ticker CSVs, align on trading dates (inner join on date, forward-fill
   small gaps, drop tickers with excessive missing data)
2. Compute features per ticker per day:
   - log return
   - rolling realized volatility (e.g. 20-day)
   - rolling momentum (e.g. 10-day return)
   - volume z-score
3. Output: a single wide dataframe, one row per trading day, columns =
   features x tickers. Save as parquet.
4. Chronological train/val/test split — save index cutoffs, reuse everywhere.

## Stage 2 — Encoder (`encoder.py`)
- Architecture: single LSTM (hidden size 32-64), input = lookback window
  (e.g. last 20 days) of the feature matrix, output = latent vector z_t
  (dim 16-32)
- Training task (auxiliary, self-supervised-ish): predict next-day return
  vector and next-day realized volatility vector from z_t (simple MLP head
  on top of z_t, MSE loss). This is enough to force z_t to encode useful
  state — don't overbuild this.
- Train on train split, validate on val split, save encoder weights.
- Sanity check before moving on: does the loss actually go down? Does z_t
  visually separate different market conditions if you PCA/t-SNE it and
  color by realized volatility? (Good chart for the report.)

## Stage 3 — RL environment (`env.py`)
- Build a `gymnasium.Env`:
  - Observation: z_t (from frozen encoder) + optionally current portfolio
    weights (for state-awareness of the agent's own position)
  - Action: continuous vector of target portfolio weights across the N
    tickers (softmax or simplex projection to ensure they sum to 1;
    include a cash position as one of the "assets" to allow de-risking)
  - Step: move one trading day forward, compute portfolio return net of a
    small flat transaction cost on turnover (even a simple constant like
    5bps per unit of weight change is enough — don't skip this, it's what
    keeps the agent from thrashing)
  - Reward: daily portfolio return, optionally penalized by a rolling
    volatility term (a simple differential-Sharpe-like reward is a nice
    upgrade if time allows; plain return is a fine fallback)
  - Episode: one pass through a contiguous chunk of the train period
    (e.g. 250-day episodes), reset at random start points for the agent to
    see varied market conditions

## Stage 4 — RL agent (`rl_agent.py`)
- Use `stable-baselines3` PPO — don't hand-roll PPO
- Freeze the encoder for the first training run (simpler, faster, more
  stable). Only attempt joint fine-tuning if there's slack time left.
- Train on the training period only, evaluate periodically on validation
- Log episode reward, portfolio Sharpe on validation, save checkpoints

## Stage 5 — Baselines (`baselines.py`)
1. Buy-and-hold equal-weight portfolio across the same tickers
2. HMM regime-switching baseline: fit a 2-3 state Gaussian HMM
   (`hmmlearn`) on aggregate market returns/volatility, define a simple
   rule (e.g. reduce equity exposure in the high-volatility state), this
   gives you the "classical regime detection" comparison point the
   research note calls for
- Both baselines must be evaluated on the exact same test period as the
  RL agent

## Stage 6 — Evaluation (`evaluate.py`)
Compute for RL agent, buy-and-hold, and HMM baseline on the test set:
- Cumulative return
- Sharpe ratio
- Sortino ratio
- Max drawdown
- Turnover (avg daily weight change) — shows if the agent is trading
  sensibly or thrashing
Produce:
- Equity curve plot (all three strategies overlaid)
- Comparison table
- Latent space visualization (PCA/t-SNE of z_t colored by realized
  volatility or by HMM-inferred state, to visually argue "the latent
  space recovers regime-like structure without being told to")

## Fallback plan (use if RL training is unstable or time-constrained by ~day 6)
Freeze the encoder, replace the RL agent with a much simpler policy:
train a small supervised model (e.g. 1-hidden-layer MLP) that maps z_t
directly to portfolio weights, trained to maximize backtested Sharpe via
a differentiable proxy loss, or even just via a grid/random search over a
small rule space conditioned on z_t clusters. This still supports the
core pitch (learned latent state → better allocation than static rules)
and is far less likely to blow up in the time remaining.

## 8-day timeline
- Day 1: data pipeline, EDA, feature engineering, sanity checks
- Day 2-3: encoder training + latent space sanity checks
- Day 4-5: RL environment + PPO training, iterate on reward shaping
- Day 6: baselines (buy-and-hold, HMM) + evaluation script
- Day 7: polish repo, README, write report (methodology, results,
  limitations, future work), start demo video script
- Day 8: record demo video, final repo cleanup, submit

## Deliverables checklist (datathon requirements)
- [ ] Code repository (GitHub, public, with setup instructions in README)
- [ ] Dataset link in README (Kaggle camnugent/sandp500 link above)
- [ ] Report: methodology, results, evaluation, key decisions
      (why LSTM not Transformer, why PPO, why these tickers, limitations)
- [ ] Demo video showing the trained agent / results (equity curve,
      comparison table, latent space plot walkthrough)

## Key libraries
`pandas`, `numpy`, `torch`, `gymnasium`, `stable-baselines3`, `hmmlearn`,
`scikit-learn` (for PCA/t-SNE), `matplotlib`/`plotly` for plots
