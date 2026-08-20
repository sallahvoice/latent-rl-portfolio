# Latent Market State RL Portfolio — Stage 6 Report

**Evaluation window:** 2017-05-15 → 2018-02-07 (186 trading days)
**Report date:** 2026-08-19

---

## 1. Methodology Summary

### 1.1 Data and Features

The data pipeline (`src/data_pipeline.py`) processes Kaggle S&P 500 daily OHLCV data for 8 tickers, producing a wide feature matrix with four engineered features per ticker: log returns, 20-day realized volatility, 10-day momentum, and 20-day volume z-scores. The dataset is split chronologically with no shuffling:

| Split      | Dates                         | Days |
|------------|-------------------------------|------|
| Train      | 2013-03-11 → 2016-08-16       | 867  |
| Validation | 2016-08-17 → 2017-05-12       | 186  |
| Test       | 2017-05-15 → 2018-02-07       | 186  |

### 1.2 LSTM Encoder

The encoder (`src/encoder.py`) maps a trailing 20-day window of the wide feature matrix to a 24-dimensional latent market state vector. Architecture: LSTM with hidden size 48 → linear projection to 24-dimensional latent → separate prediction head (hidden size 48) trained to predict the next day's per-ticker log returns and realized volatilities. Trained on the train split only; latent states for all splits are then pre-computed and frozen before RL training begins.

### 1.3 Portfolio Environment

`PortfolioEnv` (`src/env.py`) is a Gymnasium environment where the observation at each step is the frozen 24-dimensional latent state concatenated with the current portfolio weights (8 assets + 1 cash = 9 values), giving a 33-dimensional observation vector. Actions are weight targets on the (8+1)-simplex. Transaction costs are modelled at 5 bps per unit of turnover (L1 weight change). The reward signal is:

```
reward = gross_return − transaction_cost_rate × turnover − λ × turnover
```

where λ is the turnover penalty hyperparameter. Portfolio value (wealth accounting) always uses only `gross_return − transaction_cost`; λ affects the reward signal only, not the equity curve.

Episode length is 250 steps (approximately one trading year).

### 1.4 PPO Agent

PPO from Stable Baselines 3 is trained over the train split with frozen encoder states (`src/rl_agent.py`). Key hyperparameters: learning rate 3e-4, n_steps 512, batch size 64, total timesteps 20,000, γ=0.99, GAE λ=0.95, entropy coefficient 0.01. Checkpoints are saved every 2,000 timesteps; the checkpoint with the highest validation-split Sharpe ratio is selected as the final policy.

### 1.5 Baselines

Implemented in `src/baselines.py`, evaluated through the same `PortfolioEnv` step loop so all metrics are directly comparable.

- **Buy-and-Hold:** Equal weight across all 8 tickers, set once at the start and held passively. Natural weight drift from price returns is preserved via the environment's simplex projection.
- **HMM Regime:** A 2-state Gaussian HMM fit on train-split cross-sectional features (mean log return, mean realized volatility). States are sorted by mean volatility and assigned equity fractions: [1.00 (low-vol), 0.10 (high-vol)]. At each step the model decodes the current regime and applies the corresponding equal-weight equity fraction with the remainder in cash. All parameters fit on train data only.

---

## 2. Final Comparison Table

*Test set: 2017-05-15 → 2018-02-07, 186 trading days. All metrics descriptive; no statistical significance testing applied.*

| Strategy           | Cum. Return | Sharpe (ann.) | Sortino (ann.) | Max Drawdown | Mean Daily Turnover | Selected Checkpoint |
|--------------------|-------------|---------------|----------------|--------------|---------------------|---------------------|
| HMM Regime         | 20.0%       | 2.460 *(deterministic)* | 3.514 | 4.3% | 2.8% | N/A |
| **RL λ=0.05** *(seed 17 only — see note)* | **24.2%** | **2.316** | **3.222** | **8.2%** | **8.6%** | **2,000 steps** |
| RL λ=0.01 *(ablation)* | 18.9%   | 2.097         | 2.894          | 7.4%         | 9.1%                | 2,000 steps         |
| Buy-and-Hold       | 18.4%       | 1.859         | 2.495          | 8.5%         | 1.1%                | N/A                 |
| Vanilla PPO (λ=0)  | 10.9%       | 1.190         | 1.623          | 7.8%         | 16.9%               | 6,000 steps         |

**RL λ=0.05 across 3 seeds (17, 23, 41): test Sharpe range 0.79–2.32, mean ≈ 1.48, std ≈ 0.77.** Seed 17 (the originally reported run) sits near the top of this range, not at its center. HMM's Sharpe of 2.460 is produced by a deterministic, parameter-free inference rule given fixed train-fit parameters and requires no seed. A fair characterization of the RL result on this test window is a mean Sharpe of roughly 1.5 with high variance, not the 2.32 single-seed value. The single-seed number is retained in the table above for traceability; the seed range is the primary result and should be read first. See Section 6 for the full multi-seed table.

*Vanilla PPO is shown as an ablation to quantify the effect of the turnover penalty. RL λ=0.05 seed-17 is the original reported variant; the seed range in the note above is the primary characterization.*

---

## 3. Key Findings

### Finding 1: RL result is seed-sensitive; HMM is deterministic; their Sharpes are not meaningfully distinguishable on this window

The primary characterization of the λ=0.05 RL result is its seed range: across three seeds (17, 23, 41), test Sharpe spans **0.79 to 2.32** with a mean of approximately **1.48** and a standard deviation of **0.77** (see Section 6). Seed 17 — the originally reported run — sits near the top of this range rather than at its center. A researcher who ran seed 41 first would observe Sharpe 0.79, substantially below Buy-and-Hold territory on a risk-adjusted basis.

HMM's Sharpe of **2.460** is deterministic: given fixed train-fit parameters, the Viterbi decoding is uniquely determined by the input sequence. There is no stochastic variation in the HMM result across re-runs. This asymmetry matters for comparison: HMM's 2.460 is a stable point estimate, while RL's 2.316 (seed 17) is one draw from a distribution whose mean appears to be roughly 1.5.

The reported seed-17 RL Sharpe (2.316) falls within descriptive range of the HMM Sharpe (2.460) — a gap of 0.144 Sharpe units on a single 186-day window, which has not been tested for statistical significance. But given that the RL distribution mean (~1.48) is well below HMM's stable 2.460, the more defensible conclusion is that HMM outperforms the RL strategy on this test window once seed variance is accounted for. Both results are constrained to this single test period and neither supports distributional claims.

### Finding 2: HMM has substantially lower maximum drawdown than any RL variant

HMM's maximum drawdown on the test set is **4.3%**, compared to **7.4–8.2%** for the RL variants and **8.5%** for Buy-and-Hold. This ~4 percentage point difference is large relative to the drawdown magnitudes involved. Despite comparable Sharpe ratios, HMM is the more capital-efficient and defensive strategy on this window: it achieves similar risk-adjusted returns with roughly half the peak-to-trough loss. This is notable because the HMM's regime signal — a simple 2-state model on aggregate cross-sectional features — captures enough of the high-volatility periods to materially reduce drawdown without sacrificing return. The RL agent, conditioned on the same market data via the latent encoder, does not reproduce this behaviour.

### Finding 3: Turnover regularization closes the validation→test generalization gap

The turnover penalty (λ) substantially reduced the gap between validation Sharpe (used for checkpoint selection) and test Sharpe (held-out evaluation):

| Variant        | Validation Sharpe | Test Sharpe | Generalization Gap |
|----------------|-------------------|-------------|---------------------|
| Vanilla (λ=0)  | 2.467             | 1.190       | −51.8%              |
| λ=0.01         | 2.419             | 2.097       | −13.3%              |
| λ=0.05         | 2.747             | 2.316       | −15.7%              |

Vanilla PPO's validation Sharpe of 2.47 collapsed to 1.19 on the test set — a 52% relative drop — indicating that the checkpoint selection process was overfit to the validation window. Adding even a small turnover penalty (λ=0.01) reduced this gap to −13%, and λ=0.05 to −16%. The mechanism is plausible: penalizing turnover discourages volatile, opportunistic policies that happen to be well-timed on the validation split but do not generalize. The regularization does not simply improve raw test returns; it improves *consistency* between validation and test performance. This is the primary practical argument for using a turnover penalty in this setting.

Note: the improved generalization could also partly reflect different selected checkpoints (vanilla: 6,000 steps; penalized variants: 2,000 steps). These two effects are not fully separable here.

---

## 4. Figures

### Equity Curves

![Equity curves — all strategies on the test set](figures/equity_curves.png)

*Cumulative portfolio value for all five strategies over the 186-day test window (2017-05-15 → 2018-02-07). HMM's lower drawdown profile is visible: it avoids the mid-2017 dip that affects the RL variants.*

### Latent Space — HMM Regime Colouring

![Latent space coloured by HMM regime](figures/latent_space_hmm.png)

*PCA projection of the 24-dimensional latent states on the test split, coloured by the 2-state HMM regime decoded from those dates. State 0 (low-volatility, fully invested) and State 1 (high-volatility, 10% equity) are visible as distinct clusters in latent space, providing geometric evidence that the encoder captures regime-relevant structure.*

### Latent Space — Realized Volatility Reference

![Latent space coloured by mean realized volatility](figures/latent_space_vol.png)

*Same PCA projection coloured by cross-sectional mean realized volatility. The gradient aligns with the HMM state separation above, confirming that the latent space organizes primarily around volatility regime.*

### PPO Training Diagnostics — Vanilla (λ=0)

![Vanilla PPO episode reward](figures/ppo_episode_reward.png)
![Vanilla PPO validation Sharpe by checkpoint](figures/ppo_validation_sharpe.png)
![Vanilla PPO validation turnover by checkpoint](figures/ppo_validation_turnover.png)

*Vanilla PPO: validation Sharpe peaks at 6,000 steps (2.47) and degrades at later checkpoints. Episode reward continues to improve slowly, indicating the agent is learning to reduce transaction costs while Sharpe on the fixed validation window declines.*

### PPO Training Diagnostics — λ=0.05

![λ=0.05 episode reward](figures/lambda_0.05/ppo_episode_reward.png)
![λ=0.05 validation Sharpe by checkpoint](figures/lambda_0.05/ppo_validation_sharpe.png)
![λ=0.05 validation turnover by checkpoint](figures/lambda_0.05/ppo_validation_turnover.png)

*λ=0.05: validation Sharpe peaks sharply at 2,000 steps (2.75) then declines monotonically. This early-peak pattern — consistent across all variants — suggests the agent quickly finds a good policy in latent space and then overfits the episode reward structure rather than improving generalization.*

### PPO Training Diagnostics — λ=0.01

![λ=0.01 episode reward](figures/lambda_0.01/ppo_episode_reward.png)
![λ=0.01 validation Sharpe by checkpoint](figures/lambda_0.01/ppo_validation_sharpe.png)
![λ=0.01 validation turnover by checkpoint](figures/lambda_0.01/ppo_validation_turnover.png)

### Encoder Loss Curves

![Encoder training loss curves](figures/encoder_loss_curves.png)

*LSTM encoder train/validation loss during Stage 2 training.*

### Latent States PCA — Test Split (Stage 2 Output)

![Latent states PCA — test split](figures/latent_states_test_pca.png)

*Stage 2 encoder output: PCA of latent states on the test split prior to RL training.*

---

## 5. Limitations

- **Single train/validation/test split.** All results come from one fixed 186-day test window. Walk-forward or rolling-window evaluation is needed to assess whether these results generalize across time. Any conclusion drawn here is a description of one specific market period (mid-2017 to early 2018), not a distributional claim.
- **Single seed per configuration.** All RL results use seed 17. Stochastic initialization and training dynamics could produce materially different results under different seeds. See Section 6 (Part B) for a multi-seed check on the headline variant — the results confirm seed-sensitivity: test Sharpe ranged from 0.79 to 2.32 across seeds 17, 23, and 41 with λ=0.05.
- **PPO peaks at very early training steps across all variants.** Validation Sharpe is maximized at 2,000–6,000 of 20,000 total timesteps for every variant tested. Episode reward continues to improve past this point, which is consistent with the agent learning to reduce turnover penalty costs but not improving risk-adjusted returns on the held-out window. This pattern suggests limited headroom in this data/episode-length regime: 867 training days and 250-step episodes mean the agent sees a small number of distinct multi-year trajectories, and additional gradient steps do not substantially enrich the policy.
- **No statistical significance testing.** Sharpe differences between strategies on a single 186-day window are not tested. A Sharpe difference of 0.14 (RL vs. HMM) on 186 observations corresponds to a t-statistic well below standard significance thresholds. No block bootstrap or permutation test has been applied.
- **Transaction cost model is simplified.** The 5 bps flat rate does not capture bid-ask spread variation, market impact, or short-selling constraints.

---

## 6. Part B — Multi-Seed Robustness Check (λ=0.05)

PPO with λ=0.05 was retrained from scratch with seeds 23 and 41 using identical configuration (same encoder, same data splits, same hyperparameters). Results alongside the original seed 17 run:

| Seed | Val Sharpe (selected) | Test Sharpe | Test Max Drawdown | Selected Checkpoint |
|------|-----------------------|-------------|-------------------|---------------------|
| 17   | 2.747                 | 2.316       | 8.2%              | 2,000 steps         |
| 23   | 3.768                 | 1.346       | 7.7%              | 8,000 steps         |
| 41   | 2.294                 | 0.786       | 7.8%              | 2,000 steps         |
| **Range** | —            | **1.530**   | —                 | —                   |
| **Std dev** | —          | **0.774**   | —                 | —                   |

**Assessment: the result is seed-sensitive.** Test Sharpe spans 0.79 to 2.32 — a range of 1.53 Sharpe units with a standard deviation of 0.77 across three seeds. This is a large spread relative to the metric magnitudes. Seed 17 appears to be a fortunate outcome rather than a reliable result. Several additional observations:

- Seed 23 achieved the highest validation Sharpe (3.77) but the second-worst test Sharpe (1.35), reinforcing the overfitting concern from Finding 3. The validation checkpoint selection procedure does not reliably predict test performance.
- Seed 41 is the most pessimistic: validation Sharpe 2.29, test Sharpe 0.79 — barely above buy-and-hold territory and substantially below HMM.
- The headline λ=0.05 result (Sharpe 2.316 from seed 17) should not be treated as a representative outcome. It sits at the high end of a wide distribution.

The single-seed headline result from seed 17 should be read with this context: a researcher who happened to run seed 41 first would reach qualitatively different conclusions about the RL strategy's competitiveness with HMM. Multi-seed evaluation is a prerequisite before drawing strategy conclusions from this framework.

---

## 7. Part C — Risk-Aware Observation Augmentation (λ=0.05, seed 17)

The observation space was extended by one scalar — the current episode drawdown (peak-to-current fractional portfolio decline) — appended to the existing 33-dimensional observation vector (24-dim latent state + 9-dim portfolio weights). The encoder is unchanged. The augmented observation is:

```
obs = [z_t (24) | current_weights (9) | episode_drawdown (1)]  →  34 dims total
```

Implementation: `PortfolioEnvConfig.risk_aware_obs=True` (see `src/env.py`). Capital accounting and reward structure are identical to the λ=0.05 baseline.

**Configuration:** λ=0.05, seed=17 (identical to headline run). Selected checkpoint: 10,000 steps (validation Sharpe 2.745).

### Results

Updated comparison table with risk-aware obs ablation:

| Strategy                                     | Cum. Return | Sharpe (ann.) | Max Drawdown | Mean Daily Turnover | Selected Checkpoint |
|----------------------------------------------|-------------|---------------|--------------|---------------------|---------------------|
| HMM Regime                                   | 20.0%       | 2.460         | 4.3%         | 2.8%                | N/A                 |
| RL λ=0.05 + risk-aware obs *(Part C ablation)* | 44.5%     | 2.461         | 8.3%         | 16.4%               | 10,000 steps        |
| **RL λ=0.05** *(headline)*                   | **24.2%**   | **2.316**     | **8.2%**     | **8.6%**            | 2,000 steps         |
| RL λ=0.01 *(ablation)*                       | 18.9%       | 2.097         | 7.4%         | 9.1%                | 2,000 steps         |
| Buy-and-Hold                                 | 18.4%       | 1.859         | 8.5%         | 1.1%                | N/A                 |
| Vanilla PPO (λ=0)                            | 10.9%       | 1.190         | 7.8%         | 16.9%               | 6,000 steps         |

### Assessment

**Risk-aware obs did not close the drawdown gap with HMM.** The max drawdown on the test set was 8.30% — essentially identical to the original 8.24% and still ~4 percentage points above HMM's 4.31%. The drawdown gap widened fractionally (3.93% → 3.99%). Adding a drawdown signal to the observation did not change the agent's risk-taking behaviour in the way hoped.

The cumulative return improved substantially (24.2% → 44.5%) and Sharpe matched HMM (2.461 vs 2.460) — but these must be read with care:
- Mean daily turnover nearly doubled (8.6% → 16.4%), suggesting the agent learned to trade more actively rather than more defensively.
- Given the wide seed-sensitivity found in Part B (Sharpe 0.79–2.32 for the base λ=0.05 config), the improved Sharpe here may reflect a single-seed outcome, not a reliable improvement. The Part C result has not been replicated across seeds.
- The selected checkpoint moved from 2,000 to 10,000 steps, indicating the drawdown augmentation changed the training dynamics — the agent explored more of the policy space — but the terminal risk profile did not improve on the specific metric (max drawdown) that motivated the addition.

**Conclusion:** Risk-aware observation augmentation does not reliably replicate HMM's defensive drawdown behaviour from a single run. The null result is worth noting: the agent had explicit information about its drawdown state but still maintained similar maximum drawdown to the un-augmented variant. This suggests the gap between RL and HMM on max drawdown reflects either the HMM's regime-detection mechanism (which directly rules out risky positions in high-volatility periods) or deeper architectural differences, rather than a missing observation signal. This result is left as a late-stage ablation and should not replace the headline λ=0.05 finding.

---

## 9. Robustness: Extended Evaluation Window

### Motivation

The original test window (2017-05-15 to 2018-02-07) coincides with one of the lowest-volatility stretches on record for the S&P 500. Mean 20-day realized volatility in that window is ~0.0106 — below both the validation period (~0.0114) and the full training period (~0.0125). Results from an unusually calm market may overstate strategy quality in general conditions. The Feb 2018 volatility spike (VIX spike on 2018-02-05, captured in the final 3 days of the dataset) provides a limited but nonzero higher-volatility stress point.

**Extended window:** The full dataset ends at 2018-02-07, leaving no unseen post-test data. The available robustness extension is the **validation period prepended to the test period** — 2016-08-17 to 2018-02-07 (372 trading days). This includes:
- The validation period (2016-08-17 to 2017-05-12, 186 days): includes the post-US-election volatility spike (Nov 2016) and then a calm period
- The original test period (2017-05-15 to 2018-02-07, 186 days): the extreme low-vol bull run plus the Feb 2018 spike at the very end

**Important caveat:** The HMM was fit on the train split only (train_end=867, 2013-03-11 to 2016-08-16). The validation period (2016-08-17 to 2017-05-12) was **not used in HMM training**, so rolling the HMM over it is a genuine out-of-sample test. The RL checkpoint was likewise selected on the validation Sharpe — the validation period is partially in-distribution for RL checkpoint selection, which limits how fully independent the extended window is for the RL strategy. This is noted explicitly: the extended result is additional descriptive evidence, not a fully independent test.

No retraining or refitting occurred. Frozen artifacts: RL checkpoint (`lambda_0.05/ppo_frozen_latent_policy.zip`, seed 17), HMM (2 states, train-fit, random_state=42), Buy-and-Hold (stateless).

### Results

| Strategy           | Window    | Cum. Return | Sharpe (ann.) | Sortino (ann.) | Max Drawdown | Mean Daily Turnover |
|--------------------|-----------|-------------|---------------|----------------|--------------|---------------------|
| HMM Regime         | original  | 20.0%       | 2.460         | 3.514          | 4.3%         | 2.8%                |
| HMM Regime         | extended  | 46.1%       | 2.514         | 3.905          | 4.3%         | 2.7%                |
| RL λ=0.05 (seed 17)| original  | 24.2%       | 2.316         | 3.222          | 8.2%         | 8.6%                |
| RL λ=0.05 (seed 17)| extended  | 58.4%       | 2.533         | 4.026          | 8.2%         | 8.4%                |
| Buy-and-Hold       | original  | 18.4%       | 1.859         | 2.495          | 8.5%         | 1.1%                |
| Buy-and-Hold       | extended  | 59.6%       | 2.349         | 3.573          | 8.9%         | 0.5%                |

*Extended equity curve with original test window start marked:*

![Extended equity curves — all strategies 2016-08-17 to 2018-02-07](figures/equity_curves_extended.png)

### Findings

**1. All three strategies' Sharpe ratios improve on the extended window.** RL improves by +0.217, HMM by +0.054, B&H by +0.490. This is not the result of the extended window being a harder test — it reflects the 2016 validation period also being a favorable environment. The extended window is a broader bull-market sample, not a stress test.

**2. The RL vs HMM Sharpe ranking flips, but the difference is negligible.** HMM led on the original test window (2.460 vs 2.316, gap 0.144). On the extended window, RL marginally leads (2.533 vs 2.514, gap 0.019). A gap of 0.019 Sharpe on 372 days is not a meaningful difference — these strategies are indistinguishable on risk-adjusted return across both windows. Given that RL's seed-17 result is already one draw from a distribution with std ~0.77 (Section 6), this ranking is not stable.

**3. HMM's maximum drawdown advantage is fully preserved on the extended window.** HMM's max drawdown is identical on both windows: 4.3%. RL's is also identical: 8.2%. The maximum loss event for both strategies was already captured within the original test window (not in the prepended validation period), so the extension does not change the max drawdown picture. HMM's ~4 percentage point drawdown advantage over RL is robust across both windows.

**4. The Feb 2018 volatility spike is barely represented in the max drawdown figures.** The 20-day realized vol jumped from ~0.009 to 0.018 at the end of the dataset (last 3 rows, 2018-02-05 to 2018-02-07), but this is insufficient length to register as a new max drawdown for these strategies within the data available. A dataset extending through Feb–March 2018 would provide a more meaningful stress test.

**5. The overall characterization does not change.** On both the original and extended windows, HMM is the more capital-efficient strategy (lower drawdown), and the two strategies' Sharpe ratios are within noise of each other. The extended window provides no new evidence that RL is superior to HMM, and no evidence that either strategy breaks down. However, both windows cover broadly favorable market conditions (2016–2018 bull market), so neither constitutes a test of behavior in a genuine bear market or sustained high-volatility regime.

### What This Does and Does Not Show

The extended window shows that the strategies behave consistently across 372 days of broadly favorable market conditions, including the validation period the RL checkpoint was selected on. It does **not** show robustness to:
- A sustained bear market or high-volatility regime (the training data does include the 2015-16 volatility, but neither evaluation window captures a prolonged downturn)
- Walk-forward behavior across multiple independent time windows
- Regimes genuinely outside the 2013–2018 sample

The original conclusions — HMM is more capital-efficient, RL is seed-sensitive, and neither can be ranked reliably on Sharpe without significance testing — hold on the extended window.

---

## 10. Future Work

- **Block bootstrap for significance testing:** Apply a moving-block bootstrap to the daily return series of each strategy to construct confidence intervals around Sharpe differences (Ledoit & Wolf, Politis & Romano). This is the minimum bar for making distributional claims about strategy ranking.
- **Multi-seed runs:** Run each configuration with at least 5 seeds to characterize the variance of the RL training procedure. Part B found seed-sensitive results (test Sharpe 0.79–2.32 for λ=0.05), making this the most urgent next step before trusting any single-seed result.
- **Differential Sharpe reward:** Replace the per-step PnL reward with the differential Sharpe ratio (Moody & Saffell, 1998), which directly optimizes for the annualized Sharpe ratio of the full episode rather than step-level returns. This is more aligned with the evaluation metric and may reduce the validation→test gap.
- **Walk-forward evaluation:** Divide the full dataset into multiple train/val/test folds with expanding or rolling windows, retrain independently on each, and aggregate test performance. This would substantially increase confidence in generalization claims.
- **Risk-aware state augmentation (done as Part C — null result):** Drawdown was added to the observation space in Part C. Max drawdown was not reduced (8.3% vs original 8.2%, vs HMM's 4.3%). The HMM drawdown advantage appears to reflect its direct regime-switch mechanism rather than a missing observation signal. Future work could try regime-conditioned reward penalties or explicit drawdown-based risk constraints.
- **Longer training data and finer assets:** The current dataset covers only 8 tickers and approximately 4 years of training data. Expanding to more tickers or a longer history may provide more diverse episode trajectories and reduce early saturation of the policy.
