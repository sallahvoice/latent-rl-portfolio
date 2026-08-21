# Risk-Aware PPO Final Experiment Report

**Date:** 2026-08-21
**Status:** FINAL — project-concluding experiment. No further training experiments follow.
**Question:** *Can explicit risk-aware reward shaping cause PPO to de-risk during an unseen adverse regime?*
**Baseline reference:** `reports/baseline_experiment_report.md` (FROZEN; untouched and not rerun).

---

## 1. Objective

The frozen baseline audit concluded that PPO's structural weakness on the COVID test window (2021-10-29 → 2022-06-29) is its objective, not leakage, bugs, checkpoint selection, or encoder history: the reward (`net_return − 0.05·turnover`) never incentivizes defensive behavior, so PPO holds ≈92% equity exposure in every latent-shift bucket and rides market beta to a test Sharpe of −0.65 ± 0.41.

This experiment applies **exactly one change**: a causal drawdown-penalty term in the reward. Everything else — encoder, latent states, splits, PPO hyperparameters, timestep budget, transaction costs, constraints, checkpoint-selection principle, and all 8 seeds — is identical to the frozen baseline.

## 2. Exact Reward Formulation

For action taken at observation date *t* (return realized at *t+1*):

```
reward_t = net_return_t − λ·turnover_t − α·drawdown_t
drawdown_t = max(0, (peak_t − V_t) / peak_t)
```

where:

* `net_return_t` = gross return − 5 bps × turnover (**identical to baseline**),
* `λ = 0.05` (**identical to baseline**),
* `V_t` = portfolio value after step *t*'s realized return; `peak_t` = running maximum of `V` through *t* (initialized at 1.0 at episode start),
* `α = 0.1`.

Portfolio **wealth accounting is unchanged**: capital always compounds `net_return` only. The drawdown term affects exclusively the policy-gradient signal. Implementation: `src/env.py` (`PortfolioEnvConfig.drawdown_penalty_alpha`, `_current_drawdown()`), wired through `src/rl_agent.py::train_policy` and `--drawdown-alpha`. Default `α=0` reproduces the original environment bit-for-bit (unit-tested).

## 3. Exact Penalty Parameter

**α = 0.1**, chosen once, a priori, with no sweep and no test/validation feedback:

1. **Anchored to the repo's existing risk-penalty scale.** The only risk penalty in the codebase is the turnover penalty λ=0.05, whose realized magnitude is ≈0.0045/day (λ×mean turnover ≈ 0.05×0.09). Typical episode drawdowns on the train split are ~5–30%, so α=0.1 yields α·DD ≈ 0.005–0.03/day — the same order as the existing penalty scale.
2. **Large enough to be learnable** within the frozen 20k-step budget: at the baseline's typical peak test drawdown (~25%) the instantaneous penalty (0.025/day) is ~2 daily-return standard deviations.
3. **Modest enough to preserve the return objective:** in a bull equity curve (e.g., the validation window) drawdown ≈ 0 → zero penalty → fully-invested behavior remains optimal, so argmax validation-Sharpe selection still favors return-generating policies.

## 4. Why This Formulation Was Chosen

* A drawdown penalty directly targets the diagnosed failure mode (never de-risks, rides beta into drawdowns).
* It reuses machinery that already existed in `PortfolioEnv` (running peak/value tracking built for the `risk_aware_obs` flag), minimizing implementation risk.
* It is state-dependent but strictly backward-looking, unlike volatility or Sharpe-based rewards which require longer estimation windows inside episodes.
* A single variant was pre-committed to avoid reward-shopping on a 167-day test window.

## 5. Leakage / Causality Audit

| Check | Status | Evidence |
|:---|:---:|:---|
| Drawdown causality | ✓ | Computed after each step from `portfolio_value` and running `_portfolio_peak`, both updated only with returns already realized at the current date; episode `reset()` reinitializes both. Unit test proves altering **future** returns cannot change past rewards/drawdowns. |
| No validation/test info in reward | ✓ | Reward depends only on within-episode simulated wealth; α fixed before any evaluation; no statistics of val/test data enter training. |
| Encoder untouched | ✓ | Same frozen `latent_states.parquet`; no encoder code paths modified (`src/encoder.py` untouched by this work). |
| Splits unchanged | ✓ | Same `split_cutoffs.json`; train/val/test bounds asserted identical by `load_environment_data`. |
| Costs/constraints unchanged | ✓ | Unit tests: identical `transaction_cost`, `turnover`, `target_weights`, and wealth trajectories for α=0 vs α>0; simplex projection still enforced. |
| Baseline identity at α=0 | ✓ | Unit test: rewards numerically equal `net_return − 0.05·turnover` under default config. |
| Checkpoint selection unchanged | ✓ | Argmax validation Sharpe only; test data never used for selection. |

Test suite: **54/54 passed** (45 pre-existing + 9 new tests in `tests/test_drawdown_penalty.py`).

## 6. Experimental Configuration

Identical to frozen baseline except the reward term:

| Setting | Value |
|:---|:---|
| Data window | covid (`windows/covid/`), train 2018-01-31→2021-03-03, val →2021-10-28, test 2021-10-29→2022-06-29 (167 days) |
| Observation | [latent(24) \| weights(9)] = 33 dims (unchanged) |
| PPO | MlpPolicy, lr 3e-4, n_steps 512, batch 64, γ 0.99, GAE λ 0.95, ent 0.01, clip 0.2 (SB3 default), epochs 10 (default), 20,000 steps (+20,480 final eval) |
| Eval frequency / selection | every 2,000 steps; argmax validation Sharpe |
| Costs / constraints | 5 bps per unit L1 turnover; long-only simplex with cash vertex |
| Seeds | 17, 23, 41, 7, 13, 29, 37, 53 |
| Device | CPU (torch 2.13 CPU build; GTX 960 unsupported — same as all prior runs) |
| Artifacts | `data/processed/windows/covid_risk_aware/seed_<N>/` (+ `multiseed_results.json`, `final_analysis.json`) — no baseline artifact overwritten |

## 7. Per-Seed Results (COVID test window)

### Risk-aware PPO (α=0.1)

| Seed | Val Sharpe | Test Sharpe | Test CumRet | Test MaxDD | Turnover | Mean Eq | Min Eq | Ckpt |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 17 | 3.098 | −1.055 | −16.3% | 24.6% | 8.4% | 85.3% | 79.0% | 2k |
| 23 | 3.251 | −0.576 | −10.5% | 21.8% | 10.8% | 93.5% | 84.6% | 2k |
| 41 | 3.248 | −0.279 | −8.5% | 23.5% | 10.4% | 96.0% | 77.4% | 4k |
| 7 | 3.327 | −1.078 | −17.1% | 29.2% | 12.8% | 78.6% | 57.7% | 6k |
| 13 | 3.487 | −0.939 | −14.9% | 23.2% | 8.6% | 85.8% | 82.8% | 2k |
| 29 | 3.329 | −0.041 | −2.6% | 18.1% | 8.1% | 94.9% | 79.8% | 2k |
| 37 | 3.261 | −1.113 | −30.9% | 41.0% | 10.8% | 99.8% | 90.2% | 14k |
| 53 | 3.341 | −0.307 | −7.2% | 19.1% | 8.8% | 98.1% | 84.0% | 2k |

### Baseline PPO (frozen, reproduced from preserved checkpoints)

| Seed | Val Sharpe | Test Sharpe | Test CumRet | Test MaxDD | Turnover | Mean Eq | Min Eq | Ckpt |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 17 | 3.066 | −0.838 | −12.2% | 21.0% | 8.9% | 83.7% | 75.5% | 2k |
| 23 | 3.212 | −0.464 | −9.5% | 21.6% | 10.2% | 96.3% | 88.2% | 2k |
| 41 | 3.421 | −0.404 | −10.4% | 22.8% | 9.9% | 94.5% | 78.5% | 4k |
| 7 | 3.208 | −1.046 | −18.5% | 30.5% | 13.2% | 86.4% | 73.5% | 8k |
| 13 | 3.452 | −0.949 | −14.7% | 23.5% | 8.1% | 85.9% | 79.7% | 2k |
| 29 | 3.551 | −0.082 | −3.6% | 16.9% | 14.4% | 94.4% | 72.0% | 14k |
| 37 | 3.256 | −1.190 | −35.5% | 44.0% | 8.6% | 99.8% | 90.5% | 14k |
| 53 | 3.310 | −0.200 | −5.6% | 19.9% | 8.4% | 97.6% | 80.6% | 2k |

(Baseline per-seed Sharpe/MaxDD/CumRet/turnover match `windows/covid/multiseed_results.json` exactly.)

## 8. Mean ± Std Across Seeds

| Metric | Baseline PPO | Risk-aware PPO | Δ |
|:---|:---:|:---:|:---:|
| Test Sharpe | **−0.647 ± 0.413** | **−0.673 ± 0.426** | −0.027 |
| Test cumulative return | −13.74% ± 10.2% | −13.51% ± 9.6% | +0.23 pp |
| Test max drawdown | 25.03% ± 8.5% | 25.06% ± 7.2% | +0.03 pp |
| Mean daily turnover | 10.21% | 9.85% | −0.36 pp |
| Mean equity exposure | 92.34% | 91.50% | −0.84 pp |
| Min equity exposure | 79.82% | 79.43% | −0.39 pp |
| Exposure in own-drawdown days | 92.50% | 91.68% | −0.82 pp |
| Exposure on worst-decile market days | 92.42% | 91.67% | −0.75 pp |

Ensembles (mean of per-seed daily returns): baseline −0.711 Sharpe / −13.98% / 23.26% MaxDD; risk-aware −0.713 / −13.67% / 22.97%.

## 9. Baseline vs Risk-Aware PPO

| Strategy | Sharpe | CumRet | MaxDD | Turnover | Mean Eq | Min Eq |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline PPO (8-seed mean) | −0.647 ± 0.413 | −13.74% | 25.03% | 10.21% | 92.34% | 79.82% |
| Risk-aware PPO (8-seed mean) | −0.673 ± 0.426 | −13.51% | 25.06% | 9.85% | 91.50% | 79.43% |
| Baseline ensemble | −0.711 | −13.98% | 23.26% | 8.94% | 92.34% | — |
| Risk-aware ensemble | −0.713 | −13.67% | 22.97% | 8.37% | 91.50% | — |

## 10. PPO vs HMM2 vs Buy-and-Hold (ensembles, identical test env)

| Strategy | Sharpe | CumRet | MaxDD | Turnover |
|:---|:---:|:---:|:---:|:---:|
| HMM 2-state (hard) | **−0.493** | **−9.2%** | **19.3%** | 2.4% |
| Buy-and-Hold | −0.454 | −8.2% | 18.3% | 1.2% |
| Baseline PPO ensemble | −0.711 | −14.0% | 23.3% | 8.9% |
| Risk-aware PPO ensemble | −0.713 | −13.7% | 23.0% | 8.4% |

Ranking is unchanged by risk-aware shaping: HMM2 ≈ B&H > both PPO variants.

## 11. Bootstrap Results

Moving-block bootstrap, block size 5 days, 10,000 replications, paired daily net-return differences on the 167-day test window (same implementation as the baseline report; baseline-vs-HMM2/B&H rows reproduce the frozen numbers exactly).

| Pair | Mean daily diff | Sharpe diff | 95% CI | p-value | Significant? |
|:---|:---:|:---:|:---:|:---:|:---:|
| Risk-aware PPO − Baseline PPO | +0.000015 | +0.32 | [−0.000086, +0.000135] | 0.682 | No |
| Risk-aware PPO − HMM2 | −0.000277 | −1.24 | [−0.000808, +0.000261] | 0.288 | No |
| Risk-aware PPO − B&H | −0.000331 | −1.30 | [−0.000919, +0.000265] | 0.266 | No |
| Baseline PPO − HMM2 *(reference)* | −0.000293 | −1.24 | [−0.000854, +0.000256] | 0.271 | No |
| Baseline PPO − B&H *(reference)* | −0.000347 | −1.26 | [−0.000978, +0.000283] | 0.269 | No |

No comparison reaches significance. As in the baseline audit, the 167-day window is underpowered (per-seed std ≈ 0.41–0.43 Sharpe); absence of significance must not be read as evidence of equivalence in effect size — but here even the point estimates are essentially identical.

## 12. Equity Exposure Analysis (De-Risking Test)

Replicates the `covid_ppo_latent_failure.json` bucket analysis for both variants (8-seed mean exposure per bucket):

| Latent-shift bucket (Mahalanobis, train ref) | Baseline PPO | Risk-aware PPO | HMM2 (ref) |
|:---|:---:|:---:|:---:|
| Low shift | 92.3% | 91.6% | 100% |
| Mid shift | 92.5% | 91.7% | 100% |
| High shift | 92.3% | 91.2% | ~96.5% |

| Volatility bucket (realized 20d terciles) | Baseline PPO | Risk-aware PPO |
|:---|:---:|:---:|
| Low vol | 92.1% | 91.6% |
| Mid vol | 92.5% | 92.0% |
| High vol | 92.5% | **90.9%** |

| Adverse-period exposure | Baseline PPO | Risk-aware PPO |
|:---|:---:|:---:|
| Days while strategy itself underwater | 92.5% | 91.7% |
| Worst-decile next-day market-return days | 92.4% | 91.7% |

**Verdict: the intervention failed to induce de-risking.** Exposure remains ≈91%+ everywhere. The reduction vs baseline is ~0.8 pp on average and at most ~1.6 pp (high-vol bucket) — an order of magnitude short of meaningful de-risking (HMM drops to ~63% in its highest-vol regime). Per-seed variation exists (seed 7 dips to 57.7% minimum exposure) but is seed noise, not systematic: seed-level mean exposure spans 78.6%–99.8% in *both* variants with overlapping distributions.

## 13. Drawdown Analysis

Mean per-seed test max drawdown is unchanged (25.03% → 25.06%). Ensemble max drawdown improves trivially (23.26% → 22.97%, −0.3 pp). Worst seeds remain catastrophic in both variants (baseline seed 37: 44.0%; risk-aware seed 37: 41.0%). The penalty did not translate into shallower loss trajectories out-of-sample.

## 14. Turnover Analysis

Mean daily turnover fell slightly (10.21% → 9.85%; ensemble 8.94% → 8.37%), consistent with a mildly stronger effective trading friction, but remains ~4× the HMM's turnover. Turnover by latent-shift bucket is nearly identical between variants (e.g., high-shift: 9.5% vs 9.1%).

## 15. Validation/Test Comparison

| Metric (selected checkpoints) | Baseline PPO | Risk-aware PPO |
|:---|:---:|:---:|
| Validation Sharpe | 3.310 ± 0.157 | 3.293 ± 0.110 |
| Validation cumulative return | +36.9% ± 8.7% | +37.0% ± 10.5% |
| Validation max drawdown | 5.48% ± 1.8% | 5.17% ± 2.2% |
| Mean selected checkpoint step | 6,000 | 4,250 |

Validation behavior is indistinguishable: the validation window is a strong bull (+29.4% market, max drawdown ~5%), where the drawdown penalty is almost never active, so it cannot reshape the criterion used for checkpoint selection. The catastrophic val→test collapse (≈ +3.3 → −0.65/−0.67) persists identically.

## 16. Did De-Risking Actually Occur?

**No.** Three mutually reinforcing reasons:

1. **Behaviorally:** exposure stayed ≈91–92% in every latent-shift, volatility, and drawdown bucket (§12). The policy did not learn a defensive response to adverse states.
2. **Selection-wise:** checkpoint selection uses validation Sharpe on a bull window where the penalty is inactive, so any seed-episode where the policy drifted toward defensive behavior was filtered out in favor of baseline-like checkpoints.
3. **Data-wise (the deeper cause):** in the *training* data, drawdowns were followed by above-average returns — equal-weight next-day return conditioned on being ≥5% underwater is **+0.154%/day** (≥10%: +0.228%/day) vs +0.074%/day unconditional (train split, 2018–2021, dominated by post-crash recoveries). Given this conditional distribution, staying fully invested while underwater was reward-maximizing *even after* the α=0.1 penalty: the expected recovery gain exceeded the expected penalty increment. The reward changed; the optimal in-sample response did not involve de-risking.

## 17. Limitations

1. **Single α, no sweep** (by design): a larger α might have forced de-risking, possibly at the cost of cash-collapse and worse validation Sharpe; testing that would violate the one-variant/no-tuning constraint of this final experiment.
2. **167-day test window:** all bootstrap comparisons are underpowered; only large effects (>~1 Sharpe unit) are detectable.
3. **Single adverse regime:** conclusions apply to the 2022-style selloff only.
4. **Penalty design scope:** episode-local drawdown (peak resets each episode) rather than a perpetual peak; a cross-episode peak would penalize differently but risks leaking information across randomized episodes.
5. **Checkpoint selection interaction:** argmax-on-bull-validation structurally neutralizes risk-shaping incentives; a risk-adjusted selection metric could interact differently but was out of scope (selection principle had to stay identical to baseline).
6. **CPU training,** identical to all prior runs; no hardware-related confound introduced.

## 18. Final Conclusion

A. **Did risk-aware reward shaping improve out-of-sample Sharpe?** No. Mean test Sharpe moved from −0.647 ± 0.413 to −0.673 ± 0.426; ensembles −0.711 → −0.713. Bootstrap RA-vs-baseline p = 0.682. Statistically and practically indistinguishable.

B. **Did it reduce maximum drawdown?** No. Per-seed mean MaxDD 25.03% → 25.06%; ensemble 23.26% → 22.97% (noise).

C. **Did it actually reduce equity exposure during adverse conditions?** No. Exposure remained ≈91%+ across all latent-shift buckets, volatility buckets, own-drawdown days, and worst-decile market days (reductions of 0.8–1.6 pp vs baseline's flat ≈92%). The intervention failed to induce de-risking.

D. **Did it outperform baseline PPO statistically?** No (p = 0.682; CI straddles zero).

E. **Did it outperform HMM/B&H statistically?** No (p = 0.288 vs HMM2; p = 0.266 vs B&H). Both remain ahead on point estimates (Sharpe ≈ −0.49/−0.45 vs ≈ −0.71).

F. **Is there evidence that latent PPO learned useful regime-aware risk management?** No. Across the baseline and this final variant, latent-state PPO shows no regime-conditioned defensive behavior whatsoever. The mechanistic finding of §16 explains why: the 2018–2021 training distribution rewarded staying invested through drawdowns, and a bull-market validation criterion reinforces exactly that policy. Within this project's frozen encoder, observation space, and 20k-step budget, neither the standard objective nor a drawdown-shaped objective produces regime-aware risk management; the volatility-ranked HMM allocation remains the only strategy in this study that demonstrably de-risks into adverse regimes.

---

## Project-Wide Final Conclusion (Baseline PPO vs Risk-Aware PPO vs HMM vs Buy-and-Hold)

On the shared COVID test window (167 days, 5 bps costs, identical environments):

| Rank | Strategy | Test Sharpe | CumRet | MaxDD | De-risks under adversity? |
|:---:|:---|:---:|:---:|:---:|:---:|
| 1 | HMM 2-state | −0.49 | −9.2% | 19.3% | Partially (vol-ranked allocation) |
| 2 | Buy-and-Hold | −0.45 | −8.2% | 18.3% | N/A (always 100%) |
| 3 | Baseline PPO | −0.65 ± 0.41 | −13.7% | 25.0% | No (~92% everywhere) |
| 3 | Risk-aware PPO | −0.67 ± 0.43 | −13.5% | 25.1% | No (~91% everywhere) |

All pairwise differences are statistically insignificant on this window, but the ordering is consistent across metrics and matches the mechanism analysis: in an unseen adverse regime, the RL policies' failure is structural — their training objective and data distribution jointly select for full exposure — and a single, well-motivated reward-shaping intervention does not repair it. Latent-state PPO (frozen LSTM encoder) delivered no measurable benefit over simple regime-switching or passive holding in the regime where it mattered most, and adding explicit risk awareness to the reward did not change that. The honest summary of the project: **for this universe, horizon, and budget, the learned policy class is the constraint, not the reward signal alone.**

*Artifacts: `data/processed/windows/covid_risk_aware/` (checkpoints, logs, `multiseed_results.json`, `final_analysis.json`), figures `reports/figures/risk_aware/`. Code: `src/env.py`, `src/rl_agent.py` (backward-compatible flags), `src/run_risk_aware_experiment.py`, `src/risk_aware_final_analysis.py`, `tests/test_drawdown_penalty.py`. Reproduce: `python src/run_risk_aware_experiment.py --resume && python src/risk_aware_final_analysis.py`.*
