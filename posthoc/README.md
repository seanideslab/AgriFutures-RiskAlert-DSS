# Post hoc analyses: what does the B3 alert time?

These analyses ask whether B3's cut in tail loss depends on *when* the alert fires, on the size of the position it acts on, or only on how much exposure it removes.
They use the stored out-of-sample probabilities and the same trades, rolls and costs as the main study. Nothing in `src/`, `outputs/` or `live/` is changed.

**All of this is post hoc.** [`plan.md`](plan.md) says what was written down before each run and what was not.

## Run

    pip install -r requirements.txt
    python src/causal_chain.py && python src/core.py    # builds outputs/panel/
    python posthoc/run.py                               # all parts; or name one: delay, placebo, strata, rules, review
    python posthoc/reconcile.py                         # sample reconciliation, a few seconds

The parts are independent and can run at the same time. All seeds are fixed.

## Outputs (`posthoc/outputs/`)

| File | Content | Plan |
|---|---|---|
| `delay_policy.csv`, `delay_bootstrap.csv` | B3 with its probability delayed by 1 to 250 trading days | A |
| `placebo_b3.csv`, `placebo_draws.csv` | B3's exposure path, or its probabilities, moved to wrong dates | B, C |
| `placebo_rules.csv` | The same test for the position-size rule and the volatility signal, and within calendar years | J, part unplanned |
| `placebo_strata.csv` | Exposure shuffled only among days with similar position size | E |
| `placebo_size_removed.csv` | Wrong-date test after position size is removed from the score or from the label | H, I |
| `policies.csv` | Every policy: forecast skill, return, volatility, ES95, drawdown, turnover, cost | D, F, G, H, I, K |
| `brier_differences.csv`, `contrasts.csv` | Paired differences with 20-day block-bootstrap 95% intervals | D, F, G, H, I, K, L |
| `sample_reconciliation.csv` | From the 24,574 records of the B3 decision log to the 24,442 observations of the forecast evaluation sample | unplanned |
| `robustness.csv` | By commodity, leaving out one commodity or year, subperiods, fixed thresholds | L, part unplanned |
| `daily_returns.csv`, `caps.json`, `forecast_by_state.csv` | Daily portfolio returns, yearly caps, mean position size in each B3 state | |

ES95, returns and volatility are fractions of capital unless the column name ends in `_pp` (percentage points); ES95 in `robustness.csv` is in percent. ES95 is daily; returns and volatility are annual.

## Policy names

| Name | Meaning |
|---|---|
| `B0`, `B3`, `B5` | As in the main study |
| `rule` | Position-size rule: the size of the forecast, \|F\|, drives B3's state machine; no model |
| `cap_b3`, `cap_rule` | Plain cap on \|F\|, with the same past volatility as `B3` or as `rule`; no model and no states |
| `logit_F`, `logit_other14` | B3 refitted on \|F\| alone, or on the other 14 features |
| `abs_15`, `abs_F`, `abs_other14` | The same feature sets with an absolute loss label |
| `size_neutral_15` | 15 features, loss budget scaled by the current position |
| `residual` | B3's score with position size regressed out |

## Second batch of checks (`checks.py`, `posthoc/outputs_checks/`)

Addendum 5 of [`plan.md`](plan.md), written before the batch was run except where its execution note says otherwise.

    pip install lightgbm
    python posthoc/checks.py                 # all parts; or name some: mixture, models, grid, ...

It reads `posthoc/outputs/` and writes to `posthoc/outputs_checks/`; set `CHECKS_OUT` to write somewhere else and compare.

| File | Content | Plan |
|---|---|---|
| `mixture.csv`, `std_return_by_size.csv`, `corr_by_mean_size.csv` | Positions kept, market returns permuted: how much of the thinner tail is arithmetic | M |
| `model_lgbm_*.csv`, `daily_lgbm_*.csv` | LightGBM alerts: skill, policy results, matched caps, within-size shuffles, daily returns | N, U |
| `neutral_by_size.csv`, `neutral_brier_diff.csv` | Skill of the size-neutral label by position size | U |
| `grid.csv`, `grid_diff.csv` | Wider threshold grid | O |
| `block_length.csv`, `block_ratio.csv`, `romano_wolf.csv` | Bootstrap block lengths and step-down adjusted p-values | P, R |
| `memory.csv` | Smoothed probability instead of recovery memory | Q |
| `cocoa.csv` | Cocoa by year and subperiod | S |
| `placebo2000_1.csv` to `placebo2000_7.csv` | Wrong-date and within-size placebos with 2,000 draws | T |

**Reproducibility.** Every file except those of the 15-feature LightGBM models comes back to about 14 decimals after a clean rebuild of `outputs/panel/`.
The 15-feature LightGBM models are more sensitive: a rebuild can change the panel in its 14th decimal, which moves a few observations across histogram bins.
`lgbm_rebuild.csv` shows both runs. ES95 moves by at most 0.007 percentage points, and the sign and 95% significance of each ES95 difference from the rule stay the same.

## Third batch of checks (`checks2.py`, `posthoc/outputs_checks2/`)

Run without a written plan; see the note on batch 6 in [`plan.md`](plan.md).

    python posthoc/checks2.py                # all parts; or name some: thresholds, buffer, fz

| File | Content | Plan |
|---|---|---|
| `thresholds_*.csv` | Thresholds from each commodity's own past scores | V |
| `buffer_*.csv` | No-trade buffers, and days on which no order is filled | W |
| `fz_*.csv` | Models trained on a joint value-at-risk and expected-shortfall loss | X |

`*_policies.csv` holds policy results, `*_contrasts.csv` paired differences with 20-day block-bootstrap 95% intervals, `*_daily.csv` daily portfolio returns.
The joint-loss results can move slightly with the number of numerical threads.

Released under the repository's GNU GPL v3. For research only; not investment advice.
