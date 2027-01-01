# Threshold selection without a return tolerance; joint VaR-ES loss on five-day targets

`rules.md` (in Chinese) was written after the switched-off years were known and before these runs; the execution note was added afterwards. The five-day targets had no written plan.

- `nSEL.py`: validation results of every candidate threshold setting, by sample (`old`, `oldx`: six markets to 2024Q1 and to December 2026; `new`, `newx`: eight further markets) and policy.
- `nSELe.py`: the three selection rules (R: return tolerance, N: none, V: half the base volatility), bootstrap probability that no setting passes, and re-simulated policies.
- `nCK.py`, `nPOOL.py`: years in which the rules choose different settings; 14-market combination.
- `nFZ5p.py`: joint VaR-ES model on the five-day maximum cumulative loss (`mcl`) or five-day net return (`net`).
- `outputs/`: logs and daily portfolio returns.

Scripts use the working paths of the original run (`/tmp/w`) and need the licensed settlement prices for the samples after March 2024.

Added later:

- `nSELf.py`: as `nSELe.py`, but for `newx` the state machine carries over from 2008 instead of restarting in January 2024 (the rule's ES95 is 0.331 and not 0.334). `select_newx.txt`, `daily_newx.csv` and `pool_14_ext.txt` come from this version.
- `nZI.py`: pauses replaced by half positions under permuted returns. `nMIX.py`: ES95 / s.d. in the extension by year, without 2025, and with years scaled to equal volatility.
- `nCAPF.py`: position cap calibrated each January to 40%, 50% or 60% of the base strategy's validation volatility, without any output of the alert. `nPORT.py`: exposure multiplier trained on the ES95 of the equal-weight portfolio (reading fixed in the docstring before the run). `nTAB.py`: differences from the alert by sample and for 14 markets, on all dates.
- `nSHUF.py`: shuffle of the alert within market, year and position-size group, 2,000 draws in the six and the eight markets, with a block-bootstrap interval over dates for the residual timing share.
- `nFRON.py`: position cap at 30% to 80% of base volatility (from `nCAPF.py`) against the alert, and at the alert's realized volatility. `nCOST.py`, `nCOST2.py`: 2008-2024Q1 costs with spreads x1, x2, x3, with the quoted multiples for wheat and cocoa, and with monthly averages of the quotes; split into position changes and rolls. `nSPREXT.py`: assumed and quoted costs from April 2024. `nLRN.py`: 15 inputs against position size, by learner.
- `../../ANALYSIS_LOG.md`: log of all analyses.
