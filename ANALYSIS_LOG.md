# Analysis log

All analyses run after the original results, in order, with every variant tried. Section and table numbers are those of an earlier draft. `outputs/experiment_log.csv` (680 rows) is the routine threshold grid of the original study: 40 candidate settings across six policies, in each of 17 test years.

| Batch | Analysis | What was already known | Outcome |
|---|---|---|---|
| 1 | Delay of the B3 probability by 0–5, 10, 20, 60 and 250 days | Results of the original study; delay results of a related working paper on the same alert | Slow decay (Table B.4) |
| 1 | Wrong-date rotation of the B3 exposure path (2,000 draws) and of the probabilities (500 draws) | As above | Timing in ES95, not in return |
| 1 (unplanned) | Same state machine driven by \|F\|; rotation of its path and of the existing volatility signal (500 draws each) | The first delay and rotation results, and that the model’s coefficient on \|F\| is positive | \|F\| rule below B3; volatility signal has no timing |
| 2 | Logit on \|F\| only; logit on the other 14 features | Batch 1 | Better forecast, worse protection |
| 2 | Shuffle within commodity, year and \|F\| quintile (500 draws) | Batch 1 | Small residual timing gap before costs |
| 2 | Plain cap at B3’s validation-period volatility | Batch 1 | ES95 close to B3 |
| 3 | Absolute-loss label with 15, 1 and 14 features | Batches 1–2 | Closes most of the gap; extra features do not help |
| 4 | Residual of the B3 log-odds on a cubic in \|F\| (300 draws) | Batches 1–3 | No timing |
| 4 | Label relative to current position size (300 draws) | As above | No skill and no timing |
| 4 | Within-year rotation of B3 and of the \|F\| rule (300 draws each) | As above | Timing remains |
| 4 | Cap at the \|F\| rule’s validation-period volatility | As above | Edge of the rule over the cap not significant |
| 4 | Bootstrap of ES95 / s.d.; leave-one-commodity-out and leave-one-year-out | As above | Table B.5 |
| 5 | Permutation of standardized returns with every position kept (2,000 draws) | Batches 1–4 | Half of the cap’s thinning is arithmetic; the rule’s is not (Table 4) |
| 5 | Boosted trees on the original and absolute labels and on the 95% quantile | As above | Lower ES95 at lower volatility (Table 6) |
| 5 (after first results) | Caps matched to each boosted policy; \|F\|-only and size-relative boosted models; skill by position size | The first boosted results | Extra features do not help; skill on small positions only |
| 5 | Wider thresholds, smoothing instead of memory, block lengths, step-down adjustment, cocoa by period | As above | Section B.5 |
| 6 (unplanned) | Commodity-specific thresholds; position buffers of 10% and 20%; days without execution at 2.5 and 3 s.d. | Batches 1–5 | Rule minus alert unchanged; pooled thresholds explain cocoa (Section B.6) |
| 6 (unplanned) | Joint value-at-risk and expected-shortfall loss: 15 features, 14 features, \|F\| only; then 15 features with log \|F\| | As above | The model reproduces position size (Table 6 and Section B.6) |
| 7 (planned) | Extension to December 2026 on contract settlement prices: rule minus alert and cap minus alert | Batches 1–6; a trial on partly synthetic prices | Both controls have a lower ES95 (Table 8, Section B.7) |
| 7 (after first results) | Extension without 2025; alert with its 2024 thresholds; single-input model | The extension results | Ranking unchanged; cap minus alert not significant with the 2024 thresholds |
| 8 (planned) | Quoted spreads; eight further markets: rule minus alert and cap minus alert | Batches 1–7; data quality in the new markets | Rule worse than the alert, cap close to it (Section B.8) |
| 8 (after first results) | Subperiods, livestock and crops, years with admissible thresholds; single-input model; shuffle within position-size groups; 14-market portfolios | The planned results in the new markets | Single-input model has the lower ES95 (Table B.16) |
| 9 (unplanned) | ES95 / s.d. in every sample; cuts by position size; absolute-loss label in the new markets | Batches 1–8 | No detectable difference at equal volatility in the new markets; cuts on small positions come from the label (Tables B.17 and B.18) |
| 10 (selection: readings written first) | Threshold selection without a return tolerance and with a volatility target; a cap at half the base volatility; joint loss on five-day targets (unplanned) | Batches 1–9, including the switched-off years | No switch-offs remain; the model still reproduces position size (Section B.9, Table B.10) |
| 11 (unplanned) | Pauses replaced by half positions; extension ratios without 2025 and with years scaled to equal volatility | Batches 1–10 | Pauses raise the alert’s ratio; 2025 does not (Section B.10) |
| 12 (unplanned) | Independent cap in every sample, with targets of 40%, 50% and 60% of the base volatility | Batches 1–11; the 50% cap had been run in batch 10 | Below the alert or indistinguishable from it at 50% (Table B.21) |
| 12 (reading written first) | Exposure trained on portfolio ES95, 15 features against \|F\|, in four samples; stronger ridge penalty | Batches 1–11 | No thinner tail from the additional features; lower ES95 in one sample (Table B.22) |
| 13 (unplanned) | Shuffle within position-size groups in the eight markets, extended from 390 to 2,000 draws; interval over dates for both groups of markets | Batches 1–12; the 390-draw result | Small residual timing effect, clear in the eight markets only (Section B.8) |
| 14 | Position cap at 30%, 70% and 80% of base volatility and comparison at the alert's realized volatility; 2008-2024Q1 costs re-priced with quoted-spread multiples (wheat 1.56, cocoa stress days 1.45), monthly quoted averages, and spreads x2 and x3; cost split into position changes and rolls; 15 inputs against position size by learner | All earlier results | No |
| 15 | ES95 / s.d. of the single-input model, the alert and the 50% cap without the return limit and without 2009; kurtosis implied by varying exposure; closures replaced by half positions; permuted standardized returns | All earlier results, after a remark that exposure dispersion and the 2009 switch-off could explain the eight-market result | No |
| 16 | Sharpe and Calmar ratios, VaR95, ES97.5 and ES99 for four policies in all four samples; ES95 / s.d. by market and by sector; ES99 without the return limit and without 2009 | All earlier results, after a request to show measures other than ES95 and single markets | No |
