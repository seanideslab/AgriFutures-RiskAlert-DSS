> Analysis plan, kept as written. Each part was dated before its own runs, but all parts are post hoc: the main results were already known,
> and Addenda 2–4 followed the results of the parts before them. Square brackets mark the only wording changed for publication.
> "Study 2" and "B3" are the study and the stateful AI policy in this repository.
>
> **Not planned in advance:** the position-size rule itself (|forecast| fed to B3's state machine), the wrong-date test of the volatility signal,
> and the fixed-threshold, subperiod and single-commodity checks (`robustness.csv`).

# Stale-signal placebo for Study 2 (B3): analysis plan
Written 2026-12-27, before any delayed or shifted policy result was computed. Post hoc and exploratory: Study 2 (real time)
and [a separate unpublished study] (probability-level delay results) were already known.

Question: does the B3 policy result depend on WHEN the risk probability says risk is high, or only on how much exposure it removes?

Data/engine: AgriFutures-RiskAlert-DSS @3bdd771, spec-v2.1, stored out-of-sample probabilities, test 2008-01..2024-03.
Engine check: real-time B3 must reproduce the stored daily P&L.

A. Delay. Each commodity's probability is lagged d trading rows, d = 0,1,2,3,4,5,10,20,60,250.
   Same yearly thresholds, trades, costs, state machine as B3 (primary). Secondary: thresholds re-selected on delayed probabilities.
   This is a pure lag of the stored probability, not [that study's] re-computed features.
B. Timing placebo. The real B3 multiplier path is rotated in time by one random offset common to all commodities
   (at least 250 rows each way), 2,000 draws, seed 20261227. Exposure distribution and persistence are kept, timing is destroyed.
C. Probability placebo. Same rotation applied to the probabilities, passed through B3's state machine, 500 draws.

Outcomes (portfolio): annual net return, volatility, ES95, ES95/daily SD, return-to-volatility, maximum drawdown,
mean multiplier, switches/yr, cost/yr; and return minus B0 scaled to the same realized volatility.
Primary: ES95 and return minus volatility-matched B0. Placebo p (one-sided, B3 better) = (1+#placebo at least as good)/(N+1).
Moving-block bootstrap (20 days, 2,000) for delay d minus real time.
Reading rule: if real-time B3 lies inside the central 95% of B on both primaries, the result is attributed to lower exposure;
if it is better than 97.5% on either, timing is credited for that outcome. All results are reported either way.

# Addendum 2 (2026-12-27, before running these; after seeing A-C and the one-variable |forecast| rule)
D. Nested information. Same logistic, walk-forward and B3 machine with (i) |forecast| only, (ii) all features except |forecast|,
   (iii) all 15 (B3). If (i) does as well as (iii) on ES95, the other 14 features add no decision value.
E. Position-stratified placebo. Shuffle B3's daily multiplier only among days of the same commodity, same calendar year and same
   |forecast| quintile (500 draws). Position size is held fixed, all other timing destroyed. Compared on GROSS ES95 since shuffling
   creates artificial switches. If real B3 is not better, its timing is position size only.
F. Plain cap. Position = sign(F)*min(|F|,c); c chosen each January on 2005..Y-1 so that validation volatility equals B3's
   validation volatility. No model, no states. Compared with B3 and B5 on ES95 and return.

# Addendum 3 (2026-12-27, before running; prompted by D: the 15-feature model forecasts better but cuts tail loss less than |forecast|)
G. Label check. B3's label scales the loss budget by the strategy's own recent volatility, so it asks "is this loss large for this strategy now",
   while ES95 counts absolute loss. Retrain the same 15-feature and 1-feature logistics on an absolute label: 5-day loss > 1.5*sqrt(5)*
   (expanding median of sigma0 up to t). If the 15-feature model then beats the |forecast| rule on ES95, the failure is the label;
   if not, the extra features add no decision value under either label. Skill is measured on each label's own events.

# Addendum 4 (2026-12-27, before running; suggested by two external AI reviews after seeing A-G)
H. Residual signal. Each January, regress past B3 log-odds on a cubic in |forecast| (past out-of-sample predictions only); feed the residual to
   the same machine; rotate its exposure path (500 draws). No timing gain = the model holds no timing beyond position size.
I. Size-neutral label. Loss budget = 1.5*sqrt(5)*daily target risk of the current position. Refit the 15-feature logistic; skill and policy.
J. Within-year rotation of the B3 and |forecast|-rule paths (500 draws each; offset 20 days or more inside each year).
K. Cap c matched to the |forecast| rule's validation volatility: does the state machine add to truncation?
L. ES95/daily s.d. differences with block bootstrap; leave-one-commodity-out and leave-one-year-out ES95 difference, rule minus B3.

Execution notes for Addendum 4: 300 rotations were run instead of the planned 500 (smallest p = 1/301). The regression in H uses past out-of-sample predictions from 2005; for 2005 itself, which is validation only, it is fitted in-sample. All results are reported in review_tests.json.

# Addendum 5 (2026-12-28, before running; prompted by a simulated referee report on the v2 manuscript, after all of A-L were known)
M. Scale-mixture counterfactual. Keep each day's |F| path and the exposure path of every policy; permute the days of the six commodities'
   volatility-standardized returns jointly (2,000 draws; also within calendar year), before costs. Compare the actual ES95/s.d. difference
   (cap - B0, rule - B0, B3 - B0) with its permutation distribution. The permutation mean is the part that comes from trimming the scale mixture;
   the remainder is the part that needs large positions to coincide with bad standardized returns. Both parts are reported.
N. Stronger models. LightGBM classifier (200 trees, learning rate 0.03, 15 leaves, min 200 per leaf, L2 = 1; not tuned) on the original and the
   absolute label with all 15 features; LightGBM 95% quantile regression of the 5-day loss in capital units with all 15 features (direct tail target).
   Same walk-forward, state machine and selection. Read against the |forecast| rule and the cap: if none has a lower ES95, the conclusion does not
   depend on the logistic form; if one does, the conclusion is narrowed.
O. Wider thresholds. Reduce quantiles {.5,.6,.7,.8} and pause quantiles {.7,.8,.9,.95} (pause > reduce), m in {1,3}, for B3 and the rule.
P. Bootstrap block length 20, 40, 60, 120 days and the automatic length (Politis-White 2004, corrected 2009) for the main contrasts.
Q. Alternatives to recovery memory: B2 on an exponentially smoothed probability (half-life 5, 10, 20 days). Switches, cost, ES95.
R. Romano-Wolf step-down over the post hoc ES95 contrasts of Table 3 (block bootstrap, 20 and 60 days).
S. Cocoa. ES95 of B0, B3 and the rule by subperiod and year; which days make the difference.
T. Every wrong-date and within-size placebo repeated with 2,000 draws; the within-size one after costs too.

Execution note (2026-12-28, after the first run of N): the first run gave the quantile model a target of about 1e-6, because the loss was already a
fraction of capital; it is rerun with the loss in percent. In the first run LightGBM on the absolute label had a lower ES95 than the |forecast| rule
(0.260% v 0.305%) at lower volatility (1.80% v 2.21%). Since ES95 falls with volatility, the following matched controls were added after seeing this:
U. for each LightGBM policy, a cap whose validation volatility equals that policy's; ES95/s.d. differences from the rule and from that cap;
   the within-size shuffle of its exposure path (500 draws, before costs); LightGBM with |forecast| only; LightGBM on the size-neutral label.

# Note on batch 6 (2026-12-30, written after the runs; no plan was written beforehand)
V. Thresholds taken from each commodity's own past scores, for B3 and the |forecast| rule. Prompted by the question why the rule protects less in cocoa.
W. No-trade buffer of 10% and 20% of the average position for every policy, and no execution on closes with a move of 2.5 or 3 s.d. or more
   (also with the next two days blocked).
X. Joint value-at-risk and expected-shortfall loss (FZ0, 5%) on the next one-day return: 15 features, the other 14, and |forecast| with its logarithm.
   The 15-feature model had a much higher loss than |forecast| because it lacked log |forecast|; a fourth model, 15 features with log |forecast|,
   was added after seeing this. All four are in fz_policies.csv, fz_skill.csv and fz_contrasts.csv.
All of A to U were known when these were run. Every variant that was run is in posthoc/outputs_checks2/.
