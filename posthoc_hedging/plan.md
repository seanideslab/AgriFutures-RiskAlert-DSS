# Hedging study: checks prompted by a simulated referee report
Written 2026-12-28, before any of these runs. All H1'-H3' results and the diagnostics of Appendix D.6 were already known.
The results are exploratory. The frozen seed-0 verdicts stay in the paper unchanged. No original file or output is overwritten.

## Step 0. Locate and reproduce
Find the original Stage 2, Task B code, pinned data (commit bbe29e1) and stored weekly hedge ratios.
Re-run the feature-only MLP and Hybrid at seed 0 with the original settings. Targets, confirmation average, cost-adjusted HE:
MLP 0.9411, Hybrid 0.9483, static MV 0.9497. If the difference exceeds 0.0005, stop and report before going on.
Record hardware, library versions and time per fold, and the original optimizer, learning rate, batch size, weight decay, dropout and early-stopping rule.

## Step 1. Stronger feature-only networks (same features, folds, purging, validation split)
a. MLP + weight decay {1e-4, 1e-3, 1e-2} x dropout {0, 0.2, 0.5}, chosen per fold on the inner validation loss only.
b. (a) with one-way trading costs of ratio changes added to the training loss.
c. Hybrid with the loss of (b), so that the comparison stays like for like.

## Step 2. Image controls (Hybrid architecture, original loss)
a. all-zero images; b. Gaussian noise images with each channel's training mean and s.d. Existing shuffled and past-image controls are extended to the new seeds.

## Step 3. Seeds and training length
Seeds 0-9 for MLP, Hybrid, Step 1 and Step 2 models. Up to 50 epochs, early stopping on inner validation loss (patience 5), best epoch restored.
Save training and validation loss per epoch. Seeds 0-9 of MLP and Hybrid are also run with the original 15-epoch budget.

## Reporting
Every run is reported. Per seed and for the 10-seed ensemble: cost-adjusted HE by market and the four-market average, 8-week block bootstrap, 2,000 draws.
Main contrasts: Hybrid - best regularized MLP (1a, 1b); 1a/1b - static MV; zero, noise, shuffled - MLP and Hybrid - each of them.

## Reading, fixed now
- Regularized MLP level with Hybrid (interval includes 0): H3' is the repair of a weak benchmark; say so in the abstract and Section 5.
- Hybrid still better than the regularized MLP and than zero, noise and shuffled images: images carry information; the present conclusion is withdrawn.
- Hybrid better than the regularized MLP but level with zero or noise images: an effect of the extra branch, not of images.
- Any network better than static MV with an interval above 0: the statement that networks do not beat simple ratios is withdrawn.

## Amendment 1 (2026-12-28, after reading the original code, before any run)
Facts from the v1.1 replication package: 15 features, MLP 32-32; Adam, lr 1e-3, weight decay 1e-4, batch 128, dropout 0.2; at most 15 epochs, patience 3;
validation = last 15% of the training pool after a 10-day gap. The feature-only network was therefore already regularized; the grid of Step 1 contains the original setting.
The code for seeds 1-2, the within-partition shuffle, past images and the widened MLP is not in the package. Seed 0 is the original seed formula;
seeds 1-9 add 1000003*k to it. The shuffle and past-image controls are rewritten from the manuscript's description and will not match the earlier seeds digit for digit.
Order: confirmation markets first (sugar, coffee, cocoa, cotton), then the three development markets. Training samples are thinned by 2 as in the original.
In Step 1 the setting is chosen per market and fold by the validation loss averaged over the 10 seeds, never by test results.
In 1b/1c the training and validation loss is the mean square of the cash flow after one-way costs on |h_t - h_(t-1)|, with samples in time order.

## Step 0 result and implementation choices (2026-12-28, before any new-model result was seen)
Reproduced on the author's laptop (CPU, Python 3.13.14, torch 2.14.1). Confirmation average, cost-adjusted HE: MLP 0.94112 (target 0.9411),
Hybrid 0.94835 (0.9483), static MV 0.94969 (0.9497). All seven price files match their SHA-256. Hybrid weekly ratios are not bit-identical
(mean absolute difference 0.003-0.018, largest 0.22), HE changes by 0.0002 or less per market.
1. Cost loss: squared net cash flow; the previous ratio is the previous sample in time order. Training samples are 2 days apart (validation 1 day),
   while decisions are 5 days apart, so turnover costs are lighter in training than in evaluation. To be stated in the paper.
2. Cost batches are contiguous blocks of 128 in random order; the first sample of a block carries no cost.
3. Hybrid variants share seeds, and so do MLP settings, so comparisons are paired by seed.
4. The only dropout is in the fusion head.

