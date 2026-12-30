# Hedging study: ten-seed check of the image network's gain

Does an image-and-feature network (Hybrid) set a better calendar-spread hedge ratio than a feature-only network (MLP) because of what the images show?
The networks are retrained with ten seeds and a longer budget, the MLP is tuned, and the images are replaced by shuffled, past, noise or blank ones.

**This check is exploratory.** [`plan.md`](plan.md) was written before the runs, after the original results were known.

## Run

`rerun.py` needs the replication package of the hedging study (v1.1) in `pkg/agri-futures-imaging-hedging/` beside it, with its price data restored as that package explains.
It imports the package's modules unchanged and reads its `out/v2/` files.

    python rerun.py stored                                   # HE of the ratios shipped with the package
    python rerun.py check                                    # this training loop against the original one
    python rerun.py train --markets conf --seeds 0-9 --procs 6
    python rerun.py step0                                    # retrained seed 0 against the original results
    python rerun.py train --markets dev --seeds 0-9 --procs 6
    python rerun.py eval --markets conf --tag conf
    python rerun.py eval --markets dev --tag dev

The published numbers come from Python 3.13.14, numpy 2.5.3, pandas 3.0.5 and torch 2.14.1 (CPU). Weekly ratios can differ slightly between computers.
All 10,260 jobs finished (28,500 trained networks, since one job can train several). Noise images are drawn separately for each seed. `eval` also writes seed-level, bootstrap and run-level tables, which are not stored here because of their size.

## Results (`results/`)

| File | Content |
|---|---|
| `summary_conf.csv`, `summary_dev.csv` | Cost-adjusted hedge effectiveness (HE) by market and model: mean, s.d. and range over ten seeds, and the ensemble (`_ens`); within-year s.d. of the hedge ratio |
| `contrasts.csv` | Differences in ensemble HE (`dHE`) with 95% block-bootstrap intervals (8-week blocks, 2,000 draws, unadjusted) |

`conf` and `conf4` are the four confirmation markets (sugar, coffee, cocoa, cotton); `dev` and `dev3` are corn, soybeans and wheat.

| Model in `summary_*` | Name in `contrasts` | Meaning |
|---|---|---|
| `A_Hybrid`, `A_MLP` | `hyb15`, `mlp15` | Original budget: 15 epochs, patience 3 |
| `B_Hybrid`, `B_MLP` | `hyb`, `mlp` | 50 epochs, patience 5 |
| `B_MLPsel` | `sel` | MLP with weight decay and dropout chosen on validation loss |
| `B_HybridCost`, `B_MLPselCost` | `hybc`, `selc` | The same with trading costs in the training loss |
| `B_Shuf`, `B_Past`, `B_Noise`, `B_Zero` | `shuf`, `past`, `noise`, `zero` | Hybrid with shuffled, past, Gaussian-noise or blank images |
| `StaticMV` | `static` | Static minimum-variance ratio |

Released under the repository's GNU GPL v3. For research only; not investment advice.
