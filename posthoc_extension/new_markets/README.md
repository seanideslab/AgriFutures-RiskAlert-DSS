# Eight further markets and measured spreads

`rules.md` was written before any position or policy result in these markets; the execution note was added afterwards (in Chinese).

- `nchk.py`, `nbuild.py`: data checks and roll chains (soybean meal, soybean oil, hard red winter wheat, live cattle, feeder cattle, lean hogs, cotton No. 2, orange juice; same database and commit as the main study).
- `ntest.py`: planned contrasts. The same script run on the six original markets reproduces the main results.
- `ndiag.py`, `ndiag2.py`, `nF2.py`, `nFm.py`, `n14.py`: checks added after the planned contrasts.
- `ndl.py`, `ndl2.py`, `nx.py`, `nbuild2.py`: settlement prices for April 2024 – December 2026 (Databento account needed).
- `sdl.py`, `spr.py`: quoted spreads of the held contract before settlement, and costs based on them.
- `savF.py`, `nEV.py`: single-input model series for the extension, and all contrasts repeated at equal volatility (ES95 / s.d.) in four samples and in the 14-market portfolios; added after the results were known.
- `nCUT.py`, `nABS.py`: where exposure cuts fall by position size, and the 15-feature model with an absolute-loss label; added last.
- `outputs/`: logs and daily portfolio returns by policy.

Prices and quotes are licensed and not included. Scripts use the working paths of the original run (`/tmp/w`).
