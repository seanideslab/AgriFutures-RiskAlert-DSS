# Extension to December 2026 with contract settlement prices

Tests the frozen policies on April 2024 – December 2026, using daily settlement prices of individual contracts (Databento, GLBX.MDP3 and IFUS.IMPACT).

- `rules.md`: period, data, contrasts and reading of each outcome, written before the contract prices were obtained; the execution note was added afterwards (in Chinese).
- `db.py`, `dl.py`, `cb.py`, `run_dl.py`, `fix.py`, `px.py`: retrieval and assembly of settlement prices, and the comparison with the main database. A Databento account is needed; add HTTP basic authentication with your own key in `db.py`. ICE settlements are read from the session-end snapshot at 18:00 New York time (`stat_type` 3).
- `extend_real.py`: appends the prices to the roll calendar (run in place of `live/extend.py`, then `live/build.py`).
- `ext_test.py`: the planned tests. `ext_diag.py`, `ext_d2.py`: checks added after the results were seen.
- `outputs/`: log, metrics, daily portfolio returns by policy.

The prices are licensed and are not included. Scripts use the working paths of the original run (`/tmp/w`).
