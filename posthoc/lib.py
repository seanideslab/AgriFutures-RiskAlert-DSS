"""Shared helpers for the post hoc placebo and position-size analyses.

Run src/causal_chain.py and src/core.py first (they build outputs/panel/).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/posthoc/outputs"
sys.path.insert(0, f"{ROOT}/src")
import core  # noqa: E402
import evaluation as V  # noqa: E402
import experiment as E  # noqa: E402

INST, TEST, YEARS = E.INST, (2008, 2024), range(2008, 2025)
OTHER = [f for f in core.FEATS if f != "abs_fc"]
P = core.load_all()
pred = pd.read_csv(f"{ROOT}/outputs/predictions/pred_logit.csv", parse_dates=["date"])


def by_inst(df, col="p"):
    return {i: df[df.instrument == i].set_index("date")[col] for i in INST}


prob = by_inst(pred)
_sel = pd.read_csv(f"{ROOT}/outputs/selected_params.csv").query("policy == 'B3'")
b3_params = {int(r.test_year): dict(thL=r.thL, thR=r.thR, thP=r.thP, m=int(r.m)) for r in _sel.itertuples()}
b3_val_vol = _sel.set_index("test_year").val_vol
b3, _ = E.run_policy(P, prob, b3_params, True, TEST)
b0, _ = E.run_policy(P, prob, {}, False, TEST, fixed_mult={y: 1.0 for y in YEARS})
B0 = E.portfolio(b0)
b0_val = {Y: E.summarize(E.run_policy(P, prob, {}, False, (2005, Y - 1), fixed_mult={y: 1.0 for y in range(2005, Y)})[0])
          for Y in YEARS}
idx = {i: b3[i].index for i in INST}
n_min = min(len(idx[i]) for i in INST)


def mult(res):
    return {i: np.nan_to_num(res[i].a.values, nan=1.0) for i in INST}


def metrics(res):
    """Portfolio metrics and daily series. d_vm = return minus B0 scaled to the same realized volatility."""
    r = E.portfolio(res)
    vol, ann, years = r.std() * 16, r.mean() * 256, len(r) / 256
    a = pd.concat({i: x.a for i, x in res.items()}, axis=1)
    switches = sum((x.a.diff().fillna(0) != 0).sum() for x in res.values()) / years / len(INST)
    cost = sum(x.cost.sum() for x in res.values()) / (len(INST) * core.K) / years
    return dict(ann=ann, vol=vol, es95=E.es95(r), es_sd=E.es95(r) / r.std(), sharpe=ann / vol, mdd=V.mdd(r.values),
                a=np.nanmean(a.values), sw=switches, cost=cost, d_vm=ann - B0.mean() * 256 * vol / (B0.std() * 16)), r


def run_path(paths, index=None):
    """Re-simulate trades, rolls and costs for given daily exposure multipliers."""
    index, res = index or idx, {}
    for i in INST:
        o = P[i]
        full = o.n0.copy()
        full.loc[index[i]] = paths[i] * o.n0.loc[index[i]]
        s = core.simulate_positions(o[["dP", "roll_today", "valued", "unscorable"]], full, i)
        s["a"], s["unscorable"] = pd.Series(paths[i], index=index[i]), o.unscorable
        s = s.loc[index[i]].copy()
        s["net"] = (s.gross - s.cost) / core.K
        res[i] = s
    return res


def fit_policy(score):
    """B3's state machine, candidate thresholds and yearly selection rule, driven by any score."""
    chosen = {}
    for Y in YEARS:
        best = E.select(P, score, Y, True, b0_val[Y], [], "x")
        chosen[Y] = best[0] if best else None
    return E.run_policy(P, score, chosen, True, TEST)[0], sum(v is None for v in chosen.values())


def signal(col):
    return {i: P[i][col].where(prob[i].reindex(P[i].index).notna()) for i in INST}


def cap_path(c_by_year, years):
    """Position = sign(F) * min(|F|, c)."""
    index, paths = {}, {}
    for i in INST:
        o = P[i]
        index[i] = o.index[(o.index.year >= years[0]) & (o.index.year <= years[1])]
        c = np.array([c_by_year[y] for y in index[i].year])
        f = o.abs_fc.loc[index[i]].fillna(0).values
        paths[i] = np.where(f > 0, np.minimum(1, c / np.maximum(f, 1e-9)), 1.0)
    return run_path(paths, index)


def fit_cap(target_vol, steps):
    """Yearly cap c whose volatility on 2005..Y-1 equals target_vol[Y]."""
    caps = {}
    for Y in YEARS:
        lo, hi = 0.1, 20
        for _ in range(steps):
            c = (lo + hi) / 2
            v = E.portfolio(cap_path({y: c for y in range(2005, Y)}, (2005, Y - 1))).std() * 16
            lo, hi = (c, hi) if v < target_vol[Y] else (lo, c)
        caps[Y] = c
    return cap_path(caps, TEST), caps


def relabel(budget):
    """Panels whose event is L0 > budget(panel)."""
    out = {}
    for i in INST:
        o, b = P[i].copy(), budget(P[i])
        o["y"] = np.where(o.L0.isna() | b.isna(), np.nan, (o.L0 > b).astype(float))
        out[i] = o
    return out


def absolute_label():
    return relabel(lambda o: 1.5 * np.sqrt(5) * o.sigma0.expanding(min_periods=40).median())


def size_neutral_label():
    return relabel(lambda o: 1.5 * np.sqrt(5) * o.abs_fc / 10 * 0.10 / 16)


def blocks(rng, n, length=20):
    starts = rng.integers(0, n - length + 1, int(np.ceil(n / length)))
    return (starts[:, None] + np.arange(length)).ravel()[:n]
