"""Third batch of post hoc checks: tail-risk loss, commodity thresholds, position buffer, days without execution.

Run once in December 2026 to answer comments on a complete draft, without a written plan (see plan.md, note on batch 6).
Usage: python posthoc/checks2.py [thresholds] [buffer] [fz]
"""
import json
import os
import sys

from lib import *  # noqa: F401,F403
from scipy.optimize import minimize

DEST = os.environ.get("CHECKS_OUT", f"{ROOT}/posthoc/outputs_checks2")
os.makedirs(DEST, exist_ok=True)
F = signal("abs_fc")
ROWS, DIFF, INSTR, DAILY = [], [], [], {}


def show(name, res):
    m, r = metrics(res)
    ROWS.append(dict(policy=name, **{k: m[k] for k in ("ann", "vol", "es95", "es_sd", "sharpe", "cost", "a", "sw")}))
    DAILY[name] = r
    return r


def diff(name, x, y, draws=2000, seed=5):
    z, rng = pd.concat([x, y], axis=1).dropna().values, np.random.default_rng(seed)

    def f(s):
        a, b = s[:, 0], s[:, 1]
        return np.array([100 * (V.es95(a) - V.es95(b)), 25600 * (a.mean() - b.mean()),
                         V.es95(a) / a.std(ddof=1) - V.es95(b) / b.std(ddof=1)])
    o, b = f(z), np.array([f(z[blocks(rng, len(z))]) for _ in range(draws)])
    lo, hi = np.quantile(b, [.025, .975], axis=0)
    for j, q in enumerate(("es95_pp", "ret_pp", "es_sd")):
        DIFF.append(dict(contrast=name, quantity=q, estimate=o[j], lo=lo[j], hi=hi[j]))


def thresholds():
    """Threshold quantiles taken from each commodity's own past scores; one candidate index for all commodities."""
    own = {}
    for k, score in dict(rule=F, B3=prob).items():
        def run(par, years):
            res, keep = {}, E.INST
            for i in INST:
                E.INST = [i]
                res.update(E.run_policy(P, score, {y: par[y][i] if par[y] else None for y in par}, True, years)[0])
            E.INST = keep
            return res
        ch = {}
        for Y in YEARS:
            best, q = None, {i: score[i][(score[i].index.year >= 2005) & (score[i].index.year < Y)].dropna().values for i in INST}
            sets = {i: E.candidates(q[i] if len(q[i]) > 250 else np.concatenate(list(q.values())), True) for i in INST}
            for n in range(8):
                c = {i: sets[i][n] for i in INST}
                s = E.summarize(run({y: c for y in range(2005, Y)}, (2005, Y - 1)))
                if b0_val[Y]["ann"] - s["ann"] <= .01 and s["a_mean"] >= .5 and (best is None or s["es95"] < best[1]):
                    best = (c, s["es95"])
            ch[Y] = best and best[0]
        r, pooled = run(ch, TEST), fit_policy(score)[0]
        own[k] = show(f"{k}_own_thresholds", r)
        own[k + "_pooled"] = show(f"{k}_pooled", pooled)
        for i in INST:
            INSTR.append(dict(policy=k, instrument=i, es95_pooled=V.es95(pooled[i].net.dropna()), es95_own=V.es95(r[i].net.dropna()),
                              a_pooled=pooled[i].a.mean(), a_own=r[i].a.mean()))
        diff(f"{k} own - pooled", own[k], own[k + "_pooled"])
    diff("rule own - B3 pooled", own["rule"], own["B3_pooled"])
    diff("rule own - B3 own", own["rule"], own["B3"])


def _policies():
    sel = pd.read_csv(f"{ROOT}/outputs/selected_params.csv").query("policy == 'B2'")
    par = {int(r.test_year): (dict(thL=r.thL, thR=r.thR, thP=r.thP, m=int(r.m)) if r.feasible else None) for r in sel.itertuples()}
    caps = {int(k): v for k, v in json.load(open(f"{ROOT}/posthoc/outputs/caps.json"))["cap_b3"].items()}
    return dict(B0=b0, B2=E.run_policy(P, prob, par, False, TEST)[0], B3=b3, rule=fit_policy(F)[0], cap=cap_path(caps, TEST))


def _simulate(res, target):
    """Re-simulate each commodity with positions target(i, panel, wanted position)."""
    out = {}
    for i in INST:
        o, n = P[i], res[i]
        t = o.n0.copy()
        t.loc[n.index] = n.a.fillna(1) * o.n0.loc[n.index]
        s = core.simulate_positions(o[["dP", "roll_today", "valued", "unscorable"]], target(i, o, t), i)
        s["unscorable"] = o.unscorable
        s = s.loc[n.index].copy()
        s["a"], s["net"] = n.a, (s.gross - s.cost) / core.K
        out[i] = s
    return out


def buffered(width):
    """No trade while the held position is within width x the average position (|F| = 10); a pause still closes it."""
    def f(i, o, t):
        b = (width * (0.10 * core.K / 16) / (o.sigma_price * core.cfg.loc[i, "Pointsize"])).fillna(0).values
        v, q, h, c = t.values, o.valued.values == 1, np.zeros(len(t)), 0.
        for k in range(len(v)):
            if q[k]:
                c = 0. if v[k] == 0 else min(max(c, v[k] - b[k]), v[k] + b[k])
            h[k] = c
        return pd.Series(h, o.index)
    return f


def no_execution(z, extra):
    """No trade at closes with a price change of at least z s.d., or on the next `extra` days; rolls still trade."""
    def f(i, o, t):
        big = (o.dP.abs() / o.sigma_price.shift(1)) >= z
        lock = big.copy()
        for d in range(1, extra + 1):
            lock |= big.shift(d, fill_value=False)
        L, v, h, c = lock.values, t.shift(1).values, np.zeros(len(t)), 0.
        q, roll = o.valued.values == 1, o.roll_today.values == 1
        for k in range(1, len(v)):
            if q[k] and (roll[k] or not L[k]):
                c = v[k] if v[k] == v[k] else 0.
            h[k] = c
        return pd.Series(h, o.index).shift(-1).ffill()
    return f


def buffer():
    pol = _policies()
    for tag, f in {"buffer 0%": buffered(0), "buffer 10%": buffered(.1), "buffer 20%": buffered(.2),
                   "no trade 3 s.d.": no_execution(3, 0), "no trade 2.5 s.d.": no_execution(2.5, 0),
                   "no trade 3 s.d. +2 days": no_execution(3, 2)}.items():
        r = {k: show(f"{k}, {tag}", _simulate(v, f)) for k, v in pol.items()}
        for a, b in (("B3", "B2"), ("rule", "B3"), ("cap", "B3")):
            diff(f"{a} - {b}, {tag}", r[a], r[b])


def _fz_scores(feats, extra, al=.05):
    """Joint VaR-ES model on the FZ0 loss: ES = -exp(x'a), VaR = ES x logistic(x'b); pooled, refitted every January.
    Target: the one-day net return (%) of the shadow ledger earned after execution at the next close."""
    pan = pd.concat([P[i].assign(date=P[i].index, y1=P[i].r0.shift(-2) * 100, av=pd.Series(P[i].index, P[i].index).shift(-2),
                                 ls=np.log(P[i].sigma0), lf=np.log(P[i].abs_fc.clip(lower=.25))) for i in INST])
    pan, cols, out = pan[pan.valid == 1], feats + extra, []

    def loss(y, v, e):
        hit = (y <= v) * 1.
        return -hit * (v - y) / (al * e) + v / e + np.log(-e) - 1, hit
    for Y in range(2005, 2025):
        tr = pan[(pan.av < pd.Timestamp(f"{Y}-01-01")) & pan.y1.notna() & (pan.n0.abs() > 0)].dropna(subset=cols)
        te = pan[pan.date.dt.year == Y].dropna(subset=cols)
        lo, hi = tr[cols].quantile(.01), tr[cols].quantile(.99)
        A = tr[cols].clip(lo, hi, axis=1)
        m, s = A.mean(), A.std()
        X, y = np.c_[np.ones(len(A)), ((A - m) / s).values], tr.y1.values
        k, pen = X.shape[1], 1e-4

        def f(w):
            a, b = np.clip(X @ w[:k], -6, 4), np.clip(X @ w[k:], -8, 8)
            e, g = -np.exp(a), 1 / (1 + np.exp(-b))
            v = e * g
            L, I = loss(y, v, e)
            dv, de = (1 - I / al) / e, I * (v - y) / (al * e * e) - v / e ** 2 + 1 / e
            ga, gb = X.T @ ((de + dv * g) * e) / len(y), X.T @ (dv * e * g * (1 - g)) / len(y)
            return (L.mean() + pen * (w[1:k] @ w[1:k] + w[k + 1:] @ w[k + 1:]),
                    np.r_[ga + 2 * pen * np.r_[0, w[1:k]], gb + 2 * pen * np.r_[0, w[k + 1:]]])
        w0, q = np.zeros(2 * k), np.quantile(y, al)
        w0[0], w0[k] = np.log(-y[y <= q].mean()), 1.
        w = minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x
        Z = np.c_[np.ones(len(te)), ((te[cols].clip(lo, hi, axis=1) - m) / s).values]
        e = -np.exp(Z @ w[:k])
        out.append(pd.DataFrame(dict(date=te.date.values, instrument=te.instrument.values, p=-e, v=e / (1 + np.exp(-Z @ w[k:])), e=e, y=te.y1.values)))
    d = pd.concat(out, ignore_index=True)
    t = d[(d.date >= "2008") & d.y.notna()]
    L, I = loss(t.y, t.v, t.e)
    return d, t.assign(loss=L, hit=I)


def fz():
    rule, base, skill, L = show("rule", fit_policy(F)[0]), E.portfolio(b3), [], {}
    for n, (a, b) in dict(FZ_15=(core.FEATS, ["ls"]), FZ_14=(OTHER, ["ls"]), FZ_F=(["abs_fc"], ["lf"]),
                        FZ_15_log=(core.FEATS, ["ls", "lf"])).items():  # last model added after the first three were seen
        d, t = _fz_scores(a, b)
        s = by_inst(d)
        rho = np.mean([s[i].corr(P[i].abs_fc, method="spearman") for i in INST])
        skill.append(dict(model=n, n=len(t), fz0_loss=t.loss.mean(), var_hit=t.hit.mean(), rank_corr_with_abs_F=rho))
        L[n] = t.set_index(["date", "instrument"]).loss
        r = show(n, fit_policy(s)[0])
        diff(f"{n} - B3", r, base)
        diff(f"{n} - rule", r, rule)
    daily, rng = pd.DataFrame(L).dropna(), np.random.default_rng(5)      # paired loss differences, 20-day blocks of dates
    for a, b in (("FZ_15", "FZ_F"), ("FZ_14", "FZ_15"), ("FZ_15_log", "FZ_F")):
        g = (daily[a] - daily[b]).groupby("date").agg(["sum", "count"]).values
        bs = []
        for _ in range(2000):
            z = g[blocks(rng, len(g))]
            bs.append(z[:, 0].sum() / z[:, 1].sum())
        lo, hi = np.quantile(bs, [.025, .975])
        DIFF.append(dict(contrast=f"{a} - {b}", quantity="fz0_loss", estimate=g[:, 0].sum() / g[:, 1].sum(), lo=lo, hi=hi))
    pd.DataFrame(skill).to_csv(f"{DEST}/fz_skill.csv", index=False)


PARTS = dict(thresholds=thresholds, buffer=buffer, fz=fz)
if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        for x in (ROWS, DIFF, INSTR):
            x.clear()
        DAILY.clear()
        PARTS[part]()
        pd.DataFrame(ROWS).to_csv(f"{DEST}/{part}_policies.csv", index=False)
        pd.DataFrame(DIFF).to_csv(f"{DEST}/{part}_contrasts.csv", index=False)
        pd.DataFrame(DAILY).to_csv(f"{DEST}/{part}_daily.csv")
        if INSTR:
            pd.DataFrame(INSTR).to_csv(f"{DEST}/{part}_by_commodity.csv", index=False)
        print(part, "done", flush=True)
