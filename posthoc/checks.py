"""Second batch of post hoc checks (plan.md, addendum 5).

Usage: python posthoc/checks.py [part ...], where a part is mixture, models, model:<name>, neutral_by_size,
grid, blocks, memory, cocoa or placebo1 to placebo7. With no part, all of them run.
"""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import lib
from lib import B0, INST, P, TEST, YEARS, E, V, absolute_label, b0, b0_val, b3, b3_params, blocks, by_inst, core, fit_policy, idx, metrics, mult, prob, run_path, signal, size_neutral_label
import run as R1

lib.OUT = R1.OUT = os.environ.get("CHECKS_OUT", HERE + "/outputs_checks")
os.makedirs(lib.OUT, exist_ok=True)
save = R1.save
DAILY = pd.read_csv(f"{lib.ROOT}/posthoc/outputs/daily_returns.csv", index_col=0, parse_dates=True)
es_sd = lambda x: V.es95(x) / np.std(x, ddof=1)


def mixture():
    rule = fit_policy(signal("abs_fc"))[0]
    import json
    caps = json.load(open(f"{lib.ROOT}/posthoc/outputs/caps.json"))
    res = {"B0": b0, "B3": b3, "rule": rule,
           "cap_b3": lib.cap_path({int(k): v for k, v in caps["cap_b3"].items()}, TEST),
           "cap_rule": lib.cap_path({int(k): v for k, v in caps["cap_rule"].items()}, TEST)}
    dates = B0.index
    W, Z = {}, []
    for i in INST:
        o = P[i]
        ps = core.cfg.loc[i, "Pointsize"]
        s = o.sigma_price.shift(1)
        Z.append((o.dP / s).reindex(dates).fillna(0).values)
        for k, r in res.items():
            W.setdefault(k, []).append((r[i].held.shift(1).fillna(0) * ps * s / core.K).reindex(dates).fillna(0).values)
    Z = np.column_stack(Z)
    W = {k: np.column_stack(v) / 6 for k, v in W.items()}
    names = list(W)
    def stat(z):
        x = np.array([es_sd((W[k] * z).sum(1)) for k in names])
        e = np.array([V.es95((W[k] * z).sum(1)) for k in names])
        return np.r_[x, e]
    act, rng, yr = stat(Z), np.random.default_rng(20261231), dates.year.values
    print("z kurtosis", pd.DataFrame(Z).kurt().round(2).tolist(), dict(zip(names, act.round(4))))
    rows = []
    for how in ("all dates", "within year"):
        D = []
        for _ in range(2000):
            if how == "all dates":
                p = rng.permutation(len(Z))
            else:
                p = np.arange(len(Z))
                for y in np.unique(yr):
                    w = np.where(yr == y)[0]
                    p[w] = rng.permutation(w)
            D.append(stat(Z[p]))
        D = np.array(D)
        n = len(names)
        for j, k in enumerate(names):
            rows.append(dict(permuted=how, quantity="ES95/s.d.", policy=k, actual=act[j], perm_mean=D[:, j].mean(), lo=np.quantile(D[:, j], .025), hi=np.quantile(D[:, j], .975), p_low=(1 + (D[:, j] <= act[j]).sum()) / 2001))
            if k != "B0":
                d, a = D[:, j] - D[:, 0], act[j] - act[0]
                rows.append(dict(permuted=how, quantity="ES95/s.d. minus B0", policy=k, actual=a, perm_mean=d.mean(), lo=np.quantile(d, .025), hi=np.quantile(d, .975), p_low=(1 + (d <= a).sum()) / 2001))
            rows.append(dict(permuted=how, quantity="ES95 (pp, gross)", policy=k, actual=100 * act[n + j], perm_mean=100 * D[:, n + j].mean(), lo=100 * np.quantile(D[:, n + j], .025), hi=100 * np.quantile(D[:, n + j], .975), p_low=(1 + (D[:, n + j] <= act[n + j]).sum()) / 2001))
    save("mixture", rows)
    # standardized returns against position size
    q = []
    for j, i in enumerate(INST):
        f = P[i].abs_fc.shift(2).reindex(dates)
        d = np.sign(P[i].n0.shift(2).reindex(dates)) * Z[:, j]
        q.append(pd.DataFrame(dict(f=f.values, d=d.values, i=i, year=yr)))
    q = pd.concat(q).dropna()
    q["bin"] = pd.cut(q.f, [-1, 5, 10, 15, 21], labels=["0-5", "5-10", "10-15", "15-20"])
    save("std_return_by_size", q.groupby("bin", observed=True).d.agg(n="size", mean="mean", sd="std", es95=lambda x: V.es95(x)).reset_index())
    F = np.column_stack([P[i].abs_fc.shift(2).reindex(dates).fillna(0).values for i in INST]).mean(1)
    big = pd.qcut(F, 4, labels=False)
    S = np.column_stack([np.sign(P[i].n0.shift(2).reindex(dates).fillna(0).values) for i in INST]) * Z
    save("corr_by_mean_size", [dict(quartile_of_mean_F=int(k) + 1, mean_F=F[big == k].mean(), mean_pairwise_corr=(np.corrcoef(S[big == k].T).sum() - 6) / 30) for k in range(4)])


def boost(panel, kind, feats=core.FEATS):
    import lightgbm as lgb
    pan = pd.concat([panel[i].assign(date=panel[i].index) for i in INST], ignore_index=True)
    pan = pan[pan.valid == 1]
    pan["target"] = pan.y if kind == "class" else 100 * pan.L0
    out = []
    for Y in range(2005, 2025):
        cut = pd.Timestamp(f"{Y}-01-01")
        tr = pan[(pan.label_available_date < cut) & pan.target.notna() & (pan.n0.abs() > 0)].dropna(subset=feats)
        te = pan[(pan.date >= cut) & (pan.date < pd.Timestamp(f"{Y + 1}-01-01"))].dropna(subset=feats)
        kw = dict(n_estimators=200, learning_rate=.03, num_leaves=15, min_child_samples=200, reg_lambda=1.0, random_state=0, n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True)
        if kind == "class":
            p = lgb.LGBMClassifier(**kw).fit(tr[feats], tr.target).predict_proba(te[feats])[:, 1]
        else:
            p = lgb.LGBMRegressor(objective="quantile", alpha=.95, **kw).fit(tr[feats], tr.target).predict(te[feats])
        out.append(pd.DataFrame(dict(date=te.date.values, instrument=te.instrument.values, p=p, y=te.y.values, train_rate=tr.y.mean(), target=te.target.values)))
    return pd.concat(out, ignore_index=True)


def boot_es(a, b, L, draws=2000, seed=20261231):
    rng, X = np.random.default_rng(seed), np.column_stack([a, b])
    d = [np.subtract(*[V.es95(s) for s in X[blocks(rng, len(X), L)].T]) for _ in range(draws)]
    return 100 * (V.es95(a) - V.es95(b)), 100 * np.quantile(d, .025), 100 * np.quantile(d, .975), 100 * np.std(d)


def boot_ratio(a, b, L=20, draws=2000, seed=20261231):
    rng, X = np.random.default_rng(seed), np.column_stack([a, b])
    d = [np.subtract(*[es_sd(s) for s in X[blocks(rng, len(X), L)].T]) for _ in range(draws)]
    return es_sd(a) - es_sd(b), np.quantile(d, .025), np.quantile(d, .975)


def within_size(res, draws=500, seed=20261228):
    rng, a, out = np.random.default_rng(seed), mult(res), []
    groups = {}
    for i in INST:
        f, y = P[i].abs_fc.loc[idx[i]], idx[i].year.values
        q = pd.Series(f.values).groupby(y).transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)).values
        groups[i] = [np.where((y == u) & (q == b))[0] for u in np.unique(y) for b in range(5)]
    def gross(paths):
        r = run_path(paths)
        for x in r.values(): x["net"] = x.gross / core.K
        return E.es95(E.portfolio(r))
    real = gross(a)
    for _ in range(draws):
        q = {i: a[i].copy() for i in INST}
        for i in INST:
            for g in groups[i]: q[i][g] = q[i][rng.permutation(g)]
        out.append(gross(q))
    out = np.array(out)
    return dict(ws_real=100 * real, ws_mean=100 * out.mean(), ws_lo=100 * np.quantile(out, .025), ws_hi=100 * np.quantile(out, .975), ws_p=R1.p_low(out, real))


def models(which=None):
    A, N = absolute_label(), size_neutral_label()
    allm = {"lgbm_original": (P, "class", core.FEATS), "lgbm_absolute": (A, "class", core.FEATS), "lgbm_q95": (P, "quantile", core.FEATS),
            "lgbm_absolute_F": (A, "class", ["abs_fc"]), "lgbm_size_neutral": (N, "class", core.FEATS), "lgbm_q95_F": (P, "quantile", ["abs_fc"])}
    for name in ([which] if which else allm):
        panel, kind, feats = allm[name]
        df = boost(panel, kind, feats)
        S = by_inst(df)
        res, nf = fit_policy(S)
        m, r = metrics(res)
        z = df[(df.date >= "2008") & df.y.notna()]
        info = {}
        if kind == "class":
            d = R1.brier_diff("x", z, (z.p - z.y) ** 2 - (z.train_rate - z.y) ** 2)
            info = dict(skill=1 - ((z.p - z.y) ** 2).mean() / ((z.train_rate - z.y) ** 2).mean(), brier_diff=d["diff"], brier_lo=d["lo"], brier_hi=d["hi"])
        info.update(ap=average_precision_score(z.y, z.p), auc=roc_auc_score(z.y, z.p))
        vv = {}
        for Y in YEARS:
            x = E.select(P, S, Y, True, b0_val[Y], [], "x"); vv[Y] = x[1]["vol"] if x else b0_val[Y]["vol"]
        cr = metrics(lib.fit_cap(vv, 14)[0]); c = cr[1]
        info.update({f"cap_matched_{k}": cr[0][k] for k in ("es95", "vol", "ann", "es_sd")})
        for k, y in (("B3", DAILY.B3), ("rule", DAILY.rule), ("cap_matched", c)):
            info.update(dict(zip((f"es_minus_{k}", f"es_minus_{k}_lo", f"es_minus_{k}_hi"), boot_es(r.values, y.values, 20)[:3])))
            info.update(dict(zip((f"ratio_minus_{k}", f"ratio_minus_{k}_lo", f"ratio_minus_{k}_hi"), boot_ratio(r.values, y.values))))
        info.update(within_size(res))
        fc = pd.concat([pd.DataFrame(dict(a=mult(res)[i], f=P[i].abs_fc.loc[idx[i]].values)) for i in INST])
        info["corr_mult_absF"] = fc.corr().iloc[0, 1]
        out = pd.Series(dict(model=name, no_feasible=nf, **m, **info))
        out.to_frame("value").to_csv(f"{lib.OUT}/model_{name}.csv"); r.to_csv(f"{lib.OUT}/daily_{name}.csv")
        print(out.to_string())


def neutral_by_size():
    """Skill of the size-neutral label within ranges of position size, and wrong dates for the policies built on it."""
    N, keep, rows = size_neutral_label(), {}, []
    skill = lambda z: 1 - ((z.p - z.y) ** 2).mean() / ((z.train_rate - z.y) ** 2).mean()
    for name, feats in (("15 features", core.FEATS), ("|F| only", ["abs_fc"]), ("other 14 features", R1.OTHER)):
        df = boost(N, "class", feats)
        if name != "other 14 features":
            print(R1.wrong_dates(name, fit_policy(by_inst(df))[0], 300, 3))
        d = df[(df.date >= "2008") & df.y.notna()].copy()
        for i in INST:
            d.loc[d.instrument == i, "F"] = P[i].abs_fc.reindex(d.loc[d.instrument == i, "date"]).values
        for size, g in [("all", d)] + list(d.groupby(pd.cut(d.F, [-1, 2.5, 5, 10, 21]), observed=True)):
            rows.append(dict(model=name, abs_F=str(size), n=len(g), base_rate=g.y.mean(), skill=skill(g), auc=roc_auc_score(g.y, g.p)))
        keep[name] = d
    k = keep["15 features"].merge(keep["|F| only"][["date", "instrument", "p"]], on=["date", "instrument"], suffixes=("", "1"))
    save("neutral_by_size", rows)
    save("neutral_brier_diff", [R1.brier_diff("15 features - |F| only", k, (k.p - k.y) ** 2 - (k.p1 - k.y) ** 2)])


def grid():
    def wide(scores, memory):
        q = lambda x: float(np.nanquantile(scores, x))
        return [dict(thL=q(.5), thR=q(a), thP=q(b), m=m, qR=a, qP=b) for a, b in itertools.product([.5, .6, .7, .8], [.7, .8, .9, .95]) if b > a for m in ([1, 3] if memory else [1])]
    old, rows, ser = E.candidates, [], {}
    for nm, S in (("B3", prob), ("rule", signal("abs_fc"))):
        for g, c in (("original", old), ("wide", wide)):
            E.candidates = c
            ch = [E.select(P, S, Y, True, b0_val[Y], [], "x") for Y in YEARS]
            res, _ = E.run_policy(P, S, {Y: x[0] if x else None for Y, x in zip(YEARS, ch)}, True, TEST)
            m, ser[nm, g] = metrics(res)
            rows.append(dict(policy=nm, grid=g, chosen=str(pd.Series([(x[0]["qR"], x[0]["qP"], x[0]["m"]) for x in ch if x]).value_counts().to_dict()), **m))
    E.candidates = old
    save("grid", rows)
    save("grid_diff", [dict(zip(("comparison", "diff", "lo", "hi", "se"), (f"rule - B3, {g}",) + boot_es(ser["rule", g].values, ser["B3", g].values, 20))) for g in ("original", "wide")] + [dict(zip(("comparison", "diff", "lo", "hi", "se"), ("rule original - B3 wide",) + boot_es(ser["rule", "original"].values, ser["B3", "wide"].values, 20)))])


def auto_block(x):
    """Politis and White (2004) with the 2009 correction; length for the moving/circular block bootstrap."""
    x = np.asarray(x) - np.mean(x)
    n = len(x)
    K = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    mm = int(np.ceil(np.sqrt(n))) + K
    ac = np.array([(x[k:] * x[:n - k]).sum() / n for k in range(mm + 1)])
    rho, c = np.abs(ac[1:] / ac[0]), 2 * np.sqrt(np.log10(n) / n)
    m = next((k for k in range(mm - K) if (rho[k:k + K] < c).all()), None)
    m = m if m is not None else max(np.where(rho > c)[0]) + 1
    M = min(2 * max(m, 1), mm)
    k = np.arange(-M, M + 1)
    lam = np.where(np.abs(k / M) <= .5, 1, 2 * (1 - np.abs(k / M)))
    R = ac[np.abs(k)]
    G, g0 = (lam * np.abs(k) * R).sum(), (lam * R).sum()
    return min(max(1, (2 * G ** 2 / (4 / 3 * g0 ** 2)) ** (1 / 3) * n ** (1 / 3)), np.ceil(min(3 * np.sqrt(n), n / 3)))


def blocks_():
    pairs = [("cap_b3", "B3"), ("rule", "B3"), ("logit_F", "B3"), ("logit_other14", "B3"), ("abs_15", "B3"), ("rule", "B5"), ("rule", "cap_rule"), ("abs_15", "abs_F"), ("B3", "B0"), ("B3", "B5")]
    rows = []
    def infl(x):
        l = -x; q = np.quantile(l, .95); return np.maximum(l - q, 0) / .05
    for a, b in pairs:
        A, Bb = DAILY[a].values, DAILY[b].values
        L0 = auto_block(infl(A) - infl(Bb))
        for L in (20, 40, 60, 120, int(np.ceil(L0))):
            o, lo, hi, se = boot_es(A, Bb, L)
            rows.append(dict(a=a, b=b, block=L, auto=L == int(np.ceil(L0)), diff=o, lo=lo, hi=hi, se=se))
    save("block_length", rows)
    out = []
    X = DAILY.values
    names = list(DAILY)
    for L in (20, 60):
        rng = np.random.default_rng(7)
        bs = np.array([[V.es95(s) for s in X[blocks(rng, len(X), L)].T] for _ in range(2000)])
        o = np.array([V.es95(s) for s in X.T])
        ph = pairs[:8]
        d = np.array([o[names.index(a)] - o[names.index(b)] for a, b in ph])
        D = np.column_stack([bs[:, names.index(a)] - bs[:, names.index(b)] for a, b in ph])
        se = D.std(0); t = np.abs(d / se); T = np.abs((D - d) / se)
        order, adj, run_ = np.argsort(-t), np.empty(len(ph)), 0
        for r, j in enumerate(order):
            run_ = max(run_, (1 + (T[:, order[r:]].max(1) >= t[j]).sum()) / 2001)
            adj[j] = run_
        for j, (a, b) in enumerate(ph):
            out.append(dict(block=L, a=a, b=b, diff_pp=100 * d[j], t=d[j] / se[j], p_raw=(1 + (T[:, j] >= t[j]).sum()) / 2001, p_romano_wolf=adj[j]))
    save("romano_wolf", out)
    rr = []
    for L in (20, 60):
        rng = np.random.default_rng(8); D = []
        g = lambda S: np.array([es_sd(s) for s in S.T])
        for _ in range(2000):
            D.append(g(X[blocks(rng, len(X), L)]))
        D, o = np.array(D), g(X)
        for a in ("cap_b3", "rule", "B3"):
            i, j = names.index(a), names.index("B0"); d = D[:, i] - D[:, j]
            rr.append(dict(block=L, a=a, b="B0", metric="es95_over_sd", diff=o[i] - o[j], lo=np.quantile(d, .025), hi=np.quantile(d, .975)))
    save("block_ratio", rr)


def memory():
    rows = []
    def go(S, mem, label):
        ch = {}
        for Y in YEARS:
            x = E.select(P, S, Y, mem, b0_val[Y], [], "x"); ch[Y] = x[0] if x else None
        rows.append(dict(policy=label, thresholds="own", **metrics(E.run_policy(P, S, ch, mem, TEST)[0])[0]))
        rows.append(dict(policy=label, thresholds="B3's", **metrics(E.run_policy(P, S, b3_params, mem, TEST)[0])[0]))
    go(prob, True, "recovery memory (B3)"); go(prob, False, "no memory (B2)")
    for h in (2, 5, 10, 20):
        go({i: prob[i].ewm(halflife=h).mean() for i in INST}, False, f"smoothed probability, half-life {h}")
    save("memory", rows)


def cocoa():
    rule = fit_policy(signal("abs_fc"))[0]
    rows, R = [], {"B0": b0["COCOA"], "B3": b3["COCOA"], "rule": rule["COCOA"]}
    f = lambda s: {k: 100 * V.es95(r.net.loc[s].dropna()) for k, r in R.items()}
    for lab, s in [("all", slice("2008", "2024"))] + [(str(y), slice(str(y), str(y))) for y in range(2008, 2025)] + [("2008-2015", slice("2008", "2015")), ("2016-2022", slice("2016", "2022")), ("2008-2022", slice("2008", "2022")), ("2023-2024", slice("2023", "2024"))]:
        a = {f"mult_{k}": r.a.loc[s].mean() for k, r in R.items()}
        rows.append(dict(period=lab, **f(s), **a, absF=P["COCOA"].abs_fc.loc[s].mean(), net_B0=100 * R["B0"].net.loc[s].sum(), net_B3=100 * R["B3"].net.loc[s].sum(), net_rule=100 * R["rule"].net.loc[s].sum()))
    save("cocoa", rows)
    d = pd.DataFrame({k: 100 * r.net for k, r in R.items()}).assign(a_B3=R["B3"].a, a_rule=R["rule"].a, F=P["COCOA"].abs_fc)
    w = d.nsmallest(204, "rule")
    print(w.head(25).round(2)); print("worst 5% days of the rule by year", w.index.year.value_counts().sort_index().to_dict(), "multipliers on them", w[["a_B3", "a_rule", "F"]].mean().to_dict())
    print("corr |F| with |std ret|"); 
    for i in INST:
        z = (P[i].dP / P[i].sigma_price.shift(1)); print(i, round(P[i].abs_fc.shift(2).corr(z.abs()), 3), "median |F|", round(P[i].abs_fc.loc["2008":].median(), 2), "ES95 rule", round(100 * V.es95(rule[i].net.dropna()), 3), "share of |F|>15", round((P[i].abs_fc.loc["2008":] > 15).mean(), 3), "rule mult", round(rule[i].a.mean(), 3), "B3 mult", round(b3[i].a.mean(), 3))


def placebo(k):
    rule = lambda: fit_policy(signal("abs_fc"))[0]
    jobs = {1: lambda: ("B3, within year", b3, 3, True), 2: lambda: ("position-size rule", rule(), 1, False), 3: lambda: ("position-size rule, within year", rule(), 3, True),
            4: lambda: ("residual score", fit_policy(R1.residual_score())[0], 3, False),
            5: lambda: ("size-neutral label", fit_policy(by_inst(E.fit_predict(size_neutral_label(), core.FEATS, "logit", "neutral")))[0], 3, False),
            6: lambda: ("volatility signal with memory", fit_policy(signal("vol_ratio_20_120"))[0], 1, False)}
    if k < 7:
        n, res, seed, wy = jobs[k]()
        save(f"placebo2000_{k}", [R1.wrong_dates(n, res, 2000, seed, wy)])
        return
    rng, a, groups = np.random.default_rng(20261228), mult(b3), {}
    for i in INST:
        f, y = P[i].abs_fc.loc[idx[i]], idx[i].year.values
        q = pd.Series(f.values).groupby(y).transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)).values
        groups[i] = [np.where((y == u) & (q == b))[0] for u in np.unique(y) for b in range(5)]
    def both(paths):
        res = run_path(paths); n = E.es95(E.portfolio(res))
        for x in res.values(): x["net"] = x.gross / core.K
        return E.es95(E.portfolio(res)), n
    real, D = both(a), []
    for _ in range(2000):
        q = {i: a[i].copy() for i in INST}
        for i in INST:
            for g in groups[i]: q[i][g] = q[i][rng.permutation(g)]
        D.append(both(q))
    D = np.array(D)
    save("placebo2000_7", [dict(test=f"B3 within size groups, {n}", draws=2000, es95=real[j], placebo_mean=D[:, j].mean(), lo=np.quantile(D[:, j], .025), hi=np.quantile(D[:, j], .975), p=R1.p_low(D[:, j], real[j])) for j, n in enumerate(("before costs", "after costs"))])


PARTS = {"mixture": mixture, "models": models, "neutral_by_size": neutral_by_size, "grid": grid, "blocks": blocks_, "memory": memory, "cocoa": cocoa}
PARTS.update({f"placebo{k}": lambda k=k: placebo(k) for k in range(1, 8)})

if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        models(part[6:]) if part.startswith("model:") else PARTS[part]()
