"""Post hoc analyses: what does the B3 alert time? See plan.md for what was planned and when.

    python posthoc/run.py            # everything, about 10 minutes on one core
    python posthoc/run.py placebo    # one part: delay, placebo, strata, rules, review
Parts are independent of each other and write to posthoc/outputs/.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import (B0, INST, OTHER, OUT, P, TEST, YEARS, E, V, absolute_label, b0, b0_val, b3, b3_params, b3_val_vol, blocks,  # noqa: E402
                 by_inst, core, fit_cap, fit_policy, idx, metrics, mult, n_min, pred, prob, run_path, signal,
                 size_neutral_label)

ES0 = V.es95(B0)


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    print(f"\n{name}\n{df.round(5).to_string()}")


def p_low(draws, actual):
    return (1 + (draws <= actual + 1e-15).sum()) / (len(draws) + 1)


# ---------------------------------------------------------------- A. delay
def delay():
    days, rows, series = [0, 1, 2, 3, 4, 5, 10, 20, 60, 250], [], {}
    for d in days:
        lagged = {i: prob[i].reindex(P[i].index).shift(d) for i in INST}
        m, series[d] = metrics(E.run_policy(P, lagged, b3_params, True, TEST)[0])
        rows.append(dict(thresholds="real-time", delay=d, **m))
        if d <= 20:
            rows.append(dict(thresholds="reselected", delay=d, **metrics(fit_policy(lagged)[0])[0]))
    save("delay_policy", rows)
    X, rng, n = np.column_stack([series[d].values for d in days]), np.random.default_rng(20261227), len(B0)
    f = lambda S: np.array([[V.es95(s), s.mean() * 256] for s in S.T])
    obs, bs = f(X), []
    for _ in range(2000):
        s = f(X[blocks(rng, n)])
        bs.append(s - s[0])
    bs = np.array(bs)
    save("delay_bootstrap", [dict(delay=d, metric=nm, diff_pp=100 * (obs[k, j] - obs[0, j]),
                                  lo=100 * np.quantile(bs[:, k, j], .025), hi=100 * np.quantile(bs[:, k, j], .975))
                             for j, nm in enumerate(["es95", "ann"]) for k, d in enumerate(days) if k])


# ---------------------------------------------------------------- B, C. wrong dates
def rotate(paths, k):
    return {i: np.roll(paths[i], k) for i in INST}


def summary(name, res, draws):
    es = metrics(res)[0]["es95"]
    return dict(test=name, draws=len(draws), es95=es, placebo_mean=draws.mean(), lo=np.quantile(draws, .025),
                hi=np.quantile(draws, .975), p=p_low(draws, es), timing_share=(draws.mean() - es) / (ES0 - es))


def wrong_dates(name, res, draws, seed, within_year=False):
    rng, a, out = np.random.default_rng(seed), mult(res), []
    spans = {i: [np.where(idx[i].year == y)[0] for y in YEARS] for i in INST}
    for _ in range(draws):
        if within_year:
            u, q = rng.random(len(YEARS)), {}
            for i in INST:
                q[i] = a[i].copy()
                for k, w in enumerate(spans[i]):
                    q[i][w] = np.roll(q[i][w], 20 + int(u[k] * (len(w) - 40)))
        else:
            q = rotate(a, rng.integers(250, n_min - 249))
        out.append(E.es95(E.portfolio(run_path(q))))
    return summary(name, res, np.array(out))


def placebo():
    rng, a = np.random.default_rng(20261227), mult(b3)
    score = {i: prob[i].reindex(idx[i]).values for i in INST}
    real = metrics(b3)[0]
    path = pd.DataFrame([metrics(run_path(rotate(a, k)))[0] for k in rng.integers(250, n_min - 249, 2000)])
    path[["es95"]].to_csv(f"{OUT}/placebo_draws.csv", index=False)
    pr = pd.DataFrame([metrics(E.run_policy(P, {i: pd.Series(np.roll(score[i], k), index=idx[i]) for i in INST},
                                            b3_params, True, TEST)[0])[0] for k in rng.integers(250, n_min - 249, 500)])
    rows = []
    for name, D in (("exposure path", path), ("probabilities", pr)):
        for k, sign in (("es95", -1), ("vol", -1), ("mdd", -1), ("ann", 1), ("sharpe", 1), ("d_vm", 1)):
            rows.append(dict(rotated=name, metric=k, real=real[k], placebo_mean=D[k].mean(), lo=D[k].quantile(.025),
                             hi=D[k].quantile(.975), p=(1 + (sign * D[k] >= sign * real[k] - 1e-15).sum()) / (len(D) + 1)))
    save("placebo_b3", rows)
    rule, vol = fit_policy(signal("abs_fc"))[0], fit_policy(signal("vol_ratio_20_120"))[0]
    save("placebo_rules", [wrong_dates("position-size rule", rule, 500, 1),
                           wrong_dates("volatility signal with memory", vol, 500, 1),
                           wrong_dates("B3, within year", b3, 300, 3, True),
                           wrong_dates("position-size rule, within year", rule, 300, 3, True)])


# ---------------------------------------------------------------- E. shuffle within commodity, year and |F| quintile
def strata():
    rng, a, groups = np.random.default_rng(20261228), mult(b3), {}
    for i in INST:
        f, y = P[i].abs_fc.loc[idx[i]], idx[i].year.values
        q = pd.Series(f.values).groupby(y).transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)).values
        groups[i] = [np.where((y == u) & (q == b))[0] for u in np.unique(y) for b in range(5)]

    def gross(paths):
        res = run_path(paths)
        for x in res.values():
            x["net"] = x.gross / core.K
        return E.es95(E.portfolio(res))

    real, draws = gross(a), []
    for _ in range(500):
        q = {i: a[i].copy() for i in INST}
        for i in INST:
            for g in groups[i]:
                q[i][g] = q[i][rng.permutation(g)]
        draws.append(gross(q))
    draws = np.array(draws)
    save("placebo_strata", [dict(es95_gross=real, placebo_mean=draws.mean(), lo=np.quantile(draws, .025),
                                 hi=np.quantile(draws, .975), p=p_low(draws, real),
                                 timing_share=(draws.mean() - real) / (ES0 - real))])


# ---------------------------------------------------------------- D, F, G, K, L. rules, feature sets and labels
def skill(df):
    z = df[(df.date >= "2008") & df.y.notna()]
    loss = (z.p - z.y) ** 2 - (z.train_rate - z.y) ** 2
    return z, dict(n=len(z), event_rate=z.y.mean(), brier_skill=-loss.mean() / ((z.train_rate - z.y) ** 2).mean(),
                   ap=average_precision_score(z.y, z.p), auc=roc_auc_score(z.y, z.p))


def brier_diff(name, z, d):
    s = z.assign(d=d).groupby("date").d.mean().values
    rng = np.random.default_rng(1)
    q = []
    for _ in range(2000):
        starts = rng.integers(0, len(s) - 19, len(s) // 20 + 1)
        q.append(s[(starts[:, None] + np.arange(20)).ravel()[:len(s)]].mean())
    return dict(comparison=name, diff=s.mean(), lo=np.quantile(q, .025), hi=np.quantile(q, .975))


def residual_score():
    """Log-odds of B3's probability with a cubic in |F| removed, fitted each January on past predictions only."""
    d = pred.copy()
    d["f"], d["lo"], d["yr"], d["p"] = np.nan, np.log(d.p / (1 - d.p)), d.date.dt.year, np.nan
    for i in INST:
        m = d.instrument == i
        d.loc[m, "f"] = P[i].abs_fc.reindex(d.loc[m, "date"]).values
    for Y in range(2005, 2025):
        past = d[d.yr < Y] if Y > 2005 else d[d.yr == 2005]  # 2005 is used for validation only
        past = past.dropna(subset=["f", "lo"])
        c, m = np.polyfit(past.f, past.lo, 3), d.yr == Y
        d.loc[m, "p"] = d.loc[m, "lo"] - np.polyval(c, d.loc[m, "f"])
    return by_inst(d)


def rules():
    res, rows, info = {"B0": b0, "B3": b3}, [], {}
    z15, info["B3"] = skill(pred)
    res["rule"], _ = fit_policy(signal("abs_fc"))
    res["cap_b3"], caps1 = fit_cap(b3_val_vol, 18)
    rule_vol = {Y: E.select(P, signal("abs_fc"), Y, True, b0_val[Y], [], "x")[1]["vol"] for Y in YEARS}
    res["cap_rule"], caps2 = fit_cap(rule_vol, 14)
    A, N = absolute_label(), size_neutral_label()
    models = {"logit_F": (P, ["abs_fc"]), "logit_other14": (P, OTHER), "abs_15": (A, core.FEATS), "abs_F": (A, ["abs_fc"]),
              "abs_other14": (A, OTHER), "size_neutral_15": (N, core.FEATS)}
    brier = []
    for name, (panel, feats) in models.items():
        df = E.fit_predict(panel, feats, "logit", name)
        z, info[name] = skill(df)
        res[name], info[name]["years_without_feasible_thresholds"] = fit_policy(by_inst(df))
        if name == "logit_F":
            k = z.merge(pred[["date", "instrument", "p"]], on=["date", "instrument"], suffixes=("", "15"))
            info[name]["brier_skill_common_rows"] = 1 - ((k.p - k.y) ** 2).mean() / ((k.train_rate - k.y) ** 2).mean()
            brier.append(brier_diff("all 15 - |F| only", k, (k.p15 - k.y) ** 2 - (k.p - k.y) ** 2))
        if name == "size_neutral_15":
            brier.append(brier_diff("size-neutral label: model - event rate", z,
                                    (z.p - z.y) ** 2 - (z.train_rate - z.y) ** 2))
    res["residual"], nf = fit_policy(residual_score())
    info["residual"] = dict(years_without_feasible_thresholds=nf)
    ser = {}
    for name, r in res.items():
        m, ser[name] = metrics(r)
        rows.append(dict(policy=name, **m, **info.get(name, {})))
    save("policies", rows)
    save("brier_differences", brier)
    daily = pd.read_csv(f"{E.ROOT}/outputs/daily/daily_pnl.csv.gz", parse_dates=["date"])
    ser["B5"] = V.port_series(daily[daily.policy == "B5"])
    pd.DataFrame(ser).to_csv(f"{OUT}/daily_returns.csv", float_format="%.10g")
    json.dump(dict(cap_b3=caps1, cap_rule=caps2), open(f"{OUT}/caps.json", "w"), indent=1)
    contrasts(ser)
    robustness(res, ser)


def bootstrap(X, stat, seed, draws=2000):
    rng = np.random.default_rng(seed)
    return stat(X), np.array([stat(X[blocks(rng, len(X))]) for _ in range(draws)])


def contrasts(ser):
    """Paired differences with 20-day moving-block bootstrap intervals. Each group keeps the seed it was first run with."""
    daily = pd.read_csv(f"{E.ROOT}/outputs/daily/daily_pnl.csv.gz", parse_dates=["date"])
    main = {k: V.port_series(daily[daily.policy == k]) for k in ("B1", "B2", "B4")}  # only for the tail ratios
    post_hoc, ser = list(ser), {**ser, **main}
    names = list(ser)
    X = np.column_stack([ser[k].reindex(B0.index).values for k in names])
    j0 = names.index("B0")

    def levels(S):
        sd, ann = S.std(0, ddof=1), S.mean(0) * 256
        return 100 * np.array([[V.es95(s) for s in S.T], ann, ann - ann[j0] * sd / sd[j0]])

    def ratios(S):
        sd = S.std(0, ddof=1)
        return np.array([np.array([V.es95(s) for s in S.T]) / sd, S.mean(0) / sd * 16])

    LEVELS, RATIOS = ["es95_pp", "ann_pp", "ann_minus_equal_vol_B0_pp"], ["es95_over_sd", "sharpe"]
    groups = [
        (levels, LEVELS, 20261228, [("cap_b3", "B3"), ("cap_b3", "B5"), ("rule", "B3"), ("rule", "B5"), ("rule", "cap_b3"),
                                    ("rule", "cap_rule"), ("rule", "B0"), ("cap_b3", "B0"), ("logit_F", "B3"),
                                    ("logit_F", "rule"), ("logit_other14", "B3"), ("abs_15", "B3"), ("abs_15", "rule"),
                                    ("residual", "B3"), ("size_neutral_15", "B3")]),
        (levels, LEVELS, 20261229, [("abs_15", "abs_F"), ("abs_15", "abs_other14"), ("logit_other14", "rule")]),
        (levels, LEVELS, 20261227, [(k, "B0") for k in post_hoc if k not in ("B0", "logit_other14", "abs_F", "abs_other14")]),
        (ratios, RATIOS, 5, [("rule", "B0"), ("rule", "B3"), ("cap_b3", "B0"), ("cap_rule", "B0"), ("rule", "cap_rule"),
                             ("B3", "B2"), ("B3", "B1"), ("B3", "B4"), ("B3", "B5"), ("cap_b3", "B3"),
                             ("logit_F", "B3"), ("logit_other14", "B3"), ("rule", "B5")])]
    rows = []
    for stat, metrics_, seed, pairs in groups:
        obs, bs = bootstrap(X, stat, seed)
        for a, b in pairs:
            i, j = names.index(a), names.index(b)
            for k, m in enumerate(metrics_):
                d = bs[:, k, i] - bs[:, k, j]
                if seed == 20261227 and k < 2:
                    continue  # this group only gives the return gap to B0 at equal realized volatility
                rows.append(dict(a=a, b=b, metric=m, seed=seed, diff=obs[k, i] - obs[k, j], lo=np.quantile(d, .025),
                                 hi=np.quantile(d, .975)))
    save("contrasts", rows)


def robustness(res, ser):
    rows = []
    es = lambda x: 100 * V.es95(x.dropna())
    sharpe = lambda x: x.mean() / x.std() * 16
    port = lambda q, drop: E.portfolio({k: v for k, v in q.items() if k != drop}) * 6 / 5
    for i in INST:
        rows.append(dict(sample=i, **{k: es(res[k][i].net) for k in ("B0", "B3", "rule")},
                         **{f"{k}_sharpe": sharpe(res[k][i].net) for k in ("B0", "B3", "rule")}))
        rows.append(dict(sample=f"without {i}", **{k: es(port(res[k], i)) for k in ("B0", "B3", "rule")}))
    for y in YEARS:
        rows.append(dict(sample=f"without {y}", **{k: es(ser[k][ser[k].index.year != y]) for k in ("B0", "B3", "rule")}))
    for lo, hi in (("2008", "2015"), ("2016", "2024")):
        rows.append(dict(sample=f"{lo}-{hi}", **{k: es(ser[k].loc[lo:hi]) for k in ("B0", "B3", "rule")},
                         **{f"{k}_sharpe": sharpe(ser[k].loc[lo:hi]) for k in ("B0", "B3", "rule")}))
    for qR in (.7, .8):  # fixed threshold settings instead of yearly selection
        for qP in (.9, .95):
            for m in (1, 3):
                row = dict(sample=f"thresholds q{qR:.2f}/q{qP:.2f}, m={m}")
                for k, S in (("B3", prob), ("rule", signal("abs_fc"))):
                    pp = {}
                    for Y in YEARS:
                        v = np.concatenate([S[i][(S[i].index.year >= 2005) & (S[i].index.year < Y)].values for i in INST])
                        pp[Y] = dict(zip(("thL", "thR", "thP"), np.nanquantile(v, [.5, qR, qP]))) | dict(m=m)
                    row[k] = 100 * metrics(E.run_policy(P, S, pp, True, TEST)[0])[0]["es95"]
                rows.append(row)
    df = pd.DataFrame(rows)
    df["rule_minus_B3"] = df.rule - df.B3
    save("robustness", df)
    f = pd.concat([pd.DataFrame(dict(multiplier=mult(b3)[i], abs_forecast=P[i].abs_fc.loc[idx[i]].values)) for i in INST])
    save("forecast_by_state", f.groupby("multiplier").abs_forecast.agg(["mean", "count"]).reset_index())


# ---------------------------------------------------------------- H, I. wrong-date tests once position size is removed
def review():
    neutral = fit_policy(by_inst(E.fit_predict(size_neutral_label(), core.FEATS, "logit", "neutral")))[0]
    save("placebo_size_removed", [wrong_dates("residual score", fit_policy(residual_score())[0], 300, 3),
                                  wrong_dates("size-neutral label", neutral, 300, 3)])


PARTS = dict(delay=delay, placebo=placebo, strata=strata, rules=rules, review=review)
if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
