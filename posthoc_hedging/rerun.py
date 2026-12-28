"""Re-run of the Task B hedging networks (plan fixed before running).

  python rerun.py stored                         HE of the ratios shipped in v1.1
  python rerun.py check                          own training loop == original fit() on one fold
  python rerun.py train --groups A_MLP,A_Hybrid --markets conf --seeds 0 [--procs 6]
  python rerun.py step0                          HE of retrained seed 0 against the targets
  python rerun.py eval --markets conf            all tables -> results/

Original modules are imported unchanged from pkg/. Outputs go only to out_new/ and results/.

Choices the plan left open (fixed here, before any result):
  * Seeds: SEED + crc32(ins+"B"+name+year) % 100000 + 1000003*k. All Hybrid variants use the Hybrid_DFL name and all
    MLP variants the MLP_DFL name, so variants share initialisation and are paired by seed.
  * Cost loss: mean((-r_S + h r_F - c_t |h_t - h_(t-1)|)^2) * 1e4, i.e. the squared NET cash flow, with c_t the one-way
    cost side_cost(ins, F_t) of the evaluation. t-1 is the previous sample in time order (training samples are every
    2nd day, validation samples daily). Batches are contiguous blocks of 128 samples; the block order is drawn at
    random each epoch; the first sample of a block carries no cost.
  * Dropout in the grid is the dropout of the fusion head (the only dropout in the MLP).
  * MLP choice: per market and fold, the setting with the lowest best-epoch validation loss averaged over seeds.
"""
import argparse, ctypes, json, os, sys, time, zlib
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pkg" / "agri-futures-imaging-hedging" / "src"))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
import v2_hedge as VH
from config import SEED
from v2_data import SPEC, CONF, DEV, build, folds, images, std_feats, FEATS, side_cost
from v2_models import Net, fit as fit_original, predict

torch.set_num_threads(1)
OUT, RES = HERE / "out_new", HERE / "results"
WD, DO = (1e-4, 1e-3, 1e-2), (0.0, 0.2, 0.5)
GRID = [(w, d) for w in WD for d in DO]
ORIG = (1e-4, 0.2)
GROUPS = ["A_MLP", "A_Hybrid", "B_MLPgrid", "B_MLPgridCost", "B_Hybrid", "B_HybridCost", "B_Zero", "B_Noise", "B_Shuf"]
TARGET = {"MLP_DFL": 0.9411, "Hybrid_DFL": 0.9483, "StaticMV": 0.9497}


def low_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)     # BELOW_NORMAL


def key(cfg):
    return f"wd{cfg[0]:g}_do{cfg[1]:g}"


# ---------------------------------------------------------------- data (same steps as v2_hedge.run)
@lru_cache(maxsize=1)
def market(ins):
    D = build(ins)
    return D, VH.weekly_grid(D, ins), {f[0]: f[1:] for f in folds(D, ins)}


@lru_cache(maxsize=1)
def fold_data(ins, yr):
    D, w, F = market(ins)
    tr, va, pool, te = F[yr]
    wk = w[w.year == yr]
    p = wk.pos.values
    ex = lambda idx: idx[np.isfinite(D["rSw"][idx]) & np.isfinite(D["rFw"][idx]) & D["span_ok"][idx]]
    tr_e, va_e = ex(tr)[::2], ex(va)
    Z = std_feats(D, pool)
    I = images(D, np.r_[tr_e, va_e, p], pool)
    a, b = len(tr_e), len(tr_e) + len(va_e)
    f32 = lambda x: x.astype(np.float32)
    c = side_cost(ins, D["F"])
    return dict(p=p, Z=(Z[tr_e], Z[va_e], Z[p]), I=(I[:a], I[a:b], I[b:]),
                y=[(f32(D["rSw"][i]), f32(D["rFw"][i]), f32(c[i])) for i in (tr_e, va_e)])


def fold_years(ins):
    _, w, F = market(ins)
    return [y for y in F if (w.year == y).any()]


# ---------------------------------------------------------------- training
def loss_plain(h, s, f, c):
    return ((-s + h * f) ** 2).mean() * 1e4


def loss_cost(h, s, f, c):
    dh = torch.cat([torch.zeros(1), (h[1:] - h[:-1]).abs()])
    return ((-s + h * f - c * dh) ** 2).mean() * 1e4


def fwd(net, img, x, bs=1024):
    return torch.cat([net(img[i:i + bs], x[i:i + bs]) for i in range(0, len(x), bs)])


def train(kind, fd, imgs, seed, max_ep, patience, cfg=ORIG, cost=False, bs=128):
    """Original fit() plus weight decay, dropout, cost loss and logging. Defaults reproduce it exactly (see check)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    net = Net(kind, len(FEATS), "hedge")
    net.head[2].p = cfg[1]
    loss = loss_cost if cost else loss_plain
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    T = [torch.tensor(a) for a in (imgs[0], fd["Z"][0], *fd["y"][0])]
    V = [torch.tensor(a) for a in (imgs[1], fd["Z"][1], *fd["y"][1])]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=cfg[0])
    best, state, bad, best_ep, log = np.inf, None, 0, -1, []
    n = len(T[1])
    for ep in range(max_ep):
        net.train()
        if cost:
            st = torch.arange(0, n, bs)
            batches = [torch.arange(s, min(s + bs, n)) for s in st[torch.randperm(len(st), generator=g)].tolist()]
        else:
            perm = torch.randperm(n, generator=g)
            batches = [perm[i:i + bs] for i in range(0, n, bs)]
        tl = 0.0
        for b in batches:
            opt.zero_grad()
            l = loss(net(T[0][b], T[1][b]), *[t[b] for t in T[2:]])
            l.backward()
            opt.step()
            tl += float(l) * len(b)
        net.eval()
        with torch.no_grad():
            vl = float(loss(fwd(net, V[0], V[1]), *V[2:]))
        log.append([tl / n, vl])
        if vl < best - 1e-6:
            best, bad, best_ep = vl, 0, ep + 1
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net, dict(val=best, best_epoch=best_ep, epochs=len(log), loss=log, sec=time.perf_counter() - t0)


def dummy(fd):
    return [np.zeros((len(z), 1), np.float32) for z in fd["Z"]]


def ratios(net, img, x):
    return [float(v) for v in np.clip(predict(net, img, x), VH.HMIN, VH.HMAX)]


def run_task(task):
    ins, yr, k, grp = task
    f = OUT / grp / f"{ins}_{yr}_k{k}.json"
    if f.exists():
        return task, 0.0
    t0 = time.perf_counter()
    fd = fold_data(ins, yr)
    name = "MLP_DFL" if "MLP" in grp else "Hybrid_DFL"
    seed = SEED + zlib.crc32(f"{ins}B{name}{yr}".encode()) % 100000 + 1000003 * k
    rng = np.random.default_rng([zlib.crc32(f"{grp}{ins}{yr}".encode()), k])
    budget = (15, 3) if grp[0] == "A" else (50, 5)
    runs = {}
    if "MLP" in grp:
        im = dummy(fd)
        for cfg in ([ORIG] if grp == "A_MLP" else GRID):
            net, r = train("feat", fd, im, seed, *budget, cfg=cfg, cost="Cost" in grp)
            r["h"] = ratios(net, im[2], fd["Z"][2])
            runs[key(cfg)] = r
    else:
        im = fd["I"]
        if grp == "B_Zero":
            im = [np.zeros_like(a) for a in im]
        elif grp == "B_Noise":
            mu, sd = im[0].mean((0, 2, 3), keepdims=True), im[0].std((0, 2, 3), keepdims=True)
            im = [(mu + sd * rng.standard_normal(a.shape)).astype(np.float32) for a in im]
        elif grp == "B_Shuf":
            im = [a[rng.permutation(len(a))] for a in im]
        net, r = train("hyb", fd, im, seed, *budget, cost="Cost" in grp)
        r["h"] = ratios(net, im[2], fd["Z"][2])
        if grp == "B_Shuf":
            past = fd["I"][0][rng.integers(0, len(fd["I"][0]), len(fd["p"]))]
            r["h_past"] = ratios(net, past, fd["Z"][2])
        runs[key(ORIG)] = r
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(ins=ins, fold=int(yr), k=k, group=grp, seed=seed, pos=fd["p"].tolist(), runs=runs)))
    os.replace(tmp, f)
    return task, time.perf_counter() - t0


def cmd_train(a):
    from multiprocessing import Pool
    low_priority()
    tasks = [(i, y, k, g) for i in a.markets for y in fold_years(i) for k in a.seeds for g in a.groups]
    todo = [t for t in tasks if not (OUT / t[3] / f"{t[0]}_{t[1]}_k{t[2]}.json").exists()]
    print(f"{len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0, spent = time.time(), {}
    with Pool(min(a.procs, 6), initializer=low_priority) as P:
        for n, (t, s) in enumerate(P.imap_unordered(run_task, todo), 1):
            spent.setdefault(t[3], []).append(s)
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} {el:.0f}s eta {el / n * (len(todo) - n) / 60:.0f}min last {t}", flush=True)
    print({g: round(float(np.mean(s)), 2) for g, s in spent.items()}, "mean s/task", flush=True)


# ---------------------------------------------------------------- evaluation
def weeks(ins):
    w = pd.read_csv(VH.HD / f"weekly_{ins}.csv", parse_dates=["date"])
    return w[w.valid].reset_index(drop=True)


def net_cf(ins, w, h):
    return VH.pnl(ins, w, h, 1.0).net.values


def he(x, u):
    return 1 - x.var() / u.var()


def load(grp, ins, k):
    return [json.loads((OUT / grp / f"{ins}_{y}_k{k}.json").read_text()) for y in fold_years(ins)]


def on_weeks(w, parts):
    m = {}
    for pos, h in parts:
        m.update(zip(pos, h))
    return np.array([m[p] for p in w.pos])


def cmd_stored(a):
    rows = []
    for ins in SPEC:
        w = weeks(ins)
        rows += [dict(ins=ins, group=SPEC[ins][3], s=s, HE=he(net_cf(ins, w, w[f"h_{s}"].values), -w.rS.values))
                 for s in VH.STRATS]
    t = pd.DataFrame(rows)
    m = pd.read_csv(VH.HD / "metrics.csv")
    m = m[(m.cost_mult == 1) & (m.subset == "all")].set_index(["instrument", "strategy"]).HE_net
    print("max |HE - shipped metrics.csv| =", max(abs(r.HE - m[(r.ins, r.s)]) for r in t.itertuples()))
    print(t.pivot(index="s", columns="ins", values="HE").loc[VH.STRATS].round(4).to_string())
    print(t[t.group == "conf"].groupby("s").HE.mean().loc[VH.STRATS].round(5).to_string())
    print("targets", TARGET)


def cmd_check(a):
    ins, yr = "COCOA", 2012
    fd = fold_data(ins, yr)
    for kind, name, im in (("feat", "MLP_DFL", dummy(fd)), ("hyb", "Hybrid_DFL", fd["I"])):
        seed = SEED + zlib.crc32(f"{ins}B{name}{yr}".encode()) % 100000
        torch.manual_seed(seed)
        lo = lambda h, s, f: ((-s + h * f) ** 2).mean() * 1e4
        n0, ep = fit_original(Net(kind, len(FEATS), "hedge"), lo, (im[0], fd["Z"][0], *fd["y"][0][:2]),
                              (im[1], fd["Z"][1], *fd["y"][1][:2]), seed)
        n1, r = train(kind, fd, im, seed, 15, 3)
        d = np.abs(predict(n0, im[2], fd["Z"][2]) - predict(n1, im[2], fd["Z"][2])).max()
        _, r5 = train(kind, fd, im, seed, 50, 5)
        _, rc = train(kind, fd, im, seed, 50, 5, cost=True)
        print(f"{name}: max|h_orig-h_mine|={d:.2e} epochs {ep}/{r['epochs']} n_train={len(fd['Z'][0])} | seconds: "
              f"15ep budget {r['sec']:.2f} ({r['epochs']} ep), 50ep budget {r5['sec']:.2f} ({r5['epochs']} ep), "
              f"cost {rc['sec']:.2f} ({rc['epochs']} ep)", flush=True)


def cmd_step0(a):
    rows = []
    for ins in CONF:
        w = weeks(ins)
        for s, g in (("MLP_DFL", "A_MLP"), ("Hybrid_DFL", "A_Hybrid")):
            h = on_weeks(w, [(d["pos"], d["runs"][key(ORIG)]["h"]) for d in load(g, ins, 0)])
            o = w[f"h_{s}"].values
            rows.append(dict(ins=ins, s=s, HE_new=he(net_cf(ins, w, h), -w.rS.values),
                             HE_stored=he(net_cf(ins, w, o), -w.rS.values), mean_abs_dh=np.abs(h - o).mean(),
                             max_abs_dh=np.abs(h - o).max()))
    t = pd.DataFrame(rows)
    print(t.round(5).to_string(index=False))
    for s, v in t.groupby("s").HE_new.mean().items():
        print(f"{s}: four-market HE {v:.5f} target {TARGET[s]} diff {v - TARGET[s]:+.5f} "
              f"{'OK' if abs(v - TARGET[s]) <= 0.0005 else 'OUTSIDE 0.0005'}")


def boot_index(n, nmax, B=2000, block=8):
    """Same draws as the original bootstrap: common block-start fractions across markets, seed SEED+11."""
    U = np.random.default_rng(SEED + 11).random((B, int(np.ceil(nmax / block))))
    return ((U * n).astype(int)[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n] % n


PAIRS = [("B_Hybrid", "B_MLP"), ("B_Hybrid", "B_MLPsel"), ("B_HybridCost", "B_MLPselCost"), ("B_MLPsel", "StaticMV"),
         ("B_MLPselCost", "StaticMV"), ("B_Hybrid", "StaticMV"), ("B_Zero", "B_MLP"), ("B_Noise", "B_MLP"),
         ("B_Shuf", "B_MLP"), ("B_Past", "B_MLP"), ("B_Hybrid", "B_Zero"), ("B_Hybrid", "B_Noise"),
         ("B_Hybrid", "B_Shuf"), ("B_Hybrid", "B_Past"), ("A_Hybrid", "A_MLP"), ("A_Hybrid", "StaticMV")]


def cmd_eval(a):
    K = a.seeds
    R, W, sel, runs = {}, {}, [], []
    for ins in a.markets:
        w = W[ins] = weeks(ins)
        J = {(g, k): load(g, ins, k) for g in GROUPS for k in K}
        for (g, k), ds in J.items():
            for d in ds:
                for c, r in d["runs"].items():
                    runs.append(dict(ins=ins, fold=d["fold"], k=k, group=g, setting=c, val=r["val"],
                                     best_epoch=r["best_epoch"], epochs=r["epochs"], sec=r["sec"]))
        for g in ("A_MLP", "A_Hybrid", "B_Hybrid", "B_HybridCost", "B_Zero", "B_Noise", "B_Shuf"):
            for k in K:
                R[(ins, g, k)] = on_weeks(w, [(d["pos"], d["runs"][key(ORIG)]["h"]) for d in J[(g, k)]])
        for k in K:
            R[(ins, "B_Past", k)] = on_weeks(w, [(d["pos"], d["runs"][key(ORIG)]["h_past"]) for d in J[("B_Shuf", k)]])
            R[(ins, "B_MLP", k)] = on_weeks(w, [(d["pos"], d["runs"][key(ORIG)]["h"]) for d in J[("B_MLPgrid", k)]])
            R[(ins, "StaticMV", k)] = w.h_StaticMV.values
        for g, m in (("B_MLPgrid", "B_MLPsel"), ("B_MLPgridCost", "B_MLPselCost")):
            pick = []
            for i, y in enumerate(fold_years(ins)):
                v = {c: np.mean([J[(g, k)][i]["runs"][key(c)]["val"] for k in K]) for c in GRID}
                b = min(v, key=v.get)
                pick.append(key(b))
                sel.append(dict(ins=ins, fold=y, model=m, wd=b[0], dropout=b[1], val=v[b], val_orig=v[ORIG]))
            for k in K:
                R[(ins, m, k)] = on_weeks(w, [(d["pos"], d["runs"][c]["h"]) for d, c in zip(J[(g, k)], pick)])
    models = sorted({m for _, m, _ in R})
    for ins in a.markets:
        for m in models:
            R[(ins, m, "ens")] = np.mean([R[(ins, m, k)] for k in K], 0)
    nmax = max(len(w) for w in W.values())
    ix = {i: boot_index(len(w), nmax) for i, w in W.items()}
    hrows, HE, BS = [], {}, {}
    for (ins, m, k), h in R.items():
        w, u = W[ins], -W[ins].rS.values
        x = net_cf(ins, w, h)
        HE[(ins, m, k)] = he(x, u)
        BS[(ins, m, k)] = 1 - x[ix[ins]].var(1) / u[ix[ins]].var(1)
        e = w.expo.values
        hrows.append(dict(ins=ins, model=m, k=k, HE=HE[(ins, m, k)], mean_h=h[e].mean(),
                          sd_within_year=pd.Series(h[e]).groupby(w.year.values[e]).std().mean()))
    H = pd.DataFrame(hrows)
    scopes = [(s, [i for i in l if i in W]) for s, l in (("conf4", CONF), ("dev3", DEV))] + [(i, [i]) for i in W]
    brow = []
    for s, l in scopes:
        if not l or (s == "conf4" and len(l) < 4) or (s == "dev3" and len(l) < 3):
            continue
        for x, y in PAIRS:
            for k in list(K) + ["ens"]:
                d = np.mean([BS[(i, x, k)] - BS[(i, y, k)] for i in l], 0)
                brow.append(dict(scope=s, a=x, b=y, k=k, dHE=np.mean([HE[(i, x, k)] - HE[(i, y, k)] for i in l]),
                                 lo=np.quantile(d, .025), hi=np.quantile(d, .975), p_le0=(d <= 0).mean()))
        if len(l) > 1:
            t = H[H.ins.isin(l)].groupby(["model", "k"], as_index=False)[["HE", "mean_h", "sd_within_year"]].mean()
            H = pd.concat([H, t.assign(ins=s)])
    Bt = pd.DataFrame(brow)
    seedrows = H[H.k != "ens"].groupby(["ins", "model"])
    S = seedrows.HE.agg(HE_seed_mean="mean", HE_seed_sd="std", HE_seed_min="min", HE_seed_max="max")
    S["sd_within_year_seed_mean"] = seedrows.sd_within_year.mean()
    S = S.join(H[H.k == "ens"].set_index(["ins", "model"])[["HE", "mean_h", "sd_within_year"]].add_suffix("_ens"))
    RES.mkdir(exist_ok=True)
    for n, t in (("he_by_seed", H), ("bootstrap", Bt), ("summary", S.reset_index()), ("mlp_selection", pd.DataFrame(sel)),
                 ("runs", pd.DataFrame(runs))):
        t.to_csv(RES / f"{n}_{a.tag}.csv", index=False, float_format="%.6g")
    print(S.round(5).to_string())
    print(Bt[(Bt.k == "ens") & Bt.scope.isin(["conf4", "dev3"])].round(5).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stored", "check", "train", "step0", "eval"])
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--markets", default="conf")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tag", default="conf")
    a = ap.parse_args()
    a.groups = a.groups.split(",")
    a.markets = {"conf": CONF, "dev": DEV, "all": CONF + DEV}.get(a.markets) or a.markets.split(",")
    lo, _, hi = a.seeds.partition("-")
    a.seeds = list(range(int(lo), int(hi or lo) + 1))
    globals()[f"cmd_{a.cmd}"](a)
