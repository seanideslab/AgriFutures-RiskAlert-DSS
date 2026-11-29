"""每日決策：風險模型機率 → B3（AI 有記憶）狀態機 → 今日狀態、事件判斷、報告。

模型與門檻版本（事前寫定）：
- 2024–2026 年：沿用論文 2024 年版（訓練樣本 label_available < 2024-01-01；B3 門檻＝論文 selected_params 2024 年列）。
  2024-03-29 之後沒有逐契約歷史，不用合成資料重訓或重選門檻。
- 2027 年起：每年 1/1 依論文規格重訓與重選門檻，但只用 synthetic=0 的樣本（refit_year）。
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import INST, ZH, OUT, ROOT, ysym
import core
from experiment import step, NORMAL, REDUCED, PAUSED, MULT, SNAME

LIVE_FROM = pd.Timestamp("2024-01-01")
FROZEN_YEAR = 2024
SN = {0: "正常", 1: "減半", 2: "暫停"}


def load_panel():
    return {i: pd.read_csv(f"{OUT}/panel/{i}.csv", index_col=0, parse_dates=True,
                           low_memory=False).assign(label_available_date=lambda x: pd.to_datetime(x.label_available_date))
            for i in INST}


def fit(P, cut, genuine_only):
    pan = pd.concat([P[i].assign(date=P[i].index) for i in INST], ignore_index=True)
    pan = pan[pan.valid == 1]
    tr = pan[(pan.label_available_date < cut) & pan.y.notna() & (pan.n0.abs() > 0)]
    if genuine_only:
        tr = tr[tr.label_synthetic == 0]
    tr = tr.dropna(subset=core.FEATS)
    lo, hi = tr[core.FEATS].quantile(0.01), tr[core.FEATS].quantile(0.99)
    s = StandardScaler().fit(tr[core.FEATS].clip(lo, hi, axis=1))
    m = LogisticRegression(C=1.0, max_iter=2000).fit(s.transform(tr[core.FEATS].clip(lo, hi, axis=1)), tr.y)
    return {"m": m, "s": s, "lo": lo, "hi": hi, "n_train": len(tr), "cut": str(cut.date())}


def predict(model, df):
    X = df[core.FEATS]
    ok = X.notna().all(axis=1) & (df.valid == 1)
    p = pd.Series(np.nan, index=df.index)
    if ok.any():
        p[ok] = model["m"].predict_proba(model["s"].transform(X[ok].clip(model["lo"], model["hi"], axis=1)))[:, 1]
    return p


def params_for_year(Y):
    f = f"{OUT}/params_{Y}.json"
    if Y > FROZEN_YEAR and os.path.exists(f):
        return json.load(open(f))
    sp = pd.read_csv(f"{ROOT}/outputs/selected_params.csv")
    r = sp[(sp.policy == "B3") & (sp.test_year == FROZEN_YEAR)].iloc[0]
    return {"thL": float(r.thL), "thR": float(r.thR), "thP": float(r.thP), "m": int(r.m),
            "version": f"paper_B3_{FROZEN_YEAR}"}


def init_state(i):
    d = pd.read_csv(f"{ROOT}/outputs/decisions/decisions_B3.csv", usecols=["instrument", "decision_date", "new_state"],
                    parse_dates=["decision_date"])
    d = d[(d.instrument == i) & (d.decision_date < LIVE_FROM)].sort_values("decision_date")
    inv = {v: k for k, v in SNAME.items()}
    return inv[d.new_state.iloc[-1]] if len(d) else NORMAL


def run(P):
    years = sorted({t.year for t in P[INST[0]].index if t >= LIVE_FROM})
    models = {}
    for Y in years:
        if Y <= 2026:
            models[Y] = models.get(FROZEN_YEAR) or fit(P, pd.Timestamp(f"{FROZEN_YEAR}-01-01"), genuine_only=False)
        else:
            models[Y] = fit(P, pd.Timestamp(f"{Y}-01-01"), genuine_only=True)
    out = {}
    for i in INST:
        o = P[i].loc[LIVE_FROM:].copy()
        o["p"] = np.nan
        for Y in years:
            msk = o.index.year == Y
            o.loc[msk, "p"] = predict(models[Y], o[msk])
        state, cnt, prevY = init_state(i), 0, None     # 承接論文測試期 2023 年底的 B3 狀態（年度更新清除計數）
        st, cn, rs, aa, th = [], [], [], [], []
        for t, r in o.iterrows():
            if prevY is not None and t.year != prevY:
                cnt = 0
            prevY = t.year
            pr = params_for_year(t.year)
            state, cnt, reason = step(state, cnt, r.p, pr["thL"], pr["thR"], pr["thP"], pr["m"], True, r.n0 != 0, r.valued == 1)
            st.append(state); cn.append(cnt); rs.append(reason); aa.append(MULT[state]); th.append(pr["version"])
        o["state"], o["recovery_count"], o["reason"], o["a"], o["param_version"] = st, cn, rs, aa, th
        o["target_b3"] = o.a * o.n0
        out[i] = o
    return out, models


# ------------------------------------------------------------------ 事件與報告
def load_calendar():
    f = f"{ROOT}/live/calendar.csv"
    if not os.path.exists(f):
        return pd.DataFrame(columns=["date", "time_tw", "event", "markets"])
    return pd.read_csv(f, parse_dates=["date"])


def fmt_dir(fc):
    if abs(fc) < 1: return "中性"
    s = "偏多" if fc > 0 else "偏空"
    return ("強" if abs(fc) >= 10 else "") + s


def report(out, asof=None):
    asof = asof or max(o.index.max() for o in out.values())
    cal = load_calendar()
    rows, events = [], []
    for i in INST:
        o = out[i]
        if asof not in o.index:
            events.append(f"{ZH[i]}：{asof.date()} 沒有資料（休市或資料源未更新）")
            continue
        t = o.loc[asof]; k = o.index.get_loc(asof); y = o.iloc[k - 1]
        same = int(t.contract) == int(y.contract)
        chg = (t.price - y.price) if same else np.nan
        sym = ysym(i, t.contract)
        hi20 = o.price.iloc[max(0, k - 19):k + 1].max(); lo20 = o.price.iloc[max(0, k - 19):k + 1].min()
        rows.append({"商品": ZH[i], "持有契約": sym.split(".")[0], "結算": t.price, "日變動": chg,
                     "20日高": hi20, "20日低": lo20, "趨勢+carry預測": t.fc_comb, "方向": fmt_dir(t.fc_comb),
                     "風險機率": t.p, "AI狀態": SN[int(t.state)], "曝險倍率": t.a,
                     "參考口數(每100萬美元)": t.target_b3, "原策略口數": t.n0,
                     "距換月(日)": int(t.days_to_roll), "資料": "暖機(含合成價)" if t.synthetic == 1 else "逐契約"})
        if np.sign(t.fc_comb) != np.sign(y.fc_comb) and y.fc_comb != 0:
            events.append(f"{ZH[i]}：原策略方向翻轉 {fmt_dir(y.fc_comb)} → {fmt_dir(t.fc_comb)}（預測 {y.fc_comb:+.1f} → {t.fc_comb:+.1f}）")
        if int(t.state) != int(y.state):
            events.append(f"{ZH[i]}：AI 風險狀態 {SN[int(y.state)]} → {SN[int(t.state)]}（風險機率 {t.p:.1%}；{t.reason}）")
        if t.roll_today == 1:
            events.append(f"{ZH[i]}：今天依規則換月到 {ysym(i, out[i].contract.iloc[k + 1]) if k + 1 < len(o) else '下一契約'}")
        elif 0 < t.days_to_roll <= 5:
            events.append(f"{ZH[i]}：{int(t.days_to_roll)} 天內預定換月（目前 {sym.split('.')[0]}）")
        if t.valued != 1:
            events.append(f"{ZH[i]}：持有契約今天沒有報價，狀態凍結")
    nxt = cal[(cal.date > asof) & (cal.date <= asof + pd.Timedelta(days=4))]
    upcoming = [f"{r.date.date()} {r.time_tw}（台灣）{r.event}｜{r.markets}" for r in nxt.itertuples()]
    nbd = asof + pd.offsets.BDay(1)                    # 下一個美國交易日（約略，不含假日）
    for r in cal[cal.date == nbd].itertuples():
        events.append(f"重大報告：{r.event} 將於台灣時間 {r.time_tw} 公布（{r.markets}）")
    return asof, pd.DataFrame(rows), events, upcoming


def to_markdown(asof, tab, events, upcoming, weekly=False):
    L = [f"## 六大農產品｜{asof.date()}（美國收盤）", ""]
    L += ["### 需要注意", ""] + ([f"- {e}" for e in events] or ["- 無：方向、AI 狀態都沒有變化，也沒有換月或重大報告。"]) + [""]
    t = tab.copy()
    for c in ["結算", "日變動", "20日高", "20日低"]:
        t[c] = t[c].map(lambda v: "—" if pd.isna(v) else f"{v:,.2f}")
    t["趨勢+carry預測"] = t["趨勢+carry預測"].map(lambda v: f"{v:+.1f}")
    t["風險機率"] = t["風險機率"].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
    t["曝險倍率"] = t["曝險倍率"].map(lambda v: f"{v:.1f}")
    for c in ["參考口數(每100萬美元)", "原策略口數"]:
        t[c] = t[c].map(lambda v: "0" if abs(v) < 0.05 else f"{v:+.1f}")
    cols = ["商品", "持有契約", "結算", "日變動", "方向", "趨勢+carry預測", "風險機率", "AI狀態", "參考口數(每100萬美元)", "距換月(日)", "資料"]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in t.iterrows()]
    L += ["", "說明：預測值 −20～+20（EWMAC＋carry，論文規格）；AI 狀態由風險模型＋有記憶狀態機（B3）決定，"
          "正常＝原部位、減半＝0.5 倍、暫停＝0。參考口數以 100 萬美元、年化 10% 波動為基準，僅供比例參考，不是下單建議。"]
    if (tab["資料"] != "逐契約").any():
        L += ["「暖機」表示該商品近 7 日內仍含 2024-04～2026-09 的合成價，風險機率僅供參考。"]
    if upcoming:
        L += ["", "### 未來 4 天重大報告", ""] + [f"- {u}" for u in upcoming]
    return "\n".join(L)


def main():
    P = load_panel()
    out, models = run(P)
    os.makedirs(f"{OUT}/state", exist_ok=True)
    keep = ["contract", "price", "fc_comb", "n0", "p", "state", "recovery_count", "reason", "a", "target_b3",
            "valued", "roll_today", "days_to_roll", "synthetic", "param_version"]
    pd.concat({i: o[keep] for i, o in out.items()}, names=["instrument", "date"]).to_csv(f"{OUT}/state/b3_daily.csv.gz")
    asof, tab, events, upcoming = report(out)
    md = to_markdown(asof, tab, events, upcoming)
    os.makedirs(f"{OUT}/reports", exist_ok=True)
    open(f"{OUT}/reports/daily_{asof:%Y%m%d}.md", "w", encoding="utf-8").write(md)
    print(md)
    notify = int(bool(events))
    title = f"農產品 {asof.date()}｜" + ("⚠️ " + "；".join(e.split("：")[0] for e in events[:3]) if events else "無需動作")
    json.dump({"asof": str(asof.date()), "notify": notify, "title": title, "events": events,
               "report": f"outputs/live/reports/daily_{asof:%Y%m%d}.md"},
              open(f"{OUT}/latest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
