"""週六週報：本週（最近一個美國週五為止）系統狀態、同契約週漲跌、COT Managed Money、下週重大報告。一律通知。"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import INST, ZH, OUT, LIVE, ysym
from decide import SN, fmt_dir, load_calendar


def main():
    s = pd.read_csv(f"{OUT}/state/b3_daily.csv.gz", parse_dates=["date"])
    asof = s.date.max()
    wk0 = asof - pd.Timedelta(days=7)
    cot = pd.read_csv(f"{LIVE}/cot.csv", parse_dates=["date"]) if os.path.exists(f"{LIVE}/cot.csv") else None
    rows, notes = [], []
    for i in INST:
        g = s[s.instrument == i].set_index("date").sort_index()
        t = g.iloc[-1]; prev = g[g.index <= wk0]
        p = prev.iloc[-1] if len(prev) else g.iloc[0]
        same = int(p.contract) == int(t.contract)
        wchg = (t.price / p.price - 1) if same else np.nan
        week = g[g.index > wk0]
        flips = int((np.sign(week.fc_comb) != np.sign(week.fc_comb.shift())).iloc[1:].sum()) if len(week) > 1 else 0
        r = {"商品": ZH[i], "契約": ysym(i, t.contract).split(".")[0], "週五結算": f"{t.price:,.2f}",
             "週漲跌": "—（換月）" if not same else f"{wchg:+.1%}",
             "方向": f"{fmt_dir(t.fc_comb)}（{p.fc_comb:+.1f}→{t.fc_comb:+.1f}）",
             "AI狀態": SN[int(t.state)] + ("" if int(p.state) == int(t.state) else f"（上週{SN[int(p.state)]}）"),
             "風險機率": "—" if pd.isna(t.p) else f"{t.p:.1%}"}
        if cot is not None:
            c = cot[cot.instrument == i].sort_values("date")
            if len(c) >= 2:
                last, pr = c.iloc[-1], c.iloc[-2]
                hist = c[c.date > last.date - pd.Timedelta(days=3 * 365)].mm_net_pct_oi
                pct = (hist <= last.mm_net_pct_oi).mean()
                r["MM淨部位(占OI)"] = f"{last.mm_net:+,.0f}（{last.mm_net_pct_oi:+.1%}）"
                r["週變化"] = f"{last.mm_net - pr.mm_net:+,.0f}"
                r["3年分位"] = f"{pct:.0%}"
                if pct >= 0.9 or pct <= 0.1:
                    rel = "原策略中性" if abs(t.fc_comb) < 1 else ("與原策略方向一致" if np.sign(last.mm_net - hist.median() * last.open_interest_all) == np.sign(t.fc_comb) else "與原策略方向相反")
                    notes.append(f"{ZH[i]}：投機基金淨部位（占 OI）在近 3 年{'高檔' if pct >= 0.9 else '低檔'}（第 {pct:.0%} 分位）；{rel}")
        if flips:
            notes.append(f"{ZH[i]}：本週方向翻轉 {flips} 次")
        rows.append(r)
    tab = pd.DataFrame(rows)
    cols = list(tab.columns)
    L = [f"## 六大農產品週報｜截至 {asof.date()}（美國週五）", ""]
    L += ["### 本週重點", ""] + ([f"- {n}" for n in notes] or ["- 本週沒有方向翻轉或部位擁擠訊號。"]) + [""]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in tab.iterrows()]
    if cot is not None:
        L += ["", f"COT：CFTC 分類報告、僅期貨、Managed Money；部位基準日 {cot.date.max().date()}（通常次週五公布）。"]
    cal = load_calendar()
    nxt = cal[(cal.date > asof) & (cal.date <= asof + pd.Timedelta(days=10))]
    if len(nxt):
        L += ["", "### 下週重大報告", ""] + [f"- {r.date.date()}｜台灣 {r.time_tw}｜{r.event}" for r in nxt.itertuples()]
    L += ["", "AI 狀態與方向為研究系統輸出（論文規格），不是下單建議。"]
    md = "\n".join(L)
    os.makedirs(f"{OUT}/reports", exist_ok=True)
    f = f"{OUT}/reports/weekly_{asof:%Y%m%d}.md"
    open(f, "w", encoding="utf-8").write(md)
    json.dump({"asof": str(asof.date()), "title": f"農產品週報 {asof.date()}", "report": os.path.relpath(f, os.path.dirname(OUT) + "/..")},
              open(f"{OUT}/weekly_latest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(md)


if __name__ == "__main__":
    main()
