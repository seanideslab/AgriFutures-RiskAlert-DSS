"""把論文資料（pysystemtrade，至 2024-03-28）延伸到最新交易日，輸出 pysystemtrade multiple_prices 格式。

規則（事前寫定，不看結果調整）：
- 持有／遠月／carry 契約：沿用 rollconfig（HoldRollCycle、RollOffsetDays、CarryOffset=-1、PricedRollCycle、ExpiryOffset），
  從 2024-03-28 資料源實際持有的契約接續。
- 價格：該契約有 Yahoo 逐契約收盤就用真實價格（REAL）。
- 沒有逐契約資料（已到期、Yahoo 不保留）：以 Yahoo 連續月（=F）的每日價差（剔除換月跳空）構成代理水準 A(t)，
  合成價 = A(t) + 該契約的錨定常數（SYNTH）。錨定：有真實資料的契約以其第一筆真實價接軌；
  完全沒有的，以 2024-03-28 資料源價格（若該契約當日在資料源中）或前一個持有契約的錨定常數接續。
- 合成價只用於暖機（讓 EWMAC/波動估計有歷史），所有含合成價的日期在評估與通知中標記 warmup，不當成驗證證據。
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import (INST, RAW, MP, OUT, RC, PAPER_END, ysym, cont_sym, load_sym, next_in, prev_in, roll_date, expiry)

JUMP_K = 6.0      # |=F 日價差| > 6 × 過去 120 日中位數 → 視為換月跳空，當日代理價差設為 0


def proxy_level(i):
    f = load_sym(cont_sym(i))
    dy = f.diff()
    mad = dy.abs().rolling(120, min_periods=30).median().shift()
    dyc = dy.where(dy.abs() <= JUMP_K * mad, 0.0).fillna(0.0)
    return dyc.cumsum(), f.index


def extend(i):
    src = pd.read_csv(f"{RAW}/multiple_prices_csv/{i}.csv", parse_dates=["DATETIME"])
    last = src[src.DATETIME.dt.normalize() == PAPER_END].dropna(subset=["PRICE"]).iloc[-1]
    hold_cycle, priced = RC.loc[i, "HoldRollCycle"], RC.loc[i, "PricedRollCycle"]
    A, fidx = proxy_level(i)
    dates = fidx[fidx > PAPER_END]
    real = {}
    def px_real(c):
        if c not in real:
            real[c] = load_sym(ysym(i, c))
        return real[c]
    anchor = {}
    src_last = {int(last.PRICE_CONTRACT): last.PRICE, int(last.CARRY_CONTRACT): last.CARRY}
    if pd.notna(last.FORWARD):
        src_last[int(last.FORWARD_CONTRACT)] = last.FORWARD
    def anc(c, fallback):
        if c in anchor: return anchor[c]
        r = px_real(c)
        if len(r) and (r.index > PAPER_END).any():
            t0 = r.index[r.index > PAPER_END][0]
            a = A.get(t0, np.nan)
            if not np.isnan(a):
                anchor[c] = r.loc[t0] - a; return anchor[c]
        if c in src_last and PAPER_END in A.index:
            anchor[c] = src_last[c] - A.loc[PAPER_END]; return anchor[c]
        anchor[c] = fallback; return anchor[c]
    def price(c, t, fallback):
        if t > expiry(i, c):
            return np.nan, "EXPIRED"            # 已到期契約（如 carry 前月）：與資料源慣例一致，留空
        r = px_real(c)
        if t in r.index:
            return float(r.loc[t]), "REAL"
        if len(r) and t > r.index[0]:
            return np.nan, "MISSING"          # 有真實序列但當日缺價：照原規則視為無報價，不合成
        return float(A.loc[t] + anc(c, fallback)), "SYNTH"
    held = int(last.PRICE_CONTRACT)
    rows = []
    for t in dates:
        while t >= roll_date(i, held):
            prev_anchor = anc(held, 0.0 if PAPER_END not in A.index else last.PRICE - A.loc[PAPER_END])
            held = next_in(held, hold_cycle)
            anc(held, prev_anchor)
        fwd = next_in(held, hold_cycle); car = prev_in(held, priced)
        a_h = anc(held, 0.0)
        p, sp = price(held, t, a_h)
        f_, sf = price(fwd, t, anc(fwd, a_h))
        c_, scy = price(car, t, anc(car, a_h))
        rows.append({"DATETIME": t + pd.Timedelta(hours=23), "CARRY": c_, "CARRY_CONTRACT": car, "PRICE": p,
                     "PRICE_CONTRACT": held, "FORWARD": f_, "FORWARD_CONTRACT": fwd,
                     "SRC_PRICE": sp, "SRC_CARRY": scy, "SRC_FORWARD": sf})
    ext = pd.DataFrame(rows)
    cols = ["DATETIME", "CARRY", "CARRY_CONTRACT", "PRICE", "PRICE_CONTRACT", "FORWARD", "FORWARD_CONTRACT"]
    out = pd.concat([src[cols], ext[cols]], ignore_index=True)
    os.makedirs(MP, exist_ok=True)
    out.to_csv(f"{MP}/{i}.csv", index=False)
    flags = ext.assign(date=ext.DATETIME.dt.normalize())[["date", "PRICE_CONTRACT", "CARRY_CONTRACT", "FORWARD_CONTRACT", "SRC_PRICE", "SRC_CARRY", "SRC_FORWARD"]]
    flags.to_csv(f"{MP}/{i}_source_flags.csv", index=False)
    return flags


def main():
    summ = {}
    for i in INST:
        fl = extend(i)
        realp = fl[fl.SRC_PRICE == "REAL"]
        both = fl[(fl.SRC_PRICE == "REAL") & (fl.SRC_CARRY == "REAL")]
        summ[i] = {"ext_days": len(fl), "last": str(fl.date.max().date()),
                   "price_real_from": str(realp.date.min().date()) if len(realp) else None,
                   "price_and_carry_real_from": str(both.date.min().date()) if len(both) else None,
                   "held_now": int(fl.PRICE_CONTRACT.iloc[-1]), "carry_now": int(fl.CARRY_CONTRACT.iloc[-1])}
        print(i, summ[i])
    os.makedirs(OUT, exist_ok=True); json.dump(summ, open(f"{OUT}/extension_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
