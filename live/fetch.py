"""Yahoo 逐契約日資料：抓六商品未到期契約（今天起 3 年內、PricedRollCycle 月份）與連續月 =F，增量併入 data/live/contracts。
舊日資料保留；最近 7 天以新抓的值覆蓋（交易所結算偶有修正）。抓取失敗超過一半即以非零代碼結束（觸發失敗通知）。"""
import os, sys, json, time, urllib.request, urllib.error, datetime as dt
import pandas as pd
from zoneinfo import ZoneInfo
import glob
sys.path.insert(0, os.path.dirname(__file__))
from common import INST, RC, CONTRACTS, ysym, cont_sym, fname, next_in, expiry

UA = {"User-Agent": "Mozilla/5.0"}


def get(sym, period1):
    u = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={period1}"
         f"&period2={int(time.time()) + 86400}&interval=1d")
    for k in range(3):
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30))
            r = (j.get("chart") or {}).get("result")
            if not r or "timestamp" not in r[0]:
                return None
            r = r[0]; q = r["indicators"]["quote"][0]
            d = pd.DataFrame({"date": [dt.datetime.utcfromtimestamp(t).strftime("%Y-%m-%d") for t in r["timestamp"]],
                              "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"], "volume": q["volume"]})
            return d.dropna(subset=["close"])
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None                      # 尚未掛牌或已下市：視為無資料，不重試
            err = e; time.sleep(5 * (k + 1))
        except Exception as e:
            err = e; time.sleep(5 * (k + 1))
    raise RuntimeError(f"{sym}: {err}")


def candidates(i, today):
    cyc = RC.loc[i, "PricedRollCycle"]
    c = (today.year - 1) * 10000 + 100
    out = []
    while c < (today.year + 3) * 10000 + 1300:
        c = next_in(c, cyc)
        if expiry(i, c) >= today - pd.Timedelta(days=5):
            out.append(c)
    return out


def final_date():
    """最後一個已結算的美國交易日：美東 17:00 以後才算當天結算完成（CBOT 15:15、ICE 軟商品 13:30 結算）。
    之前的日 K 是盤中或夜盤的未完成 K，不收。"""
    now = dt.datetime.now(ZoneInfo("America/New_York"))
    d = now.date() if now.hour >= 17 else now.date() - dt.timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def merge(sym, new):
    new = new[new.date <= FINAL]
    p = fname(sym)
    if os.path.exists(p) and len(pd.read_csv(p)):
        old = pd.read_csv(p, dtype={"date": str})
        cut = (pd.Timestamp.today() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        new = new[(new.date > old.date.max()) | (new.date >= cut)]
        old = old[~old.date.isin(new.date)]
        d = pd.concat([old, new]).sort_values("date")
    else:
        d = new.sort_values("date")
    d.to_csv(p, index=False)
    return d.date.max()


def purge_unsettled():
    """移除既有檔案中晚於最後結算日的未完成 K（2026-12 以前 GitHub 排程延遲時曾寫入）"""
    n = 0
    for p in glob.glob(f"{CONTRACTS}/*.csv"):
        d = pd.read_csv(p, dtype={"date": str})
        k = d[d.date <= FINAL]
        if len(k) < len(d):
            k.to_csv(p, index=False); n += len(d) - len(k)
    print(f"final settled date {FINAL}; removed {n} unsettled rows")


def main():
    global FINAL
    FINAL = final_date()
    os.makedirs(CONTRACTS, exist_ok=True)
    purge_unsettled()
    today = pd.Timestamp.today().normalize()
    syms = [(cont_sym(i)) for i in INST] + [ysym(i, c) for i in INST for c in candidates(i, today)]
    ok, fail, empty, last = 0, [], [], {}
    for s in syms:
        p = fname(s)
        start = 946684800
        if os.path.exists(p):
            mx = pd.read_csv(p).date.max()
            if isinstance(mx, str):                  # 空檔（例如只有未結算 K 被移除）就從頭抓
                start = int((pd.Timestamp(mx) - pd.Timedelta(days=10)).timestamp())
        try:
            d = get(s, start)
        except Exception as e:
            fail.append(str(e)); continue
        if d is None or not len(d):
            empty.append(s); continue
        last[s] = merge(s, d); ok += 1
        time.sleep(0.4)
    print(f"ok {ok}, empty {len(empty)}, fail {len(fail)}")
    if empty: print("no data:", " ".join(empty))
    if fail: print("errors:", *fail, sep="\n  ")
    lastF = {s: v for s, v in last.items() if s.endswith("=F")}
    print("continuous last dates:", lastF)
    json.dump({"ok": ok, "empty": empty, "fail": fail, "last": last}, open(f"{CONTRACTS}/../fetch_log.json", "w"), indent=1)
    if len(fail) > len(syms) / 2:
        raise SystemExit("Yahoo 抓取失敗過半")


if __name__ == "__main__":
    main()
