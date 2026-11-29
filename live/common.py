"""live 共用設定：商品 ↔ Yahoo 代號、契約代碼轉換、路徑。"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f"{ROOT}/data/raw"
LIVE = f"{ROOT}/data/live"
CONTRACTS = f"{LIVE}/contracts"          # 每個契約一個 CSV（Yahoo 逐契約收盤，逐日累積，不覆寫舊日）
MP = f"{LIVE}/multiple_prices"           # pysystemtrade 格式：論文資料 + 2024-03-29 起的延伸
PROC = f"{LIVE}/processed"               # causal_chain v2 產物（每次重算，不進 repo）
OUT = f"{ROOT}/outputs/live"
PAPER_END = pd.Timestamp("2024-03-28")

INST = ["CORN", "SOYBEAN", "WHEAT", "COFFEE", "COCOA", "SUGAR11"]
ZH = {"CORN": "玉米", "SOYBEAN": "黃豆", "WHEAT": "小麥", "COFFEE": "咖啡", "COCOA": "可可", "SUGAR11": "11號糖"}
YROOT = {"CORN": ("ZC", "CBT"), "SOYBEAN": ("ZS", "CBT"), "WHEAT": ("ZW", "CBT"),
         "COFFEE": ("KC", "NYB"), "COCOA": ("CC", "NYB"), "SUGAR11": ("SB", "NYB")}
MON = {"F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6, "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12}
LET = {v: k for k, v in MON.items()}
RC = pd.read_csv(f"{RAW}/rollconfig.csv").set_index("Instrument")


def ysym(i, c):
    """pysystemtrade 契約代碼 20271100 → Yahoo 代號 ZSX27.CBT"""
    c = int(c); r, ex = YROOT[i]
    return f"{r}{LET[(c // 100) % 100]}{(c // 10000) % 100:02d}.{ex}"


def cont_sym(i):
    return f"{YROOT[i][0]}=F"


def fname(sym):
    return f"{CONTRACTS}/{sym.replace('=', '_')}.csv"


def load_sym(sym):
    p = fname(sym)
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    d = pd.read_csv(p, parse_dates=["date"]).dropna(subset=["close"])
    d = d[d.close > 0]
    return d.set_index("date").close.sort_index()


def cdate(c):
    c = int(c); return pd.Timestamp(year=c // 10000, month=(c // 100) % 100, day=1)


def cycle_months(cycle):
    return sorted(MON[x] for x in cycle)


def next_in(c, cycle):
    y, mo = int(c) // 10000, (int(c) // 100) % 100
    ms = cycle_months(cycle); later = [x for x in ms if x > mo]
    return (y * 10000 + later[0] * 100) if later else ((y + 1) * 10000 + ms[0] * 100)


def prev_in(c, cycle):
    y, mo = int(c) // 10000, (int(c) // 100) % 100
    ms = cycle_months(cycle); earlier = [x for x in ms if x < mo]
    return (y * 10000 + earlier[-1] * 100) if earlier else ((y - 1) * 10000 + ms[-1] * 100)


def roll_date(i, c):
    """pysystemtrade rollconfig 規則：到期日 ≈ 契約月 1 日 + ExpiryOffset，換月日 = 到期日 + RollOffsetDays。"""
    r = RC.loc[i]
    return cdate(c) + pd.Timedelta(days=int(r.ExpiryOffset) + int(r.RollOffsetDays))


def expiry(i, c):
    return cdate(c) + pd.Timedelta(days=int(RC.loc[i].ExpiryOffset))
