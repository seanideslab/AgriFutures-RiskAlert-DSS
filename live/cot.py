"""CFTC COT（分類報告、僅期貨）Managed Money 淨部位，六商品，每週累積到 data/live/cot.csv。"""
import os, sys, json, urllib.request, urllib.parse
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import LIVE

CODES = {"CORN": "002602", "SOYBEAN": "005602", "WHEAT": "001602", "COFFEE": "083731", "COCOA": "073732", "SUGAR11": "080732"}
URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"


def main():
    where = "cftc_contract_market_code in(" + ",".join(f"'{c}'" for c in CODES.values()) + ") AND report_date_as_yyyy_mm_dd >= '2015-01-01'"
    q = urllib.parse.urlencode({"$where": where, "$limit": 50000, "$select": ",".join([
        "report_date_as_yyyy_mm_dd", "cftc_contract_market_code", "market_and_exchange_names", "open_interest_all",
        "m_money_positions_long_all", "m_money_positions_short_all", "prod_merc_positions_long", "prod_merc_positions_short"])})
    j = json.load(urllib.request.urlopen(f"{URL}?{q}", timeout=60))
    d = pd.DataFrame(j)
    inv = {v: k for k, v in CODES.items()}
    d["instrument"] = d.cftc_contract_market_code.map(inv)
    d["date"] = pd.to_datetime(d.report_date_as_yyyy_mm_dd).dt.date
    for c in ["open_interest_all", "m_money_positions_long_all", "m_money_positions_short_all", "prod_merc_positions_long", "prod_merc_positions_short"]:
        d[c] = pd.to_numeric(d[c])
    d["mm_net"] = d.m_money_positions_long_all - d.m_money_positions_short_all
    d["mm_net_pct_oi"] = d.mm_net / d.open_interest_all
    d = d.sort_values(["instrument", "date"])[["date", "instrument", "market_and_exchange_names", "open_interest_all",
                                               "m_money_positions_long_all", "m_money_positions_short_all", "mm_net", "mm_net_pct_oi"]]
    d.to_csv(f"{LIVE}/cot.csv", index=False)
    print(d.groupby("instrument").tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
